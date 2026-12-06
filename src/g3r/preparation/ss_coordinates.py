from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from collections import deque
from contextlib import closing
from pathlib import Path
import json,time,numpy as np,torch

def verify_encoder_architecture(cfg):
    """Fail closed if the reference encoder no longer has fixed 16x support reduction."""
    path = Path(cfg['models_root']) / cfg['shape_encoder']
    data = json.loads(path.with_suffix('.json').read_text())
    args = data['args']
    if (data['name'] != 'FlexiDualGridVaeEncoder' or
        len(args['model_channels']) != 5 or len(args['num_blocks']) != 5 or
        args['block_type'] != ['SparseConvNeXtBlock3d'] * 5 or
        args['down_block_type'] != ['SparseResBlockS2C3d'] * 4):
        raise ValueError('Coordinate-only SS support requires the verified fixed-support shape encoder architecture')

def occupancy_from_native_coordinates(coords):
    """Equivalent occupancy to four SparseSpatial2Channel(2) reductions."""
    xyz = coords.detach().cpu().numpy()
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError('Empty or malformed native O-Voxel coordinates')
    if xyz.min() < 0 or xyz.max() >= 1024:
        raise ValueError('Native O-Voxel coordinates outside the 1024 grid')
    xyz = xyz // 16
    occupied = np.zeros(64**3, dtype=np.bool_)
    occupied[xyz[:, 0] * 4096 + xyz[:, 1] * 64 + xyz[:, 2]] = True
    indices = np.flatnonzero(occupied)
    support = np.column_stack((np.zeros_like(indices), indices // 4096,
                               indices // 64 % 64, indices % 64)).astype(np.int32)
    return torch.from_numpy(occupied.reshape(64, 64, 64)), torch.from_numpy(support)

def voxelize_target(row):
    """CPU-only task; native binding releases the GIL, allowing real parallelism."""
    import trimesh
    import o_voxel
    started = time.perf_counter()
    mesh = trimesh.load(row['target_mesh'], force='mesh', process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Empty/nonfinite target mesh: ' + row['sample_id'])
    vertices = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32))
    faces = torch.from_numpy(np.asarray(mesh.faces, dtype=np.int64))
    loaded = time.perf_counter()
    coords, dual, flags = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices, faces, grid_size=1024, aabb=[[-.5]*3, [.5]*3],
        face_weight=1.0, boundary_weight=.2, regularization_weight=1e-2, timing=False)
    converted = time.perf_counter()
    del dual, flags, vertices, faces, mesh
    occupancy, support = occupancy_from_native_coordinates(coords)
    return dict(occupancy=occupancy, support=support, seconds=dict(
        mesh_read=loaded-started, native_ovoxel=converted-loaded,
        support=time.perf_counter()-converted, cpu_total=time.perf_counter()-started))

class VoxelizationPool:
    """Bounded producer queue: at most workers live native conversions/results.

    Input-order and completion-order consumption are supported. Publication uses
    the immutable selection rows, independently of encoding completion order.
    Queued results contain only 64³ occupancy and support, never full O-Voxel arrays.
    """
    def __init__(self, workers):
        if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 32:
            raise ValueError('voxel_workers must be an integer between 1 and 32')
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='ss-voxel')

    def map(self, rows, function=voxelize_target, *, completion_order=False):
        if completion_order:
            yield from self._map_ready(rows, function)
            return
        iterator = iter(rows); pending = deque()
        def submit():
            try: row = next(iterator)
            except StopIteration: return
            pending.append((row, self.executor.submit(function, row)))
        for _ in range(self.workers): submit()
        try:
            while pending:
                row, future = pending.popleft()
                result = future.result()
                submit()
                yield row, result
        finally:
            for _, future in pending: future.cancel()
            # No task from a failed scene may outlive its scene claim/log.
            for _, future in pending:
                if not future.cancelled():
                    try: future.result()
                    except Exception: pass

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

    def _map_ready(self, rows, function):
        """Refill a bounded queue whenever a mesh finishes, avoiding head-of-line waits."""
        iterator = iter(rows); pending = {}
        def submit():
            try: row = next(iterator)
            except StopIteration: return
            pending[self.executor.submit(function, row)] = row
        for _ in range(self.workers): submit()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    row = pending.pop(future)
                    result = future.result()
                    submit()
                    yield row, result
        finally:
            for future in pending: future.cancel()
            for future in pending:
                if not future.cancelled():
                    try: future.result()
                    except Exception: pass
