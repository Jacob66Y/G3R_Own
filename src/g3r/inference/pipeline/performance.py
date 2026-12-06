"""Opt-in execution optimizations; no changes to sampling or delivery budgets."""
import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import trimesh

from g3r.geometry.crops import MeshSource, clip_mesh


def enabled():
    return os.environ.get('GENRECON_FAST_INFERENCE', '0') == '1'


def cleanup(boundary=False):
    import torch
    fraction=float(os.environ.get('GENRECON_ALLOCATOR_CACHE_FRACTION','.70'))
    if not 0 < fraction <= 1:raise ValueError('Allocator cache fraction must be in (0,1]')
    pressure = torch.cuda.is_initialized() and torch.cuda.memory_reserved() > fraction * torch.cuda.get_device_properties(0).total_memory
    if boundary or not enabled() or pressure:
        gc.collect()
        torch.cuda.empty_cache()


class IndexedRoom(MeshSource):
    """Cull faces before transforming them, keeping the original batch/order.

    One conservative world AABB index is shared across all owned-region crops.
    Bounds are float64; an outward epsilon protects boundary rounding. This is
    only used for the axis-aligned ownership boxes, never rotated object crops.
    """
    def __init__(self, mesh, batch=100_000):
        super().__init__(mesh)
        self.low = np.empty((len(self.faces), 3), np.float64)
        self.high = np.empty_like(self.low)
        for start in range(0, len(self.faces), batch):
            xyz = self.vertices[self.faces[start:start + batch]]
            self.low[start:start + batch] = xyz.min(1)
            self.high[start:start + batch] = xyz.max(1)
        self.bounds = None

    def block(self, start, stop):
        lo, hi = self.bounds
        keep = ((self.high[start:stop] >= lo) & (self.low[start:stop] <= hi)).all(1)
        indices = self.faces[start:stop][keep]
        return self.vertices[indices], np.asarray(self.mesh.visual.vertex_colors)[indices]

    def crop(self, bounds):
        lo, hi = np.asarray(bounds, np.float64)
        pad = 64 * np.finfo(np.float64).eps * max(1., np.abs(bounds).max())
        self.bounds = lo - pad, hi + pad
        matrix = np.eye(4)
        matrix[:3, :3] = np.diag(hi - lo)
        matrix[:3, 3] = (hi + lo) / 2
        if os.environ.get('GENRECON_COMPACT_CLIP','0')=='1':
            from .compact_clip import compact_clip
            owned = compact_clip(self, matrix)
        else:
            owned, _ = clip_mesh(self, matrix)
        owned.apply_transform(matrix)
        return owned


class OwnedRoomCache:
    """Lossless crops shared by texture checkpoints with identical decoded mesh.

    Hash actual float64 world vertices, faces, colors and implementation/version;
    thus a different decode or clipping implementation can never reuse a crop.
    Float32 PLY round trips are deliberately excluded from this cache.
    """
    def __init__(self, world, directory):
        h = hashlib.sha256()
        for a in (world.vertices, world.faces, world.visual.vertex_colors):
            a = np.ascontiguousarray(a)
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(memoryview(a).cast('B'))
        h.update(Path(__file__).read_bytes())
        if os.environ.get('GENRECON_COMPACT_CLIP','0')=='1':
            h.update(Path(__file__).with_name('compact_clip.py').read_bytes())
            if os.environ.get('GENRECON_COMPILED_CLIP','0')=='1':
                for name in ['compiled_clip.py','clip_boundary.cpp']:
                    h.update(Path(__file__).with_name(name).read_bytes())
        h.update(Path(__import__('inspect').getfile(clip_mesh)).read_bytes())
        h.update((np.__version__ + trimesh.__version__).encode())
        self.directory = Path(directory) / h.hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.world, self.index = world, None
        self.hits = self.misses = 0

    def crop(self, row):
        import fcntl
        bounds = np.asarray(row['owned_bounds_world'], np.float64)
        key = hashlib.sha256(bounds.tobytes()).hexdigest()
        path = self.directory / (key + '.npz')
        with (self.directory / (key + '.lock')).open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    assert np.array_equal(saved['bounds'], bounds)
                    # Trimesh's color conversion appends a channel for an empty
                    # (0, 4) array, producing invalid (0, 5) RGBA on PLY export.
                    options = dict(vertex_colors=saved['colors']) if len(saved['vertices']) else {}
                    result = trimesh.Trimesh(saved['vertices'], saved['faces'], process=False, **options)
                self.hits += 1
                return result
            if self.index is None:
                self.index = IndexedRoom(self.world)
            result = self.index.crop(bounds)
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.savez(stream, bounds=bounds, vertices=result.vertices, faces=result.faces, colors=result.visual.vertex_colors)
            temp.replace(path)
            self.misses += 1
            return result

    def report(self):
        return dict(directory=str(self.directory), hits=self.hits, misses=self.misses,
                    precision='float64 world vertices; original face/color arrays', exact_batch_order=True)


def execution_settings():
    return dict(fast_inference=enabled(), owned_crop_cache=os.environ.get('GENRECON_OWNED_CROP_CACHE'),
                persistent_models=os.environ.get('GENRECON_PERSIST_MODELS','0')=='1',
                meta_checkpoint_load=os.environ.get('GENRECON_META_LOAD','0')=='1',
                ss_cuda_graph=os.environ.get('GENRECON_SS_CUDA_GRAPH','0')=='1',
                compact_owned_clip=os.environ.get('GENRECON_COMPACT_CLIP','0')=='1',
                compiled_boundary_clip=os.environ.get('GENRECON_COMPILED_CLIP','0')=='1',
                shared_autotune=os.environ.get('GENRECON_SHARED_AUTOTUNE','0')=='1',
                dynamic_pbr_query=os.environ.get('GENRECON_DYNAMIC_PBR','0')=='1',
                fused_ss_qk_scaling=os.environ.get('GENRECON_FUSED_QK_SCALE','0')=='1',
                fused_ss_modulation=os.environ.get('GENRECON_FUSED_MODULATION','0')=='1',
                fused_ss_linear_input=os.environ.get('GENRECON_FUSED_LINEAR_INPUT','0')=='1',
                exact_ss_head_norm=os.environ.get('GENRECON_EXACT_HEAD_NORM','0')=='1',
                exact_ss_rotary=os.environ.get('GENRECON_EXACT_ROTARY','0')=='1',
                cached_dense_cross_attention_norm=os.environ.get('GENRECON_CACHE_CROSS_K','0')=='1',
                cached_joint_conditions=os.environ.get('GENRECON_CACHE_JOINT_CONDITIONS','0')=='1',
                condition_cache_verification=os.environ.get('GENRECON_VERIFY_CONDITION_CACHE','0')=='1',
                shared_frozen_flow_weights=os.environ.get('GENRECON_SHARE_FLOW_WEIGHTS','0')=='1',
                streamed_observed_encoding=os.environ.get('GENRECON_STREAM_OBSERVED','0')=='1',
                overlapped_room_encoding=os.environ.get('GENRECON_OVERLAP_ROOM_ENCODING','0')=='1',
                observed_voxel_workers=int(os.environ.get('GENRECON_VOXEL_WORKERS','4')),
                room_crop_workers=int(os.environ.get('GENRECON_ROOM_CROP_WORKERS','1')),
                lazy_room_index=os.environ.get('GENRECON_LAZY_ROOM_INDEX','0')=='1',
                interleaved_objects=os.environ.get('GENRECON_INTERLEAVE_OBJECTS','0')=='1',
                object_group_size=int(os.environ.get('GENRECON_OBJECT_GROUP_SIZE','1')),
                object_mps_priority=os.environ.get('GENRECON_OBJECT_MPS_PRIORITY'),
                cached_room_bake_volume=os.environ.get('GENRECON_CACHE_BAKE_VOLUME','0')=='1',
                delivery_workers=int(os.environ.get('GENRECON_DELIVERY_WORKERS','1')),
                shared_paired_dense_conditions=os.environ.get('GENRECON_SHARE_DENSE_CONDITIONS','0')=='1',
                reused_fresh_decoded_shapes=os.environ.get('GENRECON_REUSE_DECODED_SHAPE','0')=='1',
                sparse_batch_size=int(os.environ.get('GENRECON_SPARSE_BATCH_SIZE','1')),
                sparse_batch_verification=os.environ.get('GENRECON_VERIFY_SPARSE_BATCH','0')=='1',
                joint_cpu_condition_cache=os.environ.get('GENRECON_JOINT_CACHE_CPU','0')=='1',
                joint_recompute_projections=os.environ.get('GENRECON_JOINT_RECOMPUTE_PROJECTIONS','0')=='1',
                allocator_cache_fraction=float(os.environ.get('GENRECON_ALLOCATOR_CACHE_FRACTION','.70')),
                autotune_merge_only=os.environ.get('GENRECON_AUTOTUNE_MERGE_ONLY','0')=='1',
                autotune_cache_path=os.environ.get('FLEX_GEMM_AUTOTUNE_CACHE_PATH'),
                autotune_initial_sha256=os.environ.get('GENRECON_AUTOTUNE_INITIAL_SHA256'),
                cached_ss_lora_product=os.environ.get('GENRECON_CACHE_LORA','0')=='1',
                streaming_plain_delivery=os.environ.get('GENRECON_STREAM_PLAIN','0')=='1',
                asynchronous_cpu_atlas=os.environ.get('GENRECON_ASYNC_ATLAS','0')=='1',
                deferred_extra_delivery=os.environ.get('GENRECON_DEFER_EXTRA_DELIVERY','0')=='1',
                lossless_png_compression=int(os.environ.get('GENRECON_PNG_COMPRESSION','6')),
                bake_surface_cache=os.environ.get('GENRECON_BAKE_SURFACE_CACHE'),
                checkpoint_hash_cache=os.environ.get('GENRECON_CHECKPOINT_HASH_CACHE'),
                allocator_cleanup='stage boundary or configured reservation threshold' if enabled() else 'per component',
                skip_discarded_vertex_attributes=enabled(), texture_face_budget_per_component=200000)


def implementation_digest(*functions):
    """Hash loaded Python code, independent of later edits to source files."""
    import marshal
    digest = hashlib.sha256()
    for function in (implementation_digest, *functions):
        digest.update(marshal.dumps(function.__code__))
    return digest.digest()


def cached_bake_surface(vertices, faces, budget):
    """Fix the delivery surface across checkpoint comparisons, including BVH ties.

    CuMesh simplification is nondeterministic across repeated identical inputs.
    Cache its first result plus the original-surface query positions; attributes
    are still predicted/queried separately for every texture checkpoint.
    """
    import fcntl
    import torch
    import cumesh
    from g3r.visualization.simplify import simplify
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    h = hashlib.sha256()
    for a in (vertices, faces):
        h.update(str((a.shape, a.dtype.str)).encode()); h.update(memoryview(a).cast('B'))
    h.update(str(budget).encode())
    # Fingerprint the executing implementation. Reading current source can
    # change a key while an older worker is alive during code development.
    h.update(b'loaded_bytecode_surface_cache_v2')
    h.update(implementation_digest(simplify, cached_bake_surface))
    h.update(str(getattr(cumesh, '__version__', cumesh.__file__)).encode())
    directory = Path(os.environ.get('GENRECON_BAKE_SURFACE_CACHE', '/tmp/genrecon_bake_surface_cache'))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (h.hexdigest() + '.npz')
    with path.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                mesh = trimesh.Trimesh(saved['vertices'], saved['faces'], process=False)
                points = saved['surface_points']
            return mesh, points, dict(path=str(path), hit=True)
        original_vertices = torch.from_numpy(vertices).cuda()
        original_indices = torch.from_numpy(faces).cuda()
        bvh = cumesh.cuBVH(original_vertices, original_indices)
        mesh = simplify(trimesh.Trimesh(vertices, faces, process=False), budget)
        points = []
        for i in range(0, len(mesh.vertices), 100000):
            point = torch.tensor(mesh.vertices[i:i+100000], device='cuda', dtype=torch.float32)
            _, ids, bary = bvh.unsigned_distance(point, return_uvw=True)
            points.append((original_vertices[original_indices[ids].long()]*bary[:,:,None]).sum(1).cpu().numpy())
        points = np.concatenate(points)
        assert np.isfinite(points).all()
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez(stream, vertices=mesh.vertices, faces=mesh.faces, surface_points=points)
        path.with_suffix('.tmp').replace(path)
        return mesh, points, dict(path=str(path), hit=False)
