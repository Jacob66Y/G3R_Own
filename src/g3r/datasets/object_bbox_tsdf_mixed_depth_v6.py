"""Mixed depth observations over identical clean v6 supervision and geometry."""
import json
from pathlib import Path

import torch

from .object_bbox_tsdf_obs_v6 import ObjectBBoxTSDFObservedV6
from ..utils.data_utils import ResumableSampler

SOURCE_NAMES = ('vggt', 'arkit', 'gt')
OVERLAY_VERSIONS = ('sage_vggt_aligned_observation_overlay_v1',
                    'sage_arkit_observation_overlay_v1')


class MixedDepthResumableSampler(ResumableSampler):
    """Exact global-update quotas, deterministic independent sample dropout.

    Tickets are generated in the main process, so persistent workers, prefetch,
    gradient accumulation and worker RNG state cannot change source assignment.
    The inherited consumed cursor is advanced by data_utils.cycle, not prefetch.
    """
    def __init__(self, dataset, batch_size_per_gpu, seed=20261016):
        super().__init__(dataset, shuffle=True, seed=seed)
        self.local_batch = int(batch_size_per_gpu)
        self.global_batch = self.local_batch * self.world_size
        ratio = dataset.source_ratio
        if self.global_batch % sum(ratio):
            raise ValueError(f'Exact {ratio} mixture requires global batch divisible by '
                             f'{sum(ratio)}; got {self.global_batch}')
        self.quota = tuple(self.global_batch * n // sum(ratio) for n in ratio)
        if self.num_samples < self.local_batch:
            raise ValueError('Dataset is smaller than one complete local batch')

    def __iter__(self):
        if self.idx % self.local_batch:
            raise ValueError('Resume cursor must be on an optimizer-batch boundary')
        # super() retains original shuffled sample order and distributed sharding.
        indices = iter(super().__iter__())
        for batch in range(self.idx // self.local_batch, self.num_samples // self.local_batch):
            seed = (self.seed + self.epoch * 1_000_000_007 + batch * 1_000_003) % (2**63-1)
            g = torch.Generator().manual_seed(seed)
            sources = torch.repeat_interleave(torch.arange(3), torch.tensor(self.quota))
            sources = sources[torch.randperm(self.global_batch, generator=g)]
            # Separate RNG stream: Bernoulli draws are not affected by quota shuffle.
            dg = torch.Generator().manual_seed((seed + 4_000_000_007) % (2**63-1))
            drops = torch.rand(self.global_batch, generator=dg) < self.dataset.mesh_drop_probability
            for offset in range(self.local_batch):
                slot = self.rank * self.local_batch + offset
                yield (next(indices), int(sources[slot]), bool(drops[slot]))

    def state_dict(self):
        state = super().state_dict()
        state['mixed_depth'] = {
            'seed': self.seed, 'world_size': self.world_size,
            'local_batch': self.local_batch, 'ratio': list(self.dataset.source_ratio),
            'mesh_drop_probability': self.dataset.mesh_drop_probability,
        }
        return state

    def load_state_dict(self, state_dict):
        expected = self.state_dict()['mixed_depth']
        if state_dict.get('mixed_depth') != expected:
            raise ValueError('Mixed-depth sampler resume configuration differs or is absent; '
                             'initialize a new run from model weights for a changed data recipe')
        super().load_state_dict(state_dict)


class ObjectBBoxTSDFMixedDepthV6(ObjectBBoxTSDFObservedV6):
    """Only channels 7/8 come from the selected depth source.

    Integer indexing (validation/snapshots) returns unmodified GT conditions.
    Training sampler tickets select overlays and mesh dropout. Missing sources
    are errors; no sample filtering, fallback to GT, or source reweighting.
    """
    def __init__(self, roots, vggt_manifest, arkit_manifest, image_size=512,
                 source_ratio=(9, 3, 4), mesh_drop_probability=0.05,
                 mixture_seed=20261016):
        super().__init__(roots, image_size, validate_files=False)
        self.source_ratio = tuple(source_ratio)
        if len(self.source_ratio) != 3 or any(type(n) is not int or n <= 0 for n in self.source_ratio):
            raise ValueError('source_ratio must contain three positive integer weights: VGGT, ARKit, GT')
        self.mesh_drop_probability = float(mesh_drop_probability)
        if not 0 <= self.mesh_drop_probability <= 1:
            raise ValueError('mesh_drop_probability must be between zero and one')
        self.mixture_seed = int(mixture_seed)
        self.overlays = []
        ids = [row['sample_id'] for row in self.rows]
        if len(set(ids)) != len(ids):
            raise ValueError('GT manifest contains duplicate sample IDs')
        for row in self.rows:
            for key in ('image', 'precomputed'):
                row[key] = str(self._path(self.manifest, row[key]))
        for source, manifests in zip(SOURCE_NAMES[:2], (vggt_manifest, arkit_manifest)):
            manifests = [manifests] if isinstance(manifests, (str, Path)) else manifests
            lookup = {}
            for name in manifests:
                manifest = Path(name)
                with manifest.open() as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        sid = row['sample_id']
                        if sid in lookup:
                            raise ValueError(f'Duplicate {source} sample ID: {sid}')
                        row['precomputed'] = str(self._path(manifest, row['precomputed']))
                        lookup[sid] = row
            missing = [sid for sid in ids if sid not in lookup]
            if missing:
                raise ValueError(f'{source} missing {len(missing)}/{len(ids)} GT samples; first: {missing[:5]}')
            aligned = []
            for clean in self.rows:
                overlay = lookup[clean['sample_id']]
                for key in ('sample_id', 'scene_id', 'type'):
                    if overlay.get(key) != clean.get(key):
                        raise ValueError(f'{source} manifest identity mismatch: {clean["sample_id"]}/{key}')
                aligned.append(overlay['precomputed'])
            self.overlays.append(aligned)
        print(f'[mixed-depth] samples={len(self)} sources={SOURCE_NAMES} ratio={self.source_ratio} '
              f'mesh_drop_probability={self.mesh_drop_probability}; complete manifest coverage', flush=True)

    @staticmethod
    def _path(manifest, name):
        path = Path(name)
        return path if path.is_absolute() else manifest.parent / path

    def make_training_sampler(self, batch_size_per_gpu):
        return MixedDepthResumableSampler(self, batch_size_per_gpu, self.mixture_seed)

    def __getitem__(self, index):
        training = isinstance(index, tuple)
        idx, source, dropped = index if training else (index, 2, False)
        if source not in (0, 1, 2):
            raise ValueError(f'Invalid depth source {source}')
        row = self.rows[idx]
        base_path = Path(row['precomputed'])
        archive = torch.load(base_path, map_location='cpu', weights_only=False, mmap=True)
        for key in ('sample_id', 'scene_id', 'type'):
            if archive['identity'].get(key) != row.get(key):
                raise ValueError(f'GT archive identity mismatch: {row["sample_id"]}/{key}')
        result = self._read_row(row, archive)
        spatial = result['bbox_tsdf'].clone()  # never modify mmap-backed base fields
        if source != 2:
            path = self.overlays[source][idx]
            overlay = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            if overlay.get('version') != OVERLAY_VERSIONS[source]:
                raise ValueError(f'Unexpected {SOURCE_NAMES[source]} overlay version: {path}')
            if overlay['identity'] != archive['identity']:
                raise ValueError(f'Overlay/base identity mismatch: {path}')
            stat = base_path.stat()
            reference = overlay['base']
            if (Path(reference['path']).resolve() != base_path.resolve() or
                    reference['size'] != stat.st_size or reference['mtime_ns'] != stat.st_mtime_ns):
                raise ValueError(f'Overlay references a different or changed clean base: {path}')
            tsdf, counts = overlay['tsdf'], overlay['observation_count']
            if (tuple(tsdf.shape) != (32, 32, 32) or tuple(counts.shape) != (32, 32, 32)
                    or not torch.isfinite(tsdf).all() or (tsdf.abs() > 1.00001).any()
                    or counts.dtype not in (torch.int16, torch.int32, torch.int64)
                    or (counts < 0).any() or abs(float(overlay['truncation_m']) - 0.025) > 1e-8):
                raise ValueError(f'Invalid TSDF/observation overlay: {path}')
            spatial[7] = tsdf.float()
            spatial[8] = (counts > 0).float()
        if dropped:
            spatial[7:9].fill_(1.0)
        result['bbox_tsdf'] = spatial
        if training:
            result['_depth_source'] = torch.tensor(source, dtype=torch.int64)
            result['_mesh_dropped'] = torch.tensor(dropped, dtype=torch.bool)
        return result

    def __str__(self):
        return (f'{type(self).__name__}: {len(self)} clean targets, VGGT:ARKit:GT={self.source_ratio}, '
                f'per-sample mesh dropout={self.mesh_drop_probability}')
