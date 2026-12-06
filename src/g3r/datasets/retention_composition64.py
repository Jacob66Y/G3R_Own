"""Virtual integer-weight composition over immutable, separately named pools."""
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
from torch.utils.data import Dataset
from .centered_shared64 import CenteredShared64
from .object_bbox_tsdf_mixed_depth_v6 import MixedDepthResumableSampler


class CompositionSampler(MixedDepthResumableSampler):
    def state_dict(self):
        state = super().state_dict()
        state['composition'] = self.dataset.composition_hash
        return state

    def load_state_dict(self, state):
        if state.get('composition') != self.dataset.composition_hash:
            raise ValueError('Changed object/chunk composition since checkpoint')
        super().load_state_dict(state)


class RetentionComposition64(Dataset):
    def __init__(self, roots, image_size=512, source_ratio=(9,3,4),
                 mesh_drop_probability=.05, mixture_seed=20261016):
        self.manifest = Path(roots)
        config = json.loads(self.manifest.read_text())
        if config['schema'] != 'ss_retention_composition_v1':
            raise ValueError('Wrong composition schema')
        self.composition_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        self.source_ratio = tuple(source_ratio)
        self.mesh_drop_probability = float(mesh_drop_probability)
        self.mixture_seed = mixture_seed
        self.value_range = (0.,1.)
        self.parts, self.ends, self.labels = [], [], []
        total = 0
        for part in config['parts']:
            weight = part['repeat']
            if type(weight) is not int or weight < 1:
                raise ValueError('Composition weights must be positive integers')
            path = Path(part['manifest'])
            if not path.is_absolute(): path = self.manifest.parent / path
            stat = path.stat()
            saved = part['fingerprint']
            if (stat.st_size, stat.st_mtime_ns) != (saved['size'], saved['mtime_ns']):
                raise ValueError('Composition source manifest changed: ' + str(path))
            dataset = CenteredShared64(path, image_size, source_ratio, mesh_drop_probability, mixture_seed)
            if len(dataset) != part['rows'] or any(row['kind'] != part['kind'] for row in dataset.rows):
                raise ValueError('Composition manifest count/kind mismatch: ' + part['label'])
            if part['label'] in self.labels: raise ValueError('Duplicate pool label')
            self.parts.append(dataset); self.labels.append(part['label'])
            total += len(dataset) * weight
            self.ends.append(total)
        if not total: raise ValueError('Empty composition')
        self.composition = config

    def __len__(self): return self.ends[-1]

    def locate(self, index):
        if not 0 <= index < len(self): raise IndexError(index)
        part = bisect_right(self.ends, index)
        start = self.ends[part-1] if part else 0
        return part, (index-start) % len(self.parts[part])

    def __getitem__(self, index):
        training = isinstance(index, tuple)
        idx, source, dropped = index if training else (index,2,False)
        part, row = self.locate(idx)
        return self.parts[part][(row,source,dropped) if training else row]

    def make_training_sampler(self, batch_size_per_gpu):
        return CompositionSampler(self, batch_size_per_gpu, seed=self.mixture_seed)

    def __str__(self):
        return 'RetentionComposition64: ' + ', '.join(
            f"{p['label']}={p['rows']}x{p['repeat']}" for p in self.composition['parts'])
