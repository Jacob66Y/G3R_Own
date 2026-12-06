"""Chunk-only native32 cache reader and resumable exact-source sampler."""
import hashlib
import json
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from ..utils.data_utils import ResumableSampler
from .global_token_sample import load_sample, SCHEMA

SOURCES = ('vggt', 'arkit', 'gt')


class ChunkSourceSampler(ResumableSampler):
    def __init__(self, dataset, batch_size_per_gpu, seed=20261027):
        super().__init__(dataset, seed=seed)
        self.local_batch = int(batch_size_per_gpu)
        self.global_batch = self.local_batch * self.world_size
        if self.global_batch != 32 or dataset.mode != 'train':
            raise ValueError('Requires global batch 32 and a training pool')
        self.quota = (18, 6, 8)

    def __iter__(self):
        if self.idx % self.local_batch:
            raise ValueError('Resume must be on an optimizer batch boundary')
        g = torch.Generator().manual_seed(self.seed + self.epoch * 1000000007)
        order = torch.randperm(len(self.dataset.rows), generator=g).tolist()
        order = (order * math.ceil(len(self.dataset) / len(order)))[:len(self.dataset)]
        for batch in range(self.idx // self.local_batch, len(self.dataset) // 32):
            g = torch.Generator().manual_seed(
                (self.seed + self.epoch * 1000000007 + batch * 1000003) % (2**63 - 1))
            sources = torch.repeat_interleave(torch.arange(3), torch.tensor(self.quota))
            sources = sources[torch.randperm(32, generator=g)]
            for offset in range(self.local_batch):
                slot = self.rank * self.local_batch + offset
                yield order[batch * 32 + slot], int(sources[slot]), False

    def state_dict(self):
        return dict(super().state_dict(), contract=self.dataset.contract_hash,
                    local_batch=self.local_batch, world_size=self.world_size, seed=self.seed)

    def load_state_dict(self, state):
        expected = self.state_dict()
        for key in ('contract', 'local_batch', 'world_size', 'seed'):
            if state.get(key) != expected[key]:
                raise ValueError('Sampler resume mismatch: ' + key)
        super().load_state_dict(state)


class ObservedChunks32(Dataset):
    def __init__(self, roots, image_size=512, source_ratio=(9, 3, 4),
                 mesh_drop_probability=0.0, mixture_seed=20261027):
        if tuple(source_ratio) != (9, 3, 4) or mesh_drop_probability != 0 or image_size != 512:
            raise ValueError('Requires 9:3:4, zero mesh dropout, 512 RGB')
        self.source_ratio = tuple(source_ratio)
        self.mesh_drop_probability = 0.0
        self.mixture_seed = mixture_seed
        self.value_range = (0., 1.)
        c = json.loads(Path(roots).read_text())
        self.contract_hash = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
        if c['schema'] != 'observed_chunks_pool_v1' or c['mode'] != 'train':
            raise ValueError('Wrong pool schema/mode')
        self.mode = c['mode']
        allowed = set(c['allowed_splits'])
        if allowed != {'train', 'val'}:
            raise ValueError('Invalid split selection')
        p = Path(c['manifest'])
        st = p.stat()
        if (st.st_size, st.st_mtime_ns) != (c['fingerprint']['size'], c['fingerprint']['mtime_ns']):
            raise ValueError('Manifest changed')
        self.rows = []
        seen = set()
        total = 0
        with p.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                total += 1
                if (row['schema'] != SCHEMA or row['pool'] != 'trainval'
                        or row['split'] not in ('train', 'val') or row['kind'] != 'chunk'
                        or row['sample_id'] in seen or set(row['sources']) != set(SOURCES)):
                    raise ValueError('Invalid, duplicate, test, or object row')
                seen.add(row['sample_id'])
                if row['split'] in allowed:
                    self.rows.append(row)
        if total != c['total_rows'] or len(self.rows) != c['selected_rows'] or not self.rows:
            raise ValueError('Pool count mismatch/empty pool')
        self.virtual_size = math.ceil(len(self.rows) / 32) * 32

    def __len__(self):
        return self.virtual_size

    def __getitem__(self, ticket):
        if isinstance(ticket, tuple):
            index, source, drop = ticket
            if drop:
                raise ValueError('Mesh dropout disabled')
        else:
            index = ticket % len(self.rows)
            # Stable source for direct inspection; training always supplies source tickets.
            slot = int(hashlib.sha256(self.rows[index]['sample_id'].encode()).hexdigest()[:8], 16) % 16
            source = 0 if slot < 9 else 1 if slot < 12 else 2
        data = load_sample(self.rows[index], SOURCES[source])
        data.update(_depth_source=torch.tensor(source), _mesh_dropped=torch.tensor(False),
                    _kind=torch.tensor(1))
        return data

    def make_training_sampler(self, batch_size_per_gpu):
        return ChunkSourceSampler(self, batch_size_per_gpu, self.mixture_seed)

    def __str__(self):
        return f'ObservedChunks32: {self.mode}, chunks={len(self.rows)}, objects=0, mesh drop=0'
