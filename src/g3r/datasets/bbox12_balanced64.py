"""Finalized bbox12 cache with the established balanced three-source sampler."""
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .bbox12_sampler import BBox12SourceSampler
from .bbox12_io.common import read, digest, sha, fingerprint, lines
from .bbox12_io.geometry import SCHEMA, TSDF_INDEX, OBSERVATION_INDEX
from .bbox12_io.sample_reader import load_sample

SOURCES = ('vggt', 'arkit', 'gt')


class BBox12Balanced64(Dataset):
    def __init__(self, roots, image_size=512, source_ratio=(9,3,4),
                 mesh_drop_probability=0.05, mixture_seed=20261027, condition_channels=14):
        if condition_channels not in (12,14):
            raise ValueError('Requires 12 or 14 channels')
        self.condition_channels = condition_channels
        expected_dropout = 0.05 if condition_channels == 14 else 0.0
        if tuple(source_ratio) != (9,3,4) or mesh_drop_probability != expected_dropout or image_size != 512:
            raise ValueError('Requires 9:3:4, 5% mesh dropout and 512 RGB')
        self.source_ratio = tuple(source_ratio)
        self.mesh_drop_probability = mesh_drop_probability
        self.mixture_seed = mixture_seed
        self.value_range = (0.,1.)
        c = read(roots)
        self.contract_hash = digest(c)
        if c['schema'] != 'bbox12_balanced64_pool_v1':
            raise ValueError('Wrong pool schema')
        self.rows, self.kind_indices, seen = [], [[],[]], set()
        if [p['kind'] for p in c['parts']] != ['object','chunk']:
            raise ValueError('Requires exactly object and chunk pools')
        for part in c['parts']:
            p = Path(part['manifest'])
            print('[manifest] Reading', part['kind'], part['rows'], flush=True)
            if fingerprint(p) != part['fingerprint'] or sha(p) != part['sha256']:
                raise ValueError('Manifest changed after finalization')
            before = len(self.rows)
            for r in lines(p):
                if (r['schema'] != SCHEMA or r['contract_hash'] != c['cache_contract']
                        or r['pool'] != 'trainval' or r['split'] not in ('train','val')
                        or r['kind'] != part['kind'] or r['sample_id'] in seen
                        or set(r['sources']) != set(SOURCES)):
                    raise ValueError('Invalid/duplicate/test row or missing source')
                seen.add(r['sample_id'])
                self.kind_indices[int(r['kind'] == 'chunk')].append(len(self.rows))
                self.rows.append(r)
            if len(self.rows)-before != part['rows'] or fingerprint(p) != part['fingerprint']:
                raise ValueError('Manifest count mismatch or changed during read')
        if not all(self.kind_indices):
            raise ValueError('Both pools required')
        self.virtual_size = math.ceil(max(len(self.kind_indices[0])/96, len(self.kind_indices[1])/64))*160

    def __len__(self):
        return self.virtual_size

    def __getitem__(self, ticket):
        idx, source, drop = ticket if isinstance(ticket,tuple) else (ticket % len(self.rows),2,False)
        row = self.rows[idx]
        if fingerprint(row['geometry']) != row['geometry_fingerprint']:
            raise ValueError('Geometry changed since finalization')
        data = load_sample(row, SOURCES[source])
        drop = bool(drop) and self.condition_channels == 14
        if self.condition_channels == 12:
            data['bbox_tsdf'] = data['bbox_tsdf'][:12].contiguous()
        if drop:
            data['bbox_tsdf'][TSDF_INDEX:OBSERVATION_INDEX+1].fill_(1.)
        data.update(_depth_source=torch.tensor(source), _mesh_dropped=torch.tensor(bool(drop)),
                    _kind=torch.tensor(int(row['kind'] == 'chunk')))
        return data

    def make_training_sampler(self, batch_size_per_gpu):
        return BBox12SourceSampler(self,batch_size_per_gpu,self.mixture_seed)

    def __str__(self):
        return f'BBox12Balanced64: objects={len(self.kind_indices[0])}, chunks={len(self.kind_indices[1])}; {self.condition_channels}x64^3'
