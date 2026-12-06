"""Portable GT-support shape archives for objects and partially retained chunks."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from ..modules.sparse import SparseTensor
from ..utils.data_utils import load_balanced_group_indices


class ShapeTSDFObservedDataset(Dataset):
    """Normalize target SLat, preserve GT support, load all three conditions.

    Images and archives are relative to the manifest unless explicitly absolute.
    No random recentering, axis permutation, occupancy prediction or room-mask
    filtering is performed. A chunk target already includes its retained objects.
    """
    def __init__(self, roots, normalization, resolution=32, image_size=512):
        self.manifest = Path(roots).resolve()
        self.rows = [json.loads(s) for s in self.manifest.read_text().splitlines() if s.strip()]
        if not self.rows:
            raise ValueError('Empty shape manifest')
        self.resolution, self.image_size = resolution, image_size
        self.mean = torch.tensor(normalization['mean'], dtype=torch.float32)[None]
        self.std = torch.tensor(normalization['std'], dtype=torch.float32)[None]
        if self.mean.shape != (1, 32) or self.std.shape != (1, 32) or not (self.std > 0).all():
            raise ValueError('Expected released 32-channel shape normalization')
        self.loads = [int(r['shape_tokens']) for r in self.rows]
        self.value_range = (0, 1)

    def resolve(self, value):
        """Resolve a manifest-relative data path without importing source code."""
        p = Path(value)
        return p if p.is_absolute() else self.manifest.parent / p

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        """Read and validate one trusted local archive before normalization."""
        row = self.rows[index]
        a = torch.load(self.resolve(row['precomputed']), map_location='cpu', weights_only=False)
        if a.get('schema') != 'shape_tsdf_observed_v1' or a['resolution'] != self.resolution:
            raise ValueError('Wrong shape archive schema/resolution')
        coords = a['coords'].int().contiguous()
        feats = a['feats'].float()
        glob = a['global_features'].float()
        field = a['bbox_tsdf_observed'].float()
        n = len(coords)
        if n != row['shape_tokens'] or n == 0 or coords.shape != (n, 3):
            raise ValueError('Invalid GT shape support')
        if coords.min() < 0 or coords.max() >= self.resolution or len(torch.unique(coords, dim=0)) != n:
            raise ValueError('Duplicate/out-of-range shape coordinates')
        if feats.shape != (n, 32) or glob.shape != (n, 1024):
            raise ValueError('Feature/support mismatch')
        if field.shape != (9, self.resolution, self.resolution, self.resolution):
            raise ValueError('Wrong spatial field dimensions')
        for tensor in (feats, glob, field):
            if not torch.isfinite(tensor).all():
                raise ValueError('Nonfinite training feature')
        if not torch.all((field[8] == 0) | (field[8] == 1)) or torch.any(field[7][field[8] == 0] != 0):
            raise ValueError('Invalid TSDF observation contract')
        with Image.open(self.resolve(row['image'])) as im:
            if im.size != (self.image_size, self.image_size):
                raise ValueError('Expected prevalidated 512px crop')
            image = torch.from_numpy(np.array(im.convert('RGB'), copy=True)).permute(2, 0, 1).float()/255
        return dict(coords=coords, feats=(feats-self.mean)/self.std, global_features=glob,
                    bbox_tsdf=field, cond=image)

    @staticmethod
    def collate_fn(batch, split_size=None):
        """Pack variable-length tokens and align dense fields to local batch IDs."""
        groups = ([list(range(len(batch)))] if split_size is None else
                  load_balanced_group_indices([len(x['coords']) for x in batch], split_size))
        output = []
        for group in groups:
            items = [batch[i] for i in group]
            coords = torch.cat([torch.cat([torch.full((len(x['coords']), 1), b, dtype=torch.int32),
                                          x['coords']], 1) for b, x in enumerate(items)])
            layout, start = [], 0
            for item in items:
                layout.append(slice(start, start+len(item['coords'])))
                start += len(item['coords'])
            def sparse(key):
                values = torch.cat([x[key] for x in items])
                result = SparseTensor(feats=values, coords=coords)
                result._shape = torch.Size([len(items), values.shape[-1]])
                result.register_spatial_cache('layout', layout)
                return result
            output.append(dict(x_0=sparse('feats'), cond_3D=sparse('global_features'),
                               bbox_tsdf=torch.stack([x['bbox_tsdf'] for x in items]),
                               cond=torch.stack([x['cond'] for x in items])))
        return output[0] if split_size is None else output
