"""Strict v6 loader; preserve FP32 fields and unmasked GT-object supervision."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class ObjectBBoxTSDFObservedV6(Dataset):
    """Return target-only SS mean, crop image, global field and9-channel condition."""
    def __init__(self, roots, image_size=512, validate_files=True):
        self.manifest = Path(roots)
        self.rows = [json.loads(line) for line in self.manifest.read_text().splitlines() if line]
        self.image_size = image_size
        self.value_range = (0., 1.)
        if not self.rows:
            raise ValueError(f'Empty training/validation manifest: {roots}')
        for row in self.rows if validate_files else []:
            for key in ['precomputed', 'image']:
                if not Path(row[key]).is_file():
                    raise FileNotFoundError(row[key])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        """Reject legacy/masked/rejected archives; never silently drop validity."""
        row = self.rows[index]
        return self._read_row(row)

    def _read_row(self, row, archive=None):
        a = archive if archive is not None else torch.load(
            row['precomputed'], map_location='cpu', weights_only=False, mmap=True)
        if a['version'] != 6 or not a['summary']['accepted']:
            raise ValueError('Expected accepted v6 archive')
        if a['provenance']['room_mask_applied'] is not False:
            raise ValueError('v6 geometry must not have a room mask')
        field = a['conditioning']['bbox7_tsdf_obs_condition_32']
        observed = a['conditioning']['tsdf_observation_count_32_audit_only'].to(torch.int32)>0
        if not torch.equal(field[8], observed.float()):
            raise ValueError('Observation channel/counts mismatch')
        with Image.open(row['image']) as im:
            im = im.convert('RGB')
            if im.size != (self.image_size, self.image_size):
                im = im.resize((self.image_size,self.image_size), Image.Resampling.LANCZOS)
            image = np.array(im, copy=True)
        result = {'x_0': a['targets']['ss_latent_unmasked'].float().contiguous(),
                  'cond': torch.from_numpy(image).permute(2,0,1).float()/255,
                  'cond_3D': a['conditioning']['global_ss_condition_16_flat'].float().contiguous(),
                  'bbox_tsdf': field.float().contiguous()}
        expected = {'x_0': (8,16,16,16), 'cond': (3,self.image_size,self.image_size),
                    'cond_3D': (4096,1024), 'bbox_tsdf': (9,32,32,32)}
        for key, value in result.items():
            if tuple(value.shape) != expected[key] or not torch.isfinite(value).all():
                raise ValueError(f'Invalid training tensor {key}: {value.shape}')
        return result

    def __str__(self):
        return f'{type(self).__name__}: {len(self)} objects, target-only unmasked latent, FP32 global, bbox7+TSDF+observed'
