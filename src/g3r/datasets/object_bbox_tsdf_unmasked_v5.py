"""Isolated v5 loader: unmasked target supervision and lossless FP32 fields.

Do not load these archives with the v4 loader: that loader deliberately casts
global features to FP16 and expects a room-masked target. This class preserves
the new contract and refuses visibility-rejected candidates.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

class ObjectBBoxTSDFUnmaskedV5(Dataset):
    """Return target-only SS mean plus RGB, global and bbox7/TSDF conditions."""
    def __init__(self,roots,image_size=512,**kwargs):
        self.rows=[json.loads(line) for line in Path(roots).read_text().splitlines() if line]
        self.image_size=image_size;self.value_range=(0.,1.)
        if kwargs:raise ValueError(f'Unsupported v5 options: {kwargs}')
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];a=torch.load(row['precomputed'],map_location='cpu',weights_only=False,mmap=True)
        if a['version']!=5 or not a['summary']['accepted']:raise ValueError('Not an accepted v5 training object')
        assert a['provenance']['room_mask_applied'] is False
        with Image.open(row['image']) as im:
            image=np.array(im.convert('RGB').resize((self.image_size,self.image_size),Image.Resampling.LANCZOS),copy=True)
        result={'x_0':a['targets']['ss_latent_unmasked'].float().contiguous(),
                'cond':torch.from_numpy(image).permute(2,0,1).float()/255,
                'cond_3D':a['conditioning']['global_ss_condition_16_flat'].float().contiguous(),
                'bbox_tsdf':a['conditioning']['bbox7_tsdf_condition_32'].float().contiguous()}
        expected={'x_0':(8,16,16,16),'cond':(3,self.image_size,self.image_size),'cond_3D':(4096,1024),'bbox_tsdf':(8,32,32,32)}
        for k,v in result.items():
            assert tuple(v.shape)==expected[k] and torch.isfinite(v).all()
        return result
