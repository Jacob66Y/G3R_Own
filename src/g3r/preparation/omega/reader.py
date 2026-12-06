"""Reference training reader: no old global features or depth sources are read.

Use num_workers=0 initially. A sample references one mmap-backed scene cache;
do not let a DataLoader collate or replicate these tensors across many workers.
Call aggregate_crop inside the trainable DDP model forward, not in this reader.
"""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .common import SCHEMA,read,digest,sha,lines,load_pt,check_stamp


class PreparedDataset(torch.utils.data.Dataset):
    def __init__(self,root,stage):
        if stage not in ('ss','shape'):raise ValueError('stage must be ss or shape')
        root=Path(root);c=read(root/'contract.json');done=read(root/'complete.json')
        if not done['complete'] or done['schema']!=SCHEMA or done['contract_hash']!=digest(c):
            raise ValueError('Preparation is not finalized')
        manifest=done['manifests'][stage]
        if sha(manifest['path'])!=manifest['sha256']:raise ValueError('Manifest changed')
        self.rows=list(lines(manifest['path'])); self.stage=stage;self.contract_hash=digest(c)
        if len(self.rows)!=done['samples']:raise ValueError('Manifest sample count mismatch')
        self._scene_id=None;self._scene=None

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        if row['stage']!=self.stage or row['schema']!=SCHEMA or row['split'] not in ('train','val'):
            raise ValueError('Sample stage/schema/split mismatch')
        check_stamp(row['bbox_fingerprint']);check_stamp(row['image_fingerprint'])
        target=row[self.stage+'_target'];check_stamp(target['fingerprint']);value=load_pt(target['path'])
        matrix=torch.tensor(row['bbox_to_world'],dtype=torch.float32)
        if self.stage=='ss':
            for key in target['key']:value=value[key]
            x=value.float().clone()
            coords=torch.stack(torch.meshgrid(*[torch.arange(16) for _ in range(3)],indexing='ij'),-1).reshape(-1,3)
            resolution=16
        else:
            coords=value[target['coords_key']].int().clone();x=value[target['feats_key']].float().clone();resolution=32
        del value
        with np.load(row['bbox_path'],allow_pickle=False) as payload:
            if not np.array_equal(payload['bbox_to_world'],matrix.numpy()):raise ValueError('Changed crop')
            bbox=torch.from_numpy(payload['bbox12'].copy())
        with Image.open(row['image']) as image:
            rgb=np.array(image.convert('RGB').resize((512,512),Image.Resampling.LANCZOS),copy=True)
        if self._scene_id!=row['scene_id']:
            self._scene=None
            receipt=read(Path(row['scene_features']).with_name('features.receipt.json'))
            if receipt['contract_hash']!=self.contract_hash or not receipt['complete']:
                raise ValueError('Wrong per-view feature receipt')
            for output in receipt['outputs']:check_stamp(output)
            scene=load_pt(row['scene_features'])
            if scene['schema']!=SCHEMA or scene['scene_id']!=row['scene_id'] or scene['contract_hash']!=self.contract_hash:
                raise ValueError('Wrong per-view features')
            self._scene=scene;self._scene_id=row['scene_id']
        scene=self._scene
        world=((coords.float()+.5)/resolution-.5)@matrix[:3,:3].T+matrix[:3,3]
        return dict(sample_id=row['sample_id'],scene_id=row['scene_id'],kind=row['kind'],split=row['split'],
            x_0=x,coords=coords,bbox12=bbox,bbox_to_world=matrix,query_world=world,
            cond_rgb=torch.from_numpy(rgb).permute(2,0,1).float()/255,
            per_view_features=scene['patches'],cameras=scene['cameras'],grid=scene['grids'][str(resolution)],
            room_dimensions=scene['dimensions'])


def choose_cameras(sample,generator=None,omega_probability=.5):
    if not 0<=omega_probability<=1:raise ValueError('Invalid camera probability')
    branch='omega' if torch.rand((),generator=generator).item()<omega_probability else 'gt'
    return branch,sample['cameras'][branch]
