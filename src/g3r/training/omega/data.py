"""Lazy microbatch reader. All tensor/RGB reads are resolved through SSD index."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from g3r.training.omega.storage import connect,require_ssd
from g3r.preparation.omega.common import read,sha,check_stamp,load_pt,SCHEMA


class Dataset:
    def __init__(self,root,stage):
        self.root=Path(root);require_ssd(self.root);self.stage=stage
        self.ready=read(self.root/'ready.json')
        if sha(self.root/'stage.sqlite')!=self.ready['index_sha256']:raise ValueError('SSD index changed')
        self.db=connect(self.root/'stage.sqlite',True);self.paths={};self.mounts=set();self.scene_id=None;self.scene=None
        self.kinds=[np.array([r[0] for r in self.db.execute('SELECT id FROM samples WHERE kind=? ORDER BY id',(kind,))],dtype=np.int64) for kind in ('object','chunk')]
        if not all(map(len,self.kinds)):raise ValueError('Both sample pools required')
        norm=read(Path(__file__).parent/'shape_recipe_base.json')['dataset']['args']['normalization']
        self.mean=torch.tensor(norm['mean'])[None];self.std=torch.tensor(norm['std'])[None]

    def path(self,source):
        # Do not resolve()/stat() the original AFS path during training.
        if source not in self.paths:
            row=self.db.execute('SELECT dest,local FROM files WHERE source=?',(source,)).fetchone()
            if row is None or row[1] is None:raise ValueError('Input absent from finalized SSD index: '+source)
            record=json.loads(row[1]);dest=Path(row[0]);device=dest.stat().st_dev
            if device not in self.mounts:require_ssd(dest);self.mounts.add(device)
            self.paths[source]=(str(dest),record)
        dest,record=self.paths[source];check_stamp(record)
        return dest

    def sample(self,index):
        record=self.db.execute('SELECT record FROM samples WHERE id=?',(int(index),)).fetchone()
        if record is None:raise IndexError(index)
        r=json.loads(record[0]);target=r[self.stage+'_target'];value=load_pt(self.path(target['path']))
        matrix=torch.tensor(r['bbox_to_world'],dtype=torch.float32)
        if self.stage=='ss':
            for key in target['key']:value=value[key]
            x=value.float().clone();res=16
            coords=torch.stack(torch.meshgrid(*[torch.arange(16) for _ in range(3)],indexing='ij'),-1).reshape(-1,3)
            if x.shape!=(8,16,16,16):raise ValueError('Invalid SS target')
        else:
            coords=value[target['coords_key']].int().clone();x=value[target['feats_key']].float().clone();res=32
            if coords.ndim!=2 or coords.shape[1]!=3 or x.shape!=(len(coords),32) or not len(coords) or (coords<0).any() or (coords>=32).any():raise ValueError('Invalid shape target')
            x=(x-self.mean)/self.std
        if not torch.isfinite(x).all():raise ValueError('Nonfinite latent')
        with np.load(self.path(r['bbox_path']),allow_pickle=False) as p:
            if not np.array_equal(p['bbox_to_world'],matrix.numpy()):raise ValueError('Crop changed')
            bbox=torch.from_numpy(p['bbox12'].copy()).float()
        if bbox.shape!=(12,64,64,64) or not torch.isfinite(bbox).all():raise ValueError('Invalid bbox12')
        with Image.open(self.path(r['image'])) as im:
            rgb=torch.from_numpy(np.array(im.convert('RGB').resize((512,512),Image.Resampling.LANCZOS),copy=True)).permute(2,0,1).float()/255
        if self.scene_id!=r['scene_id']:
            self.scene=None;scene=load_pt(self.path(r['scene_features']))
            if scene['schema']!=SCHEMA or scene['scene_id']!=r['scene_id'] or scene['contract_hash']!=self.ready['source']['contract_hash']:
                raise ValueError('Feature identity mismatch')
            if scene['patches'].ndim!=3 or scene['patches'].shape[1:]!=(1024,9216):raise ValueError('Invalid cached feature dimensions')
            self.scene=scene;self.scene_id=r['scene_id']
        scene=self.scene
        return dict(x=x,coords=coords,bbox=bbox,rgb=rgb,world=((coords.float()+.5)/res-.5)@matrix[:3,:3].T+matrix[:3,3],
                    patches=scene['patches'],cameras=scene['cameras'],grid=scene['grids'][str(res)],dimensions=scene['dimensions'],sample_id=r['sample_id'])


class Sampler:
    """Shuffled pools without replacement; exact legacy 5-update 40:60 schedule."""
    def __init__(self,pools,seed=20261027):
        self.pools=pools;self.generator=torch.Generator().manual_seed(seed);self.orders=[[],[]];self.offsets=[0,0]
    def take(self,kind,n):
        result=[]
        while len(result)<n:
            if self.offsets[kind]==len(self.orders[kind]):
                self.orders[kind]=torch.randperm(len(self.pools[kind]),generator=self.generator).tolist();self.offsets[kind]=0
            size=min(n-len(result),len(self.orders[kind])-self.offsets[kind]);start=self.offsets[kind]
            result.extend(int(self.pools[kind][j]) for j in self.orders[kind][start:start+size]);self.offsets[kind]+=size
        return result
    def batch(self,step):
        chunks=(26,26,24,26,26)[step%5]
        values=self.take(0,64-chunks)+self.take(1,chunks)
        return [values[i] for i in torch.randperm(64,generator=self.generator).tolist()]
    def state_dict(self):return dict(rng=self.generator.get_state(),orders=self.orders,offsets=self.offsets)
    def load_state_dict(self,s):self.generator.set_state(s['rng']);self.orders=s['orders'];self.offsets=s['offsets']


def to_device(sample,device,branch):
    def move(v):
        if torch.is_tensor(v):return v.to(device)
        if isinstance(v,dict):return {k:move(x) for k,x in v.items()}
        return v
    result={k:move(v) for k,v in sample.items() if k!='cameras'}
    result['camera']=move(sample['cameras'][branch]);return result
