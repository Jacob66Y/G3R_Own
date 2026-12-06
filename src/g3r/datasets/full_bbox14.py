"""Shared bbox14 cache, global64, exact 40:60/9:3:4 sampler, stage-specific targets."""
import json
import math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .bbox12_balanced64 import BBox12Balanced64
from .observed_balanced64 import SOURCES
from .bbox12_sampler import BBox12SourceSampler
from ..utils.data_utils import ResumableSampler
from .bbox12_io.common import read, digest, fingerprint, check_depth, load_pt, sha
from .bbox12_io.geometry import validate_features
from .shape_tsdf_observed import ShapeTSDFObservedDataset


class FullSourceSampler(BBox12SourceSampler):
    def __init__(self,dataset,batch_size_per_gpu,seed=20261027):
        ResumableSampler.__init__(self,dataset,seed=seed)
        self.local_batch=int(batch_size_per_gpu)
        self.global_batch=self.local_batch*self.world_size
        if self.world_size!=8 or self.local_batch!=8:
            raise ValueError('Full training requires 8 GPUs x 8 samples = global64')
        if len(dataset)%320:raise ValueError('Epoch must contain complete five-update cycles')
        self.quota=(36,12,16)
        self.num_samples=len(dataset)//self.world_size
        self.total_size=len(dataset)


class FullSSBBox14Dataset(BBox12Balanced64):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.virtual_size=math.ceil(max(len(self.kind_indices[0])/192,len(self.kind_indices[1])/128))*320

    def make_training_sampler(self,batch_size_per_gpu):
        return FullSourceSampler(self,batch_size_per_gpu,self.mixture_seed)


def load_spatial(row,source):
    if fingerprint(row['geometry']) != row['geometry_fingerprint']:
        raise ValueError('BBox geometry changed')
    with np.load(row['geometry'],allow_pickle=False) as a:
        meta=json.loads(str(a['metadata'].item()))
        if any(meta[k]!=row[k] for k in ('sample_id','scene_id','contract_hash')):
            raise ValueError('BBox identity mismatch')
        bbox=a['bbox12'].copy();matrix=a['bbox_to_world'].copy()
        validate_features(bbox,a['positive_occupancy'],a['negative_occupancy'])
    field=load_pt(row['sources'][source])
    if field['source']!=source:raise ValueError('Wrong source')
    tsdf,obs=check_depth(field,row,row['native_contract_hash'])
    return torch.from_numpy(np.concatenate((bbox,tsdf[None].astype(np.float32),obs[None].astype(np.float32)))),torch.from_numpy(matrix)


class FullShapeBBox14Dataset(FullSSBBox14Dataset):
    def __init__(self,roots,shape_cache,normalization,**kwargs):
        super().__init__(roots,**kwargs)
        self.mean=torch.tensor(normalization['mean'])[None]
        self.std=torch.tensor(normalization['std'])[None]
        if self.mean.shape!=(1,32) or self.std.shape!=(1,32) or not (self.std>0).all():
            raise ValueError('Wrong shape normalization')
        root=Path(shape_cache);done=read(root/'complete.json');contract=read(root/'contract.json')
        if not done['complete'] or done['contract_hash']!=digest(contract) or contract['bbox_contract']!=read(roots)['cache_contract']:
            raise ValueError('Finalize matching bbox14 shape targets before training')
        manifest=root/'trainval.jsonl'
        if sha(manifest)!=done['manifest_sha256']:raise ValueError('Shape manifest changed')
        shapes={}
        for line in manifest.read_text().splitlines():
            r=json.loads(line)
            if r['sample_id'] in shapes:raise ValueError('Duplicate shape ID')
            shapes[r['sample_id']]=r
        if shapes.keys()!={r['sample_id'] for r in self.rows}:raise ValueError('Shape/SS sample coverage mismatch')
        for r in self.rows:
            s=shapes[r['sample_id']]
            if any(r[k]!=s[k] for k in ('scene_id','kind','split')):raise ValueError('Shape identity mismatch')
            r['shape_record']=s
        self.contract_hash=digest(dict(pool=self.contract_hash,shape=done))

    def __getitem__(self,ticket):
        idx,source,drop=ticket if isinstance(ticket,tuple) else (ticket%len(self.rows),2,False)
        r=self.rows[idx];record=r['shape_record']
        if fingerprint(record['path'])!=record['fingerprint']:raise ValueError('Prepared shape changed')
        a=load_pt(record['path']);coords=a['coords'].int();feats=a['feats'].float();glob=a['global_features'].float()
        field,matrix=load_spatial(r,SOURCES[source]);n=len(coords)
        if not torch.equal(matrix.float(),a['bbox_to_world'].float()):raise ValueError('Shape/bbox crop mismatch')
        if a['sample_id']!=r['sample_id'] or a['scene_id']!=r['scene_id'] or a['resolution']!=32:
            raise ValueError('Wrong shape payload')
        if r['kind']=='chunk' and a['retained_object_ids']:raise ValueError('Chunk target must remove every object')
        if coords.shape!=(n,3) or not n or coords.min()<0 or coords.max()>=32 or len(coords.unique(dim=0))!=n:
            raise ValueError('Invalid shape support')
        if feats.shape!=(n,32) or glob.shape!=(n,1024) or not torch.isfinite(feats).all() or not torch.isfinite(glob).all():
            raise ValueError('Invalid shape features')
        if drop:field[12:14].fill_(1.)
        with Image.open(r['image']) as im:
            image=torch.from_numpy(np.array(im.convert('RGB').resize((512,512),Image.Resampling.LANCZOS),copy=True)).permute(2,0,1).float()/255
        return dict(coords=coords,feats=(feats-self.mean)/self.std,global_features=glob,bbox_tsdf=field,cond=image,
                    _kind=torch.tensor(int(r['kind']=='chunk')),_depth_source=torch.tensor(source),_mesh_dropped=torch.tensor(bool(drop)))

    @staticmethod
    def collate_fn(batch,split_size=None):
        # Eight samples -> eight one-sample microbatches, no support truncation.
        count=1 if split_size is None else split_size
        if len(batch)%count:raise ValueError('Unequal microbatches')
        size=len(batch)//count;result=[]
        for start in range(0,len(batch),size):
            items=batch[start:start+size];packed=ShapeTSDFObservedDataset.collate_fn(items)
            for key in ('_kind','_depth_source','_mesh_dropped'):packed[key]=torch.stack([r[key] for r in items])
            result.append(packed)
        return result[0] if split_size is None else result
