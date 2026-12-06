"""Shape targets + shared bbox7 + selected native64 depth, with resumable quotas."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .shape_tsdf_observed import ShapeTSDFObservedDataset
from .object_bbox_tsdf_mixed_depth_v6 import MixedDepthResumableSampler, SOURCE_NAMES


class ShapeMixtureSampler(MixedDepthResumableSampler):
    """Shuffle repeated datasets within kinds; exact chunk/object batch balance.

    Repetitions are virtual: each row occurs `repeat` times per complete kind
    cycle without copying tensors. Cycles continue across sampler epochs and
    checkpoint resume. Depth-source assignment is an independent RNG stream.
    """
    def __init__(self, dataset, batch_size_per_gpu, seed):
        super().__init__(dataset, batch_size_per_gpu, seed)
        self.kinds = tuple(k for k in ('chunk','object') if any(p['kind']==k for p in dataset.composition['parts']))
        if self.kinds not in (('chunk',),('chunk','object')):
            raise ValueError('Expected chunk-only or chunk/object training')
        if self.global_batch % len(self.kinds):raise ValueError('Cannot balance kinds in this global batch')
        self.kind_quota = tuple(self.global_batch//len(self.kinds) for k in self.kinds)
        self.groups=[]
        for kind in self.kinds:
            segments=[];total=0
            for pool,part in enumerate(dataset.composition['parts']):
                if part['kind']!=kind:continue
                repeat=part['repeat']
                if type(repeat) is not int or repeat<1:raise ValueError('Invalid dataset repetition count')
                n=len(dataset.parts[pool])
                segments.append((total,total+n*repeat,pool,n));total+=n*repeat
            self.groups.append((total,segments))
        self.batches=max(math.ceil(g[0]/q) for g,q in zip(self.groups,self.kind_quota))
        self.num_samples=self.batches*self.local_batch
        self.total_size=self.batches*self.global_batch

    def __iter__(self):
        if self.idx % self.local_batch:raise ValueError('Resume cursor is not an update boundary')
        permutations={}
        for batch in range(self.idx//self.local_batch,self.batches):
            seed=(self.seed+self.epoch*1_000_000_007+batch*1_000_003)%(2**63-1)
            g=torch.Generator().manual_seed(seed)
            sources=torch.repeat_interleave(torch.arange(3),torch.tensor(self.quota))
            sources=sources[torch.randperm(self.global_batch,generator=g)]
            dg=torch.Generator().manual_seed((seed+4_000_000_007)%(2**63-1))
            drops=torch.rand(self.global_batch,generator=dg)<self.dataset.mesh_drop_probability
            tickets=[]
            for group,((n,segments),q) in enumerate(zip(self.groups,self.kind_quota)):
                for offset in range(q):
                    cycle,position=divmod((self.epoch*self.batches+batch)*q+offset,n)
                    key=(group,cycle)
                    if key not in permutations:
                        pg=torch.Generator().manual_seed((self.seed+group*170_000_003+cycle*190_000_009)%(2**63-1))
                        for old in list(permutations):
                            if old[0]==group and old[1]<cycle-1:del permutations[old]
                        permutations[key]=torch.randperm(n,generator=pg)
                    virtual=int(permutations[key][position])
                    for start,end,pool,rows in segments:
                        if start<=virtual<end:
                            tickets.append((pool,(virtual-start)%rows));break
            pg=torch.Generator().manual_seed((seed+8_000_000_009)%(2**63-1))
            order=torch.randperm(self.global_batch,generator=pg)
            for slot in range(self.rank*self.local_batch,(self.rank+1)*self.local_batch):
                pool,row=tickets[int(order[slot])]
                yield pool,row,int(sources[slot]),bool(drops[slot])

    def state_dict(self):
        return dict(super().state_dict(),composition=self.dataset.composition_hash,
                    kind_quota=dict(zip(self.kinds,self.kind_quota)),sampler_version=2)

    def load_state_dict(self,state):
        if (state.get('composition')!=self.dataset.composition_hash or
            state.get('kind_quota')!=dict(zip(self.kinds,self.kind_quota)) or state.get('sampler_version')!=2):
            raise ValueError('Shape dataset repetitions/kind balance changed since checkpoint')
        super().load_state_dict(state)


class ShapeShared64Composition(Dataset):
    def __init__(self, roots, normalization, image_size=512, source_ratio=(9,3,4),
                 mesh_drop_probability=.05, mixture_seed=20261024):
        self.manifest=Path(roots); self.composition=json.loads(self.manifest.read_text())
        if self.composition['schema']!='shape_shared64_repeated_balanced_v2': raise ValueError('Wrong composition')
        self.composition_hash=hashlib.sha256(json.dumps(self.composition,sort_keys=True).encode()).hexdigest()
        self.parts=[]; self.mean=torch.tensor(normalization['mean'])[None];self.std=torch.tensor(normalization['std'])[None]
        if self.mean.shape!=(1,32) or self.std.shape!=(1,32) or not (self.std>0).all(): raise ValueError('Invalid normalization')
        self.image_size=image_size;self.value_range=(0.,1.)
        self.source_ratio=tuple(source_ratio);self.mesh_drop_probability=float(mesh_drop_probability)
        self.mixture_seed=int(mixture_seed)
        if self.source_ratio!=(9,3,4) or not 0<=self.mesh_drop_probability<=1: raise ValueError('Invalid depth mixture')
        for part in self.composition['parts']:
            path=Path(part['manifest']);stat=path.stat();fp=part['fingerprint']
            if (stat.st_size,stat.st_mtime_ns)!=(fp['size'],fp['mtime_ns']): raise ValueError('Manifest changed: '+str(path))
            rows=[];seen=set()
            with path.open() as f:
                for line in f:
                    if not line.strip(): continue
                    row=json.loads(line)
                    if (row['schema']!='sage_shape_shared64_v1' or row['pool']!='trainval' or
                        row['split'] not in ('train','val') or row['kind']!=part['kind'] or
                        row['geometry_resolution']!=512 or row['shape_latent_resolution']!=32 or
                        row['condition_resolution']!=64 or set(row['sources'])!=set(SOURCE_NAMES)):
                        raise ValueError('Invalid shape training row: '+str(row.get('sample_id')))
                    if row['sample_id'] in seen: raise ValueError('Duplicate sample within pool')
                    seen.add(row['sample_id'])
                    for key in ('image','shape','shared'):
                        row[key]=str(path.parent/row[key]) if not Path(row[key]).is_absolute() else row[key]
                    row['sources']={k:str(path.parent/v) if not Path(v).is_absolute() else v for k,v in row['sources'].items()}
                    rows.append(row)
            if len(rows)!=part['rows'] or not rows: raise ValueError('Pool count mismatch')
            self.parts.append(rows)
        self.labels=[p['label'] for p in self.composition['parts']]
        print('[shape manifests]',dict(zip(self.labels,map(len,self.parts))),'train+val only; no tensor scan',flush=True)

    def __len__(self): return max(32,sum(map(len,self.parts)))
    def __str__(self): return 'ShapeShared64Composition '+str(dict(zip(self.labels,map(len,self.parts))))
    def make_training_sampler(self,batch_size_per_gpu): return ShapeMixtureSampler(self,batch_size_per_gpu,self.mixture_seed)

    def __getitem__(self,index):
        if not isinstance(index,tuple):
            index%=sum(map(len,self.parts));pool=0
            while index>=len(self.parts[pool]):index-=len(self.parts[pool]);pool+=1
            index=(pool,index,2,False)
        pool,index,source,dropped=index; row=self.parts[pool][index]
        def load(path): return torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        shape=load(row['shape']);shared=load(row['shared']);field=load(row['sources'][SOURCE_NAMES[source]])
        if (shape['schema']!='sage_shape_shared64_v1' or shape['resolution']!=32 or
            shape['geometry_resolution']!=512 or shape['condition_resolution']!=64 or
            shape['contract_hash']!=self.composition['parts'][pool]['shape_contract_hash']):
            raise ValueError('Wrong shape target format/contract')
        for payload in (shape,shared,field):
            if payload['sample_id']!=row['sample_id']:raise ValueError('Mixed sample identity')
        for payload in (shape,shared):
            if payload['scene_id']!=row['scene_id']:raise ValueError('Mixed scene identity')
        for payload in (shared,field):
            if payload['schema']!='sage_centered_shared64_v1' or payload['resolution']!=64 or abs(payload['truncation_m']-.025)>1e-8:
                raise ValueError('Wrong64 condition contract')
            if payload['contract_hash']!=shape['source_condition_contract']:raise ValueError('Target/condition provenance mismatch')
        if field['source']!=SOURCE_NAMES[source]:raise ValueError('Wrong depth source')
        if not torch.equal(shape['bbox_to_world'],shared['bbox_to_world']):raise ValueError('Target/condition crop differs')
        if shape['retained_object_ids']!=shared['retained_object_ids']:raise ValueError('Retained objects differ')
        coords=shape['coords'].int().contiguous();feats=shape['feats'].float();glob=shape['global_features'].float()
        n=len(coords)
        if n!=row['shape_tokens'] or coords.shape!=(n,3) or not n or coords.min()<0 or coords.max()>=32:
            raise ValueError('Invalid shape support')
        bbox=shared['bbox7'];tsdf=field['tsdf'];obs=field['observation']
        for v,s in ((feats,(n,32)),(glob,(n,1024)),(bbox,(7,64,64,64)),(tsdf,(64,64,64))):
            if tuple(v.shape)!=s or not torch.isfinite(v).all():raise ValueError('Invalid target/condition tensor')
        if obs.shape!=tsdf.shape or obs.dtype!=torch.uint8 or (obs>1).any() or (tsdf.abs()>1.00001).any():raise ValueError('Invalid TSDF/observation')
        field=torch.cat((bbox.float(),tsdf[None].float(),obs[None].float()))
        if dropped:field[7:9].fill_(1.)
        with Image.open(row['image']) as im:
            if im.size!=(self.image_size,self.image_size):raise ValueError('Expected512 image crop')
            image=torch.from_numpy(np.array(im.convert('RGB'),copy=True)).permute(2,0,1).float()/255
        return dict(coords=coords,feats=(feats-self.mean)/self.std,global_features=glob,bbox_tsdf=field,cond=image,
                    _depth_source=torch.tensor(source),_mesh_dropped=torch.tensor(dropped),_pool_source=torch.tensor(pool))

    @staticmethod
    def collate_fn(batch,split_size=None):
        # Use equal sample counts per microbatch, balancing token load within that
        # constraint. This keeps all sparse microbatches nonempty and sample quotas
        # intact. Native GenRecon token-mean flow loss is retained.
        from ..utils.data_utils import load_balanced_group_indices
        groups=[list(range(len(batch)))] if split_size is None else load_balanced_group_indices([len(x['coords']) for x in batch],split_size,equal_size=True)
        output=[]
        for group in groups:
            items=[batch[i] for i in group]
            packed=ShapeTSDFObservedDataset.collate_fn(items)
            for key in ('_depth_source','_mesh_dropped','_pool_source'):packed[key]=torch.stack([x[key] for x in items])
            output.append(packed)
        return output[0] if split_size is None else output
