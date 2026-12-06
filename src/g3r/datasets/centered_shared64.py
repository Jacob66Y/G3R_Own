"""Read the completed centered64 cache; no tensor recomputation or source fallback."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .object_bbox_tsdf_mixed_depth_v6 import MixedDepthResumableSampler, SOURCE_NAMES

SCHEMA = 'sage_centered_shared64_v1'

class CenteredShared64(Dataset):
    def __init__(self, roots, image_size=512, source_ratio=(9,3,4),
                 mesh_drop_probability=.05, mixture_seed=20261016):
        self.manifest = Path(roots)
        self.rows = []
        seen = set()
        with self.manifest.open() as f:
            for line in f:
                if not line.strip(): continue
                row = json.loads(line)
                if row['schema'] != SCHEMA or row['pool'] != 'trainval' or row['split'] not in ('train','val'):
                    raise ValueError('Expected centered64 train+val only; test data must not enter training')
                if row['kind'] not in ('object','chunk') or row['sample_id'] in seen:
                    raise ValueError('Invalid kind or duplicate sample: '+row['sample_id'])
                if set(row['sources']) != set(SOURCE_NAMES): raise ValueError('Missing depth source')
                seen.add(row['sample_id']); self.rows.append(row)
        if not self.rows: raise ValueError('Empty training manifest')
        self.image_size=image_size; self.value_range=(0.,1.)
        self.source_ratio=tuple(source_ratio)
        if self.source_ratio != (9,3,4): raise ValueError('Expected VGGT:ARKit:GT=9:3:4')
        self.mesh_drop_probability=float(mesh_drop_probability)
        if not 0 <= self.mesh_drop_probability <= 1: raise ValueError('Invalid dropout probability')
        self.mixture_seed=int(mixture_seed)

    def __len__(self): return len(self.rows)
    def __str__(self): return f'CenteredShared64: {len(self)} train+val objects/chunks; sources 9:3:4; mesh dropout {self.mesh_drop_probability}'
    def make_training_sampler(self,batch_size_per_gpu):
        return MixedDepthResumableSampler(self,batch_size_per_gpu,self.mixture_seed)
    def path(self,p):
        p=Path(p); return p if p.is_absolute() else self.manifest.parent/p
    def load(self,p): return torch.load(self.path(p),map_location='cpu',weights_only=False,mmap=True)
    @staticmethod
    def check_tensor(value,shape,name):
        if tuple(value.shape)!=shape or not torch.isfinite(value).all():
            raise ValueError(f'Invalid {name}: {value.shape}; expected {shape}')
    def __getitem__(self,index):
        training=isinstance(index,tuple)
        idx,source,dropped=index if training else (index,2,False)
        if source not in (0,1,2): raise ValueError('Invalid depth source')
        row=self.rows[idx]; shared=self.load(row['shared']); field=self.load(row['sources'][SOURCE_NAMES[source]])
        for item in (shared,field):
            if item['schema']!=SCHEMA or item['sample_id']!=row['sample_id'] or item['resolution']!=64:
                raise ValueError('Wrong spatial cache identity or resolution')
            if abs(float(item['truncation_m'])-.025)>1e-8: raise ValueError('Wrong TSDF truncation')
        if shared['scene_id']!=row['scene_id'] or field['source']!=SOURCE_NAMES[source] or field['contract_hash']!=shared['contract_hash']:
            raise ValueError('Mismatched scene, depth source, or cache contract')
        bbox=shared['bbox7']; tsdf=field['tsdf']; obs=field['observation']
        self.check_tensor(bbox,(7,64,64,64),'bbox7')
        self.check_tensor(tsdf,(64,64,64),'TSDF')
        if tuple(obs.shape)!=(64,64,64) or obs.dtype!=torch.uint8 or (obs>1).any() or (tsdf.abs()>1.00001).any():
            raise ValueError('Invalid binary observation or TSDF range')
        spatial=torch.cat((bbox.float(),tsdf[None].float(),obs[None].float()),dim=0)
        if dropped: spatial[7:9].fill_(1.)
        if row['kind']=='chunk':
            target=self.load(row['target'])
            if target['schema']!=SCHEMA or target['sample_id']!=row['sample_id'] or target['contract_hash']!=shared['contract_hash']:
                raise ValueError('Mismatched chunk target')
            latent=target['ss_latent']; global_features=target['global_features']
        else:
            reference=row['reused_base']; path=self.path(reference['path']); stat=path.stat()
            if stat.st_size!=reference['size'] or stat.st_mtime_ns!=reference['mtime_ns']:
                raise ValueError('Reused object base changed: '+str(path))
            base=self.load(path)
            if base['version']!=6 or not base['summary']['accepted'] or base['identity']['sample_id']!=row['sample_id'] or base['identity']['scene_id']!=row['scene_id']:
                raise ValueError('Wrong accepted object base')
            latent=base['targets']['ss_latent_unmasked']
            global_features=base['conditioning']['global_ss_condition_16_flat']
        self.check_tensor(latent,(8,16,16,16),'SS latent')
        self.check_tensor(global_features,(4096,1024),'global features')
        with Image.open(self.path(row['image'])) as im:
            im=im.convert('RGB')
            if im.size!=(self.image_size,self.image_size): im=im.resize((self.image_size,self.image_size),Image.Resampling.LANCZOS)
            image=np.array(im,copy=True)
        result=dict(x_0=latent.float().contiguous(),cond=torch.from_numpy(image).permute(2,0,1).float()/255,
                    cond_3D=global_features.float().contiguous(),bbox_tsdf=spatial)
        if training:
            result['_depth_source']=torch.tensor(source,dtype=torch.int64)
            result['_mesh_dropped']=torch.tensor(dropped,dtype=torch.bool)
        return result
