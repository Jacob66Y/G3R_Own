"""Read shared native32 tensors; global features stay raw and unblended.

The historical cache schema name is preserved for reuse by the observed model.
"""
from pathlib import Path
import torch
import numpy as np
from PIL import Image
SCHEMA='sage_global_token_shared32_v1'

def load_sample(row,source='gt',allow_test=False):
    if row['schema']!=SCHEMA or source not in ('gt','arkit','vggt'):raise ValueError('Wrong schema/source')
    if not allow_test and (row['pool']!='trainval' or row['split'] not in ('train','val')):raise ValueError('Test rows cannot enter training')
    def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    shared=load(row['shared']);field=load(row['sources'][source])
    for x in (shared,field):
        if x['schema']!=SCHEMA or x['sample_id']!=row['sample_id'] or x['resolution']!=32 or x['truncation_m']!=.025:raise ValueError('Invalid spatial payload')
    if shared['scene_id']!=row['scene_id'] or field['contract_hash']!=shared['contract_hash'] or field['source']!=source:raise ValueError('Source/contract mismatch')
    if row['kind']=='chunk':
        target=load(row['target'])
        if target['sample_id']!=row['sample_id'] or target['contract_hash']!=shared['contract_hash'] or target['retained_object_ids'] or target['target_policy']!='structure_only':raise ValueError('Wrong chunk target')
        z=target['ss_latent'];g=target['global_features']
    elif row['kind']=='object':
        ref=row['reused_base'];stat=Path(ref['path']).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(ref['size'],ref['mtime_ns']):raise ValueError('Changed object base')
        target=load(ref['path'])
        if target['version']!=6 or not target['summary']['accepted'] or target['identity']['sample_id']!=row['sample_id'] or target['identity']['scene_id']!=row['scene_id']:raise ValueError('Wrong object target')
        z=target['targets']['ss_latent_unmasked'];g=target['conditioning']['global_ss_condition_16_flat']
    else:raise ValueError('Unknown sample kind')
    b=shared['bbox7'];d=field['tsdf'];m=field['observation']
    for tensor,shape in ((b,(7,32,32,32)),(d,(32,32,32)),(m,(32,32,32)),(z,(8,16,16,16)),(g,(4096,1024))):
        if tuple(tensor.shape)!=shape or not torch.isfinite(tensor).all():raise ValueError('Invalid tensor')
    if m.dtype!=torch.uint8 or (m>1).any() or (d.abs()>1.00001).any() or (d[m==0]!=0).any():raise ValueError('Wrong distance/observation semantics')
    with Image.open(row['image']) as image:
        image=np.array(image.convert('RGB').resize((512,512),Image.Resampling.LANCZOS),copy=True)
    return dict(x_0=z.float().contiguous(),cond=torch.from_numpy(image).permute(2,0,1).float()/255,cond_3D=g.float().contiguous(),bbox_tsdf=torch.cat([b.float(),d[None].float(),m[None].float()]))
