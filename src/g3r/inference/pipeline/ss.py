"""Configurable SS integration; both object and joint scene results are saved."""
import gc,math,shutil
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from .common import *
from .features import load,save
from .models import build
from . import ss_helpers as run

def keep_ss_input(src,dst):
 """Keep an exact immutable reference across AOSS clients without empty links."""
 src,dst=Path(src),Path(dst)
 if dst.exists() or dst.is_symlink():
  if dst.resolve()==src.resolve():return
  if not dst.is_file() or dst.is_symlink():raise ValueError('Different immutable SS input reference: '+str(dst))
  # The copy helper accepts only identical nonempty files or an empty mount
  # placeholder; it never replaces a conflicting nonempty payload.
  from g3r.storage.immutable import copy_global_field
  return copy_global_field(src,dst)
 if str(dst).startswith('/mnt/aoss/'):
  from g3r.storage.immutable import copy_global_field
  return copy_global_field(src,dst)
 dst.symlink_to(src.resolve())

def blend_fraction(spatial):
 s=spatial.float();res=s.shape[-1]
 if s.shape!=(9,res,res,res) or res not in (32,64):raise ValueError('Expected native nine-channel spatial condition')
 near=F.max_pool3d((s[8]*torch.exp(-s[7].abs()/.25))[None,None],res//16);u=(1-near).clamp(0,1)
 return .1+.8*(-torch.expm1(-3*u))/(-math.expm1(-3))

@torch.inference_mode()
def encode(case, rows_override=None):
 from g3r import models
 from g3r.utils.encoder_refs import DEFAULT_SS_ENCODER
 from g3r.preparation.observed import helper
 from .models import decoder as load_encoder
 dest=case_dir(case);p=read(dest/'plan.json');encoder=load_encoder(str(DEFAULT_SS_ENCODER))
 mod,source=helper(WORK);jobs=[];empty_jobs=[]
 rows=p['rows'] if rows_override is None else rows_override
 if rows_override is not None:
  original={row['sample_id']:row for row in p['rows']}
  assert len({row['sample_id'] for row in rows})==len(rows)
  assert all(row==original.get(row['sample_id']) for row in rows), 'Encoding subset must match the prepared plan'
 for row in rows:
  path=dest/'cache/observed_latents'/f"{row['sample_id']}.pt"
  if path.exists():assert load(path)['binding']['mesh_sha256']==row['input_mesh_sha256']
  elif row.get('input_faces')==0:empty_jobs.append(row)
  else:jobs.append(dict(row,target_mesh=str(Path(row['preparation'])/'input_mesh_normalized.ply')))
 # An observed crop with no triangles has exactly zero occupied voxels. Encode
 # that empty observation normally; the latent is not assumed to be zero.
 for row in empty_jobs:
  with timed('observed_ss_encode',sample=row['sample_id'],empty_observed_mesh=True):
   occ=torch.zeros((64,64,64),dtype=torch.bool)
   z=encoder(occ[None,None].float().cuda(),sample_posterior=False).float().cpu()
   assert z.shape==(1,8,16,16,16) and torch.isfinite(z).all()
   save(dest/'cache/observed_latents'/f"{row['sample_id']}.pt",dict(latent=z,occupancy=occ,binding=dict(mesh_sha256=row['input_mesh_sha256'],bbox_to_world=row['bbox_to_world']),native_ovoxel_resolution=1024,occupancy_resolution=64,empty_observed_mesh=True))
 if os.environ.get('GENRECON_STREAM_OBSERVED','0')=='1':jobs.sort(key=lambda row:row['kind']!='object')
 voxel_workers=int(os.environ.get('GENRECON_VOXEL_WORKERS','4'))
 if not 1<=voxel_workers<=16:raise ValueError('Use 1–16 observed voxelization workers')
 pool=mod.VoxelizationPool(voxel_workers)
 try:
  for row,result in pool.map(jobs,completion_order=True):
   with timed('observed_ss_encode',sample=row['sample_id']):
    occ=result['occupancy'];z=encoder(occ[None,None].float().cuda(),sample_posterior=False).float().cpu()
    assert z.shape==(1,8,16,16,16) and torch.isfinite(z).all()
    save(dest/'cache/observed_latents'/f"{row['sample_id']}.pt",dict(latent=z,occupancy=occ,binding=dict(mesh_sha256=row['input_mesh_sha256'],bbox_to_world=row['bbox_to_world']),native_ovoxel_resolution=1024,occupancy_resolution=64))
 finally:pool.close()

def integrate(velocities,states,orch,rel,reverse):
 steps=config()['ss_steps'];raw=np.linspace(0,1,steps+1);times=(5*raw/(1+4*raw)).tolist()
 if reverse:times.reverse()
 values=orch._aggregate_overlaps_dense([x.float() for x in states],rel,16) if orch else states
 for j,(a,b) in enumerate(zip(times[:-1],times[1:])):
  h=b-a;k1=[v(x,a).float() for v,x in zip(velocities,values)];mid=[x+.5*h*k for x,k in zip(values,k1)]
  if orch:mid=orch._aggregate_overlaps_dense(mid,rel,16)
  k2=[v(x,(a+b)/2).float() for v,x in zip(velocities,mid)];values=[x+h*k for x,k in zip(values,k2)]
  if orch:values=orch._aggregate_overlaps_dense(values,rel,16)
  print('[SS RK2]',j+1,'/',steps,flush=True)
 assert all(torch.isfinite(x).all() for x in values)
 return values

@torch.inference_mode()
def publish_ss_row(dest,out,row,methods,payload):
 from g3r.storage.resources import timed as cpu_timed
 with cpu_timed('ss_output_publication'):
  out.mkdir(exist_ok=True)
  for source,target in [('input_mesh_world.ply','input_mesh.ply'),('bbox.ply','bbox.ply'),('condition_rgb.png','image.png')]:
   src,dst=Path(row['preparation'])/source,out/target
   if os.environ.get('GENRECON_LINK_SS_INPUTS','0')=='1':keep_ss_input(src,dst)
   else:shutil.copyfile(src,dst)
  for method in methods:
   occ=payload['occupancy'][method]
   if occ.any():run.surface(occ,row,out/f'ss_{method}.ply')
   else:
    import trimesh
    trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),np.int64),process=False).export(out/f'ss_{method}.ply')
  save(dest/'cache/ss_predictions'/f"{row['sample_id']}.pt",payload)
  write(out/'ss_summary.json',payload['record'])

def main(case,rows_override=None,finalize=True,baseline_spatial_by_sample=None):
 from .mesh_publish import Publisher
 publisher=Publisher(workers=2,byte_limit=512*1024**2) if os.environ.get('REVIEW54_ASYNC_SS_OUTPUTS')=='1' else None
 try:return _main(case,rows_override,finalize,baseline_spatial_by_sample,publisher)
 finally:
  if publisher is not None:publisher.finish(close=True)

def _main(case,rows_override=None,finalize=True,baseline_spatial_by_sample=None,publisher=None):
 from g3r import models
 from .stages import cache
 from .ss_helpers import surface,merged_surface,overlaps_equal
 cfg=config();dest=case_dir(case);plan=read(dest/'plan.json');methods=selected_methods();entry=manifest()['models']['ss']
 from .models import decoder as load_decoder
 from .performance import cleanup
 model=build('ss');decoder=load_decoder(manifest()['pipeline']['models']['sparse_structure_decoder']);dtype=next(decoder.parameters()).dtype
 selected=plan['rows'] if rows_override is None else rows_override
 objects=[r for r in selected if r['kind']=='object'];chunks=[r for r in selected if r['kind']=='structure_chunk']
 groups=[([r],False) for r in objects]+([(chunks,True)] if chunks else [])
 for group_index,(rows,joint) in enumerate(groups):
  previous=[]
  for row in rows:
   path=dest/'cache/ss_predictions'/f"{row['sample_id']}.pt"
   old=load(path) if path.exists() else {}
   if old:assert old['record']['checkpoint_sha256']==entry['sha256']
   previous.append(old)
  group_methods=[m for m in methods if any(m not in old.get('predictions',{}) for old in previous)]
  if not group_methods:continue
  name='joint_chunks' if joint else rows[0]['sample_id'];rel=run.relative(rows) if joint else None
  orch=run.MultiDiffusionOrchestrator(run.FlowEulerGuidanceIntervalSampler(1e-5)) if joint else None
  conditions=[run.positive(r) for r in rows]
  if os.environ.get('REVIEW54_THROUGHPUT')=='1' and group_index+1<len(groups):
   from .throughput_cache import PREPARED_READS
   PREPARED_READS.prefetch(groups[group_index+1][0][0]['preparation'])
  torch.manual_seed(seed(cfg['seed'],case['scene'],'ss_joint' if joint else name))
  fresh=orch._initialize_noise_dense([torch.empty((1,8,16,16,16),device='cuda') for r in rows],rel,16) if joint else [torch.randn((1,8,16,16,16),device='cuda')]
  clean=None
  # Controlled condition-feedback experiments freeze the exponential blend at
  # the baseline field while still inverting/returning under active conditions.
  # Default inference retains its original active-condition blend behavior.
  blend_sources=[]
  if cfg.get('ss_condition_schema') in ('bbox12_signed64_v1','tsdfobs2_native64_v1'):
   if baseline_spatial_by_sample is not None:raise ValueError('Do not combine bbox12 ablation with condition-feedback experiment')
   # Ablation spatial inputs differ; observation-based exponential
   # blending and inversion initialization stay identical to the full model.
   fractions=[blend_fraction(load(Path(r['preparation'])/'spatial_condition_64.pt')['bbox_tsdf'].cuda()) for r in rows]
  elif baseline_spatial_by_sample is None:
   fractions=[blend_fraction(c['bbox_tsdf'][0]).cuda() for c in conditions]
  else:
   from g3r.conditions.identity import tensor_sha
   fractions=[]
   for row,c in zip(rows,conditions):
    source=Path(baseline_spatial_by_sample[row['sample_id']]);baseline=load(source)['bbox_tsdf']
    assert tuple(baseline.shape)==tuple(c['bbox_tsdf'][0].shape)
    fraction=blend_fraction(baseline.to(c['bbox_tsdf'].device));fractions.append(fraction)
    blend_sources.append(dict(path=str(source),file_sha256=sha(source),baseline_spatial_sha256=tensor_sha(baseline),
     active_spatial_sha256=tensor_sha(c['bbox_tsdf'][0]),fraction_sha256=tensor_sha(fraction)))
  negatives=[{k:torch.zeros_like(v) for k,v in p.items()} for p in conditions]
  branches=conditions+negatives if cfg['ss_cfg']!=1 else conditions
  # Large rooms otherwise retain every chunk's invariant attention tensors on
  # CUDA simultaneously. Host copies preserve their values/dtype and replay
  # them on their original device without changing joint integration.
  host_cache=joint and len(rows)>=32
  if host_cache:print('[SS CONDITION CACHE] exact CPU storage for',len(rows),'joint chunks',flush=True)
  if host_cache:
   from .condition_cache_storage import cache as host_condition_cache
   restore=host_condition_cache(model,branches,fresh*(2 if cfg['ss_cfg']!=1 else 1),[{} for _ in branches],cpu_offload=True)
   print('[SS CONDITION CACHE] host bytes',restore.storage_cpu_bytes,'uncached branches',restore.uncached_branches,flush=True)
  else:restore=cache(model,branches,fresh*(2 if cfg['ss_cfg']!=1 else 1),[{} for _ in branches])
  velocities=[]
  for pos,neg in zip(conditions,negatives):
   def velocity(x,t,pos=pos,neg=neg):
    with torch.autocast('cuda',dtype=torch.bfloat16):
     ts=torch.full((len(x),),t*1000,device='cuda');v=model(x,ts,pos).float()
     if cfg['ss_cfg']!=1:
      u=model(x,ts,neg).float();v=u+cfg['ss_cfg']*(v-u)
     return v
   velocities.append(velocity)
  if os.environ.get('GENRECON_SS_CUDA_GRAPH','0')=='1':
   from .ss_graph import GraphVelocity
   with timed('ss_graph_setup',sample=name):
    velocities=[GraphVelocity(model,p,n,cfg['ss_cfg'],x) for p,n,x in zip(conditions,negatives,fresh)]
  pred={};inverse=None
  try:
   if 'direct' in group_methods:
    with timed('ss_direct',sample=name):pred['direct']=integrate(velocities,fresh,orch,rel,True)
   if 'inverse_exponential' in group_methods:
    from .shared_inputs import input_path
    observed_paths=[input_path(dest,f"cache/observed_latents/{r['sample_id']}.pt") for r in rows]
    if os.environ.get('GENRECON_STREAM_OBSERVED','0')=='1':
     from .observed_stream import wait_for_observation
     for path in observed_paths:wait_for_observation(path,OUT)
    clean=[load(path)['latent'].cuda() for path in observed_paths]
    with timed('ss_inversion',sample=name):inverse=integrate(velocities,clean,orch,rel,False)
    mixed=[(1-f)*x+f*n for f,x,n in zip(fractions,inverse,fresh)]
    with timed('ss_inverse_regeneration',sample=name):pred['inverse_exponential']=integrate(velocities,mixed,orch,rel,True)
  finally:restore()
  outputs={}
  for method,values in pred.items():
   with timed('ss_decode',sample=name,method=method,joint=joint):
    if joint:
     holder=SimpleNamespace(models={'sparse_structure_decoder':decoder},device=torch.device('cuda'),low_vram=False)
     logits=run.FullSceneImagesTo3DPipeline.joint_decode_sparse_structure(holder,values,rel,64);occ=[(v[0,0]>0).cpu() for v in logits];assert overlaps_equal(occ,rel)
     if any(x.any() for x in occ):merged_surface(rows,occ,rel,dest/f'room_ss_{method}.ply')
     else:
      import trimesh
      trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),np.int64),process=False).export(dest/f'room_ss_{method}.ply')
    else:occ=[(decoder(v.to(dtype))[0,0]>0).cpu() for v in values]
    outputs[method]=occ
  for i,row in enumerate(rows):
   out=dest/(('chunk_' if joint else 'object_')+row['component_id'])
   record=dict(complete=True,sample_id=row['sample_id'],checkpoint=entry['checkpoint'],checkpoint_sha256=entry['sha256'],condition_resolution=cfg['resolution'],occupancy_resolution=64,CFG=cfg['ss_cfg'],steps=cfg['ss_steps'],solver='midpoint RK2',warp=5,blend=dict(BLEND,pool_kernel=cfg['resolution']//16),joint_decode=joint,occupied={k:int(v[i].sum()) for k,v in outputs.items()})
   experiment_extra={}
   if cfg.get('ss_condition_schema') in ('bbox12_signed64_v1','tsdfobs2_native64_v1'):
    record.update(spatial_condition_schema=cfg['ss_condition_schema'],spatial_channels=2 if cfg['ss_condition_schema']=='tsdfobs2_native64_v1' else 12,
                  tsdf_and_observation_supplied_to_denoiser=cfg['ss_condition_schema']=='tsdfobs2_native64_v1',blend_source='unchanged original spatial_condition_64.pt')
   if baseline_spatial_by_sample is not None:
    record['baseline_blend_control']=blend_sources[i]
    record['baseline_blend_control']['matched_active_conditions_for_inversion_and_return']=True
    experiment_extra['baseline_blend_fraction']=fractions[i].cpu()
   old=previous[i]
   record['occupied']=dict(old.get('record',{}).get('occupied',{}),**record['occupied'])
   payload=dict(occupancy=dict(old.get('occupancy',{}),**{k:v[i] for k,v in outputs.items()}),predictions=dict(old.get('predictions',{}),**{k:v[i].cpu() for k,v in pred.items()}),inverse_noise=inverse[i].cpu() if inverse else old.get('inverse_noise'),fresh=fresh[i].cpu(),record=record,**experiment_extra)
   if publisher is None:publish_ss_row(dest,out,row,group_methods,payload)
   else:publisher.submit(128*1024**2,lambda out=out,row=row,methods=tuple(group_methods),payload=payload:publish_ss_row(dest,out,row,methods,payload))
  del conditions,fresh,clean,pred,outputs,velocities;cleanup()
 if publisher is not None:publisher.finish()
 if finalize:write(dest/'ss_completion.json',dict(complete=True,methods=methods,rows=len(plan['rows']),condition_resolution=cfg['resolution']))
