"""Paired released/trained shape and texture, joint room diffusion and decoding."""
import argparse,copy,gc,importlib,math
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from easydict import EasyDict
from .common import *
from .features import load,save,grid,interpolate
from .shared_inputs import input_path
from g3r.modules.sparse import SparseTensor
from g3r.pipelines.samplers import FlowEulerGuidanceIntervalSampler
from g3r.pipelines.samplers.multi_diff_orchestrator import MultiDiffusionOrchestrator
from .exports import bake,bounded_plain,LIMIT
from g3r.geometry.crops import clip_mesh
from .performance import enabled as fast_enabled, cleanup, OwnedRoomCache

def flow(family,stage):
 from .models import build
 return build(stage)

def cache(model,conditions,noises,extras,cpu_offload=False):
 from .condition_cache_storage import cache as invariant_cache
 return invariant_cache(model,conditions,noises,extras,cpu_offload=cpu_offload)

def sample_joint(orch,model,noises,pos,neg,rel,extra,params):
 """Cache only invariant condition modules, retaining all joint updates."""
 if int(os.environ.get('GENRECON_SPARSE_BATCH_SIZE','1'))>1:
  from .batched_joint import sample
  return sample(orch,model,noises,pos,neg,rel,chunk_kwargs=extra,**params,verbose=True)
 restore=None
 if os.environ.get('GENRECON_CACHE_JOINT_CONDITIONS','0')=='1':
  copies=2 if params.get('guidance_strength',1)!=1 else 1
  branches=pos+neg if copies==2 else pos
  extras=extra if extra is not None else [{} for _ in noises]
  host_cache=os.environ.get('REVIEW54_THROUGHPUT')=='1' and len(noises)>=32
  restore=cache(model,branches,noises*copies,extras*copies,cpu_offload=host_cache)
  if host_cache:print('[SHAPE CONDITION CACHE] exact CPU storage; chunks',len(noises),'host bytes',restore.storage_cpu_bytes,'uncached branches',restore.uncached_branches,flush=True)
 try:return orch.sample(model,noises,pos,neg,rel,chunk_kwargs=extra,**params,verbose=True)
 finally:
  if restore:restore()

class Worker:
 def __init__(self,case,family,smoke=False):
  from g3r import models
  self.case=case;self.family=family;self.dest=case_dir(case);self.out=self.dest/'stages'/family;self.out.mkdir(parents=True,exist_ok=True);self.plan=read(self.dest/'plan.json');self.pipe=manifest()['pipeline'];self.models={};self.samplers={};self.norm={};self.smoke=smoke;self.enabled=['shape','texture'] if config()['stages']=='ss_shape_texture' else ['shape'];self.methods=selected_methods()
  self.fields={s:load(input_path(self.dest,f'cache/global_{s}.pt')) for s in self.enabled}
  self.dense_condition_cache={}
  self.cpu_exports=None;self.pending_exports=[]
  if os.environ.get('GENRECON_ASYNC_ATLAS','0')=='1':
   from concurrent.futures import ThreadPoolExecutor
   self.cpu_exports=ThreadPoolExecutor(max_workers=2,thread_name_prefix='atlas')
  for stage,key in [('shape','shape_slat'),('texture','tex_slat')]:
   if stage not in self.enabled:continue
   if stage!='shape' or not config().get('shape_reference'):self.models[stage]=flow(family,stage)
   self.samplers[stage]=FlowEulerGuidanceIntervalSampler(self.pipe[key+'_sampler']['args']['sigma_min']);n=self.pipe[key+'_normalization']
   self.norm[stage]=[torch.tensor(n[k],device='cuda')[None] for k in ['std','mean']]
  from .models import decoder as load_decoder
  self.shape_decoder=load_decoder(self.pipe['models']['shape_slat_decoder'],512)
  self.tex_decoder=load_decoder(self.pipe['models']['tex_slat_decoder']) if 'texture' in self.enabled else None
 def support(self,row,method):
  root=getattr(self,'ss_predictions_root',self.dest/'cache/ss_predictions')
  occ=load(root/(row['sample_id']+'.pt'))['occupancy'][method]
  active=F.max_pool3d(occ.float()[None,None],2)[0,0].nonzero().int()
  if self.smoke and len(active)>128:
   order=((active.float()-15.5)**2).sum(1).argsort();active=active[order[:128]]
  return active
 def condition(self,row,active,stage):
  family=manifest()['models'][stage]['family']
  field_name='texture' if family=='released' and stage=='texture' else 'shape'
  cache_key=(row['sample_id'],field_name)
  if fast_enabled() and cache_key in self.dense_condition_cache:dense=self.dense_condition_cache[cache_key]
  else:
   _,world=grid(row,32)
   if os.environ.get('REVIEW54_THROUGHPUT')=='1':
    from .throughput_cache import SHAPE_CONDITIONS, condition_key
    key=condition_key(input_path(self.dest,f'cache/global_{field_name}.pt'),row,32)
    dense=SHAPE_CONDITIONS.get(key,lambda:interpolate(self.fields[field_name],world)[0])
   else:dense,_,_=interpolate(self.fields[field_name],world)
   if fast_enabled():self.dense_condition_cache[cache_key]=dense
  key=active[:,0].long()*1024+active[:,1]*32+active[:,2];coords=torch.cat([torch.zeros(len(active),1,dtype=torch.int32),active],1).cuda();image=load(Path(row['preparation'])/'local_image_features.pt')
  pos=dict(cond_2D=image['native' if family=='released' else 'amp'].cuda(),cond_3D=SparseTensor(dense[key].cuda(),coords))
  if family=='trained':
   spatial=Path(row['preparation'])/'spatial_condition_32.pt' if stage=='texture' else row['spatial_condition']
   pos['bbox_tsdf']=load(spatial)['bbox_tsdf'][None].cuda()
  neg={k:v.replace(torch.zeros_like(v.feats)) if hasattr(v,'feats') else torch.zeros_like(v) for k,v in pos.items()}
  return pos,neg
 def params(self,stage):
  p=dict(self.pipe[('shape_slat' if stage=='shape' else 'tex_slat')+'_sampler']['params'])
  p['steps']=config()[stage+'_steps'];p['guidance_strength']=config()[stage+'_cfg']
  return p
 def object_noise(self,row,stage,pos):
  canvas=torch.randn(32768,32,generator=torch.Generator().manual_seed(seed(config()['seed'],row['sample_id'],stage))).cuda();c=pos['cond_3D'].coords;k=c[:,1].long()*1024+c[:,2]*32+c[:,3];return SparseTensor(canvas[k],c)
 @torch.inference_mode()
 def objects(self):
  adaptive=None
  if os.environ.get('REVIEW54_ADAPTIVE_OBJECTS')=='1' and self.enabled==['shape']:
   from .adaptive_objects import Pending
   adaptive=Pending(self)
  if int(os.environ.get('GENRECON_SPARSE_BATCH_SIZE','1'))>1:
   from .batched_objects import prepare
   prepare(self)
  object_rows=[r for r in self.plan['rows'] if r['kind']=='object']
  for object_index,row in enumerate(object_rows):
   for method in self.methods:
    out=self.out/('object_'+row['component_id']);root=self.out/'cache'/row['sample_id']/method
    if (out/('summary_'+method+'.json')).exists():continue
    active=self.support(row,method)
    if not len(active):self.empty(row,method,'empty_SS');continue
    path=root/'endpoints.pt'
    if adaptive is not None:adaptive.prepare(path)
    if path.exists():
     v=load(path);result={s:SparseTensor(v[s].cuda(),v['coords'].cuda()) for s in self.enabled}
    else:
     result={}
     for stage in self.enabled:
      pos,neg=self.condition(row,active,stage)
      if os.environ.get('REVIEW54_THROUGHPUT')=='1' and object_index+1<len(object_rows):
       from .throughput_cache import PREPARED_READS
       PREPARED_READS.prefetch(object_rows[object_index+1]['preparation'])
      noise=self.object_noise(row,stage,pos);extra=dict(concat_cond=result['shape']) if stage=='texture' else {};params=self.params(stage)
      branches=[pos,neg] if params['guidance_strength']!=1 else [pos];restore=cache(self.models[stage],branches,[noise]*len(branches),[extra]*len(branches))
      try:
       with timed(stage+'_sample',sample=row['sample_id'],method=method),torch.autocast('cuda',dtype=torch.bfloat16):result[stage]=self.samplers[stage].sample(self.models[stage],noise,cond=pos,neg_cond=neg,**params,**extra,verbose=False).samples
      finally:restore()
      assert torch.isfinite(result[stage].feats).all()
     save(path,dict(coords=result['shape'].coords.cpu(),**{s:v.feats.float().cpu() for s,v in result.items()}))
    raw={s:v*self.norm[s][0]+self.norm[s][1] for s,v in result.items()}
    from .decoded_shape_reuse import decode as decode_shape_reuse
    from .empty_decode import EmptyDecodedSupport,guard_empty_subdivision
    try:
     with timed('shape_decode',sample=row['sample_id'],method=method),guard_empty_subdivision(self.shape_decoder):
      (meshes,subs),reuse=decode_shape_reuse(self.shape_decoder,raw['shape'],path,
          lambda:self.shape_decoder(raw['shape'],return_subs=True))
    except EmptyDecodedSupport:
     self.empty(row,method,'empty_decoded_subdivision')
     print('[EMPTY DECODED SUBDIVISION]',row['sample_id'],method,flush=True)
     del result,raw;cleanup();continue
    if reuse is not None:write(root/'decoded_shape_reuse.json',reuse)
    mesh=meshes[0]
    if not len(mesh.faces):self.empty(row,method,'empty_decoded_shape');continue
    if 'texture' not in self.enabled:
     self.export_shape(root,mesh,row['bbox_to_world']);self.deliver_shape(row,method,root,False)
     del result,raw,meshes,subs,mesh;cleanup();continue
    with timed('texture_decode',sample=row['sample_id'],method=method):vox=self.tex_decoder(raw['texture'],guide_subs=subs)*.5+.5
    with timed('texture_export',sample=row['sample_id'],method=method):
     self.export_volume(root,mesh,vox,[-.5]*3,row['bbox_to_world']);self.deliver(row,method,root,joint=False)
    del result,raw,meshes,subs,mesh,vox;cleanup()
 def export_shape(self,root,mesh,matrix):
  root.mkdir(parents=True,exist_ok=True)
  assert torch.isfinite(mesh.vertices).all(), 'Nonfinite decoded mesh'
  world=trimesh.Trimesh(mesh.vertices.float().cpu().numpy(),mesh.faces.int().cpu().numpy(),process=False);world.apply_transform(matrix);world.export(root/'mesh_world.ply');return world
 def deliver_shape(self,row,method,root,joint):
  out=self.out/(('chunk_' if row['kind']=='structure_chunk' else 'object_')+row['component_id']);out.mkdir(parents=True,exist_ok=True)
  self.plain_delivery(root/'mesh_world.ply',out/('shape_'+method+'.ply'))
  write(out/('summary_'+method+'.json'),dict(complete=True,stages=self.enabled,sample_id=row['sample_id'],joint_decode=joint,checkpoints=manifest()['models'],native_resolution=512))
 def empty(self,row,method,status):
  import struct
  out=self.out/(('chunk_' if row['kind']=='structure_chunk' else 'object_')+row['component_id']);out.mkdir(parents=True,exist_ok=True)
  trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),np.int64),process=False).export(out/('shape_'+method+'.ply'))
  payload=json.dumps(dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[])],nodes=[])).encode();payload+=b' '*(-len(payload)%4)
  if 'texture' in self.enabled:(out/('texture_'+method+'.glb')).write_bytes(struct.pack('<4sII',b'glTF',2,20+len(payload))+struct.pack('<II',len(payload),0x4e4f534a)+payload)
  write(out/('summary_'+method+'.json'),dict(complete=True,status=status,empty=True,sample_id=row['sample_id'],family=self.family))
 def export_volume(self,root,mesh,vox,origin,matrix,vertex_attrs=True):
  root.mkdir(parents=True,exist_ok=True)
  assert torch.isfinite(mesh.vertices).all() and torch.isfinite(vox.feats).all(), 'Nonfinite decoded geometry or texture'
  data=dict(vertices=mesh.vertices.float().cpu(),faces=mesh.faces.int().cpu(),coords=vox.coords[:,1:].int().cpu(),attrs=vox.feats.float().cpu(),origin=origin,aabb=[origin,(np.asarray(origin)+np.asarray(vox.spatial_shape)/512).tolist()],voxel_size=1/512,bbox_to_world=matrix,layout={'base_color':slice(0,3),'metallic':slice(3,4),'roughness':slice(4,5),'alpha':slice(5,6)})
  save(root/'texture_volume.pt',data)
  if vertex_attrs and (not fast_enabled() or len(mesh.faces)<=200000):self.vertex_attributes(root,mesh.vertices,mesh.faces,vox,data)
  m=trimesh.Trimesh(data['vertices'].numpy(),data['faces'].numpy(),process=False);m.apply_transform(matrix);m.export(root/'mesh_world.ply');return data,m
 def vertex_attributes(self,root,vertices,faces,vox,data):
  from g3r.representations.mesh import MeshWithVoxel
  volume=MeshWithVoxel(vertices,faces,origin=data['origin'],voxel_size=1/512,coords=vox.coords[:,1:],attrs=vox.feats,voxel_shape=torch.Size([*vox.shape,*vox.spatial_shape]),layout=data['layout'])
  if os.environ.get('GENRECON_DYNAMIC_PBR','0')=='1':
   from .dynamic_pbr import query_attrs
   query=lambda points:query_attrs(volume,points)
  else:query=volume.query_attrs
  attrs=torch.cat([query(vertices[i:i+100000]).float().cpu() for i in range(0,len(vertices),100000)]).numpy()
  assert np.isfinite(attrs).all();np.save(root/'vertex_pbr.npy',attrs)
 def finish_exports(self,close=False):
  for future in self.pending_exports:future.result()
  self.pending_exports=[]
  if close and self.cpu_exports is not None:self.cpu_exports.shutdown();self.cpu_exports=None
 def plain_delivery(self,source,target):
  if os.environ.get('GENRECON_STREAM_PLAIN','0')=='1':
   from .plain_copy import copy_plain
   if copy_plain(source,target,LIMIT):return
  bounded_plain(source,target)
 def deliver(self,row,method,root,joint):
  out=self.out/(('chunk_' if row['kind']=='structure_chunk' else 'object_')+row['component_id']);out.mkdir(parents=True,exist_ok=True)
  self.plain_delivery(root/'mesh_world.ply',out/('shape_'+method+'.ply'));target=out/('texture_'+method+'.glb')
  summary=dict(complete=True,empty=False,sample_id=row['sample_id'],family=self.family,checkpoints=manifest()['models'],joint_diffusion=joint,joint_shape_decode=joint,joint_texture_decode=joint,full_mesh=str(root/'mesh_world.ply'),texture_volume=str(root/'texture_volume.pt'),native_resolution=512)
  def complete(mesh):
   assert target.stat().st_size<LIMIT
   write(out/('summary_'+method+'.json'),summary)
   print('[DELIVERED]',self.case['id'],self.family,row['sample_id'],method,flush=True)
  if self.cpu_exports is not None:
   # A 200k-triangle atlas fits far below the existing 500 MB limit. This
   # branch never invokes GPU work inside the CPU serialization workers.
   while len(self.pending_exports)>=2:self.pending_exports.pop(0).result()
   self.pending_exports.append(bake(root/'texture_volume.pt',target,face_budget=200000,executor=self.cpu_exports,on_complete=complete))
  else:
   mesh=bake(root/'texture_volume.pt',target,face_budget=200000)
   if target.stat().st_size>=LIMIT:
    budget=max(100,int(len(mesh.faces)*450_000_000/target.stat().st_size*.9));del mesh;mesh=bake(root/'texture_volume.pt',target,budget)
   complete(mesh)
 @torch.inference_mode()
 def room_sample(self):
  from .ss_helpers import relative
  for method in self.methods:
   path=self.out/'room'/method/'endpoints.pt'
   if path.exists():continue
   allrows=[r for r in self.plan['rows'] if r['kind']=='structure_chunk'];rows=[r for r in allrows if len(self.support(r,method))]
   if not rows:save(path,dict(rows=[],empty=True));continue
   rel=relative(rows);offsets=torch.stack(rel).cpu().mul(32).round().long();low=offsets.min(0).values;dims=offsets.max(0).values-low+32;result={}
   for stage in self.enabled:
    conditions=[self.condition(r,self.support(r,method),stage) for r in rows];pos,neg=map(list,zip(*conditions))
    # Anchor noise to ALL scene chunks, so empty chunks do not shift noise.
    allrel=relative(allrows);alloff=torch.stack(allrel).cpu().mul(32).round().long();alllow=alloff.min(0).values;alldim=alloff.max(0).values-alllow+32
    canvas=torch.randn(int(alldim.prod()),32,generator=torch.Generator().manual_seed(seed(config()['seed'],self.case['scene'],'joint',stage))).cuda();noises=[];lookup={r['sample_id']:o for r,o in zip(allrows,alloff)}
    for r,p in zip(rows,pos):
     c=p['cond_3D'].coords;q=c[:,1:].long()+(lookup[r['sample_id']]-alllow).cuda();k=(q[:,0]*int(alldim[1])+q[:,1])*int(alldim[2])+q[:,2];noises.append(SparseTensor(canvas[k],c))
    orch=MultiDiffusionOrchestrator(self.samplers[stage]);orch._initialize_noise=lambda noise,relative,resolution:noise
    extra=[dict(concat_cond=s) for s in result['shape']] if stage=='texture' else None
    with timed(stage+'_joint_sample',method=method),torch.autocast('cuda',dtype=torch.bfloat16):result[stage]=sample_joint(orch,self.models[stage],noises,pos,neg,rel,extra,self.params(stage))
    assert all(torch.isfinite(x.feats).all() for x in result[stage])
    del conditions,pos,neg,canvas,noises;gc.collect();torch.cuda.empty_cache()
   save(path,dict(rows=[r['sample_id'] for r in rows],coords=[v.coords.cpu() for v in result['shape']],**{s:[v.feats.float().cpu() for v in a] for s,a in result.items()}))
 @torch.inference_mode()
 def room_decode(self):
  from g3r.pipelines.joint_decode import joint_decode_shape,joint_decode_tex
  from .ss_helpers import relative
  for m in self.models.values():m.cpu()
  gc.collect();torch.cuda.empty_cache();allrows=[r for r in self.plan['rows'] if r['kind']=='structure_chunk'];lookup={r['sample_id']:r for r in allrows}
  for method in self.methods:
   root=self.out/'room'/method
   if (root/'complete.json').exists():continue
   saved=load(root/'endpoints.pt');rows=[lookup[s] for s in saved['rows']]
   if not rows:
    for r in allrows:self.empty(r,method,'empty_joint_SS')
    write(root/'complete.json',dict(complete=True,empty=True));continue
   raw={s:[SparseTensor(v.cuda(),c.cuda())*self.norm[s][0]+self.norm[s][1] for v,c in zip(saved[s],saved['coords'])] for s in self.enabled}
   rel=relative(rows)
   from .decoded_shape_reuse import decode as decode_shape_reuse
   reference=getattr(self,'reference_case',None)
   source_endpoint=(reference/'stages/configured/room'/method/'endpoints.pt') if reference is not None else root/'endpoints.pt'
   with timed('shape_joint_decode',method=method):
    (mesh,aabb,grid_size,context,meta),reuse=decode_shape_reuse(self.shape_decoder,(raw['shape'],rel,4,50000),source_endpoint,
        lambda:joint_decode_shape(self.shape_decoder,raw['shape'],rel,max_chunks_per_group=4,max_inflated_voxels=50000),consume=reference is not None)
   if reuse is not None:write(root/'decoded_shape_reuse.json',reuse)
   if not len(mesh.faces):
    for r in allrows:self.empty(r,method,'empty_joint_decoded_shape')
    write(root/'complete.json',dict(complete=True,empty=True));continue
   if 'texture' not in self.enabled:
    world=self.export_shape(root,mesh,rows[0]['bbox_to_world'])
    crop_cache=OwnedRoomCache(world,os.environ.get('GENRECON_OWNED_CROP_CACHE',str(OUT.parent/'owned_room_crops'))) if fast_enabled() else None
    for row in allrows:
     d=self.out/'cache'/row['sample_id']/method;d.mkdir(parents=True,exist_ok=True);lo,hi=np.asarray(row['owned_bounds_world']);matrix=np.eye(4);matrix[:3,:3]=np.diag(hi-lo);matrix[:3,3]=(hi+lo)/2
     if crop_cache is None:owned,_=clip_mesh(world,matrix);owned.apply_transform(matrix)
     else:owned=crop_cache.crop(row)
     owned.export(d/'mesh_world.ply');self.deliver_shape(row,method,d,True)
    if crop_cache is not None:write(root/'crop_cache.json',crop_cache.report());del crop_cache
    write(root/'complete.json',dict(complete=True,joint_decode=True))
    del raw,mesh,world,context;gc.collect();torch.cuda.empty_cache();continue
   with timed('texture_joint_decode',method=method):vox=joint_decode_tex(self.tex_decoder,raw['texture'],context,rel)
   data,world=self.export_volume(root,mesh,vox,aabb[0].tolist(),rows[0]['bbox_to_world'],vertex_attrs=not fast_enabled());inv=np.linalg.inv(np.asarray(rows[0]['bbox_to_world']))
   crop_cache=None
   if fast_enabled():
    with timed('owned_room_cache_index',method=method):crop_cache=OwnedRoomCache(world,os.environ.get('GENRECON_OWNED_CROP_CACHE',str(OUT.parent/'owned_room_crops')))
   crop_workers=int(os.environ.get('GENRECON_ROOM_CROP_WORKERS','1'))
   if crop_cache is not None and crop_workers>1:
    from .parallel_crop import prefetch
    crops=prefetch(crop_cache,allrows,crop_workers)
   else:crops=((row,None) for row in allrows)
   for row,prefetched in crops:
    d=self.out/'cache'/row['sample_id']/method;d.mkdir(parents=True,exist_ok=True);lo,hi=np.asarray(row['owned_bounds_world']);m=np.eye(4);m[:3,:3]=np.diag(hi-lo);m[:3,3]=(hi+lo)/2
    with timed('owned_room_crop',sample=row['sample_id'],method=method):
     if prefetched is not None:owned=prefetched
     elif crop_cache is not None:owned=crop_cache.crop(row)
     else:owned,_=clip_mesh(world,m);owned.apply_transform(m)
     owned.export(d/'mesh_world.ply')
    if not len(owned.faces):self.empty(row,method,'empty_owned_joint_region');continue
    owned.apply_transform(inv);vertices=torch.tensor(np.asarray(owned.vertices).copy(),dtype=torch.float32,device='cuda');faces=torch.tensor(np.asarray(owned.faces).copy(),dtype=torch.int32,device='cuda')
    if not fast_enabled() or len(faces)<=200000:self.vertex_attributes(d,vertices,faces,vox,data)
    component=dict(volume_reference=str(root/'texture_volume.pt'),vertices=vertices.cpu(),faces=faces.cpu());save(d/'texture_volume.pt',component)
    self.deliver(row,method,d,joint=True);del component
   self.finish_exports()
   if crop_cache is not None:
    if hasattr(crop_cache,'parallel_crop_stats'):write(root/'parallel_crop.json',crop_cache.parallel_crop_stats)
    write(root/'crop_cache.json',crop_cache.report());del crop_cache
   write(root/'complete.json',dict(complete=True,chunks=len(allrows),joint_decode=True,overlap_halo_coarse_voxels=16,max_chunks_per_group=4,max_inflated_voxels=50000))
   del raw,mesh,vox,data,world,context;gc.collect();torch.cuda.empty_cache()

def main(case,family='configured',smoke=False):
 if config().get('shape_reference'):
  from .texture_from_shape import TextureWorker
  w=TextureWorker(case,family,smoke)
 else:w=Worker(case,family,smoke)
 with timed('shape_texture_objects'):w.objects()
 with timed('shape_texture_joint_sampling'):w.room_sample()
 with timed('shape_texture_joint_decoding_export'):w.room_decode()
 w.finish_exports(close=True)
 if config().get('shape_reference'):w.verify_reused_shapes()
 write(w.out/'complete.json',dict(complete=True,case=case['id'],stages=w.enabled))
