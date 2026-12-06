"""Native SS16 / shape32 / released-texture32 scene grids and observed TSDF9."""
import argparse,gc,importlib.util,uuid
import numpy as np
import torch
from PIL import Image
from .common import *
from .data import cameras,depth_k

def load(p):
 if os.environ.get('REVIEW54_AOSS_ONLY')=='1':
  from g3r.storage.references import resolve
  p=resolve(p)
 if os.environ.get('REVIEW54_THROUGHPUT')=='1':
  from .throughput_cache import PREPARED_READS
  if Path(p).name in PREPARED_READS.names:return PREPARED_READS.load(p)
 return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp.'+uuid.uuid4().hex)
 try:torch.save(v,q);q.replace(p)
 finally:q.unlink(missing_ok=True)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def interpolate(field,world,exact_native=None):
 """Trilinear native-grid interpolation, lower floor plane clamped only above floor."""
 res=field['resolution'];m=field['world_to_chunk0'].float();q=((world@m[:3,:3].T+m[:3,3])-field['origin_chunk0'])*res-.5
 dims=torch.tensor(field['dims_xyz']);maximum=dims.float()-1;floor=field['scene_bounds'][0][2]
 lower=(world[:,2]>=floor)&(q[:,2]<0);q[lower,2]=0
 bounds=torch.tensor(field['scene_bounds']);valid=((q>=0)&(q<=maximum)).all(1)&((world>=bounds[0])&(world<=bounds[1])).all(1)
 q=torch.minimum(q.clamp_min(0),maximum);lo=q.floor().long();frac=q-lo;values=torch.zeros(len(world),1024)
 if exact_native is None:exact_native=os.environ.get('GENRECON_EXACT_CPU_INTERPOLATION','0')=='1'
 if exact_native:
  from .interpolate_exact import supported,library,accumulate
  exact_native=supported(field['field']) and frac.dtype==torch.float32
  if exact_native:
   try:library()
   except Exception as error:
    print('[CPU INTERPOLATION] native unavailable; using reference:',repr(error),flush=True);exact_native=False
 if exact_native:accumulate(field['field'],lo,frac,dims,values)
 for start in range(0,0 if exact_native else len(world),1024):
  end=min(len(world),start+1024)
  for x in (0,1):
   for y in (0,1):
    for z in (0,1):
     delta=torch.tensor([x,y,z]);c=torch.minimum(lo[start:end]+delta,dims-1);key=(c[:,0]*dims[1]+c[:,1])*dims[2]+c[:,2]
     weights=torch.where(delta.bool(),frac[start:end],1-frac[start:end]).prod(1);values[start:end]+=field['field'][key].float()*weights[:,None]
 values[~valid]=0;return values,valid,lower&valid

def grid(row,res):
 xyz=torch.stack(torch.meshgrid(*[torch.arange(res)]*3,indexing='ij'),-1).reshape(-1,3);m=torch.tensor(row['bbox_to_world'],dtype=torch.float32)
 return xyz,((xyz.float()+.5)/res-.5)@m[:3,:3].T+m[:3,3]

@torch.inference_mode()
def conditions(case,smoke=False,required_stages=None,feature_extractor=None):
 import cv2
 from g3r.trainers.flow_matching.mixins.image_conditioned import DinoV3FeatureExtractor
 from g3r.modules.cond_3D.projection import project_features_on_points,Projection as DenseProjection
 from g3r.modules.cond_3D.aggregation_net import MultiViewFeatAggregator as DenseAggregator
 from g3r.modules.cond_3D.sparse_aggregation_net import MultiViewFeatAggregator as SparseAggregator
 from g3r.modules.cond_3D.sparse_projection import Projection as SparseProjection
 from g3r.modules.sparse import SparseTensor
 from g3r.data.scene_images.get_images import BaseImageSelecter
 dest=case_dir(case);p=read(dest/'plan.json');records=cameras(case);selected=[records[i] for i in case['global_indices']]
 pipe=manifest()['pipeline'];pipe=pipe.get('args',pipe)
 dino=feature_extractor if feature_extractor is not None else DinoV3FeatureExtractor(model_name=pipe['image_cond_model']['args']['model_name'],image_size=512)
 dino.cuda();dino.model.eval().requires_grad_(False)
 intr,images,_=BaseImageSelecter()._process_images([r['rgb'] for r in selected],torch.tensor([r['intrinsics_normalized'] for r in selected],dtype=torch.float32))
 feats=[]
 for start in range(0,len(images),4):
  with torch.autocast('cuda',enabled=False):feats.append(dino(images[start:start+4].cuda()).cpu())
 features=torch.cat(feats)[None].to(device='cuda',dtype=torch.bfloat16);del images,feats
 chunks=[r for r in p['rows'] if r['kind']=='structure_chunk'];first=np.asarray((chunks or p['rows'])[0]['bbox_to_world']);rel=np.array(p['structure_relative_centers'] or [[0,0,0]]);origin=torch.tensor(rel.min(0)-.5,dtype=torch.float32)
 ext=torch.tensor(np.array([r['world_to_camera'] for r in selected])@first,dtype=torch.float32)[None].cuda();intr=intr[None].cuda();fields={}
 stages=[('ss',16,'sparse_structure.pt'),('shape',32,'shape_slat.pt'),('texture',32,'texture_slat.pt')]
 if required_stages is not None:stages=[s for s in stages if s[0] in required_stages]
 for stage,res,checkpoint in stages:
  path=(Path(config()['global_input_case']) if config().get('global_input_case') else dest)/'cache'/f'global_{stage}.pt'
  if config().get('global_input_case') and not path.is_file():raise FileNotFoundError('Required immutable global field: '+str(path))
  if path.exists():fields[stage]=load(path);continue
  if stage=='ss':aggregator=DenseAggregator(1024,16).eval().requires_grad_(False).cuda();projection=DenseProjection(grid_res=16,img_patch_res=32)
  else:aggregator=SparseAggregator(1024).eval().requires_grad_(False).cuda();projection=SparseProjection(grid_res=32,img_patch_res=32)
  weights=load(Path(json.loads(os.environ['G3R_PATHS_JSON'])['models_root'])/checkpoint);aggregator.load_state_dict({k[11:]:v for k,v in weights.items() if k.startswith('aggregator.')},strict=True);del weights
  dims=np.round((rel.max(0)-rel.min(0)+1)*res).astype(int).tolist();xyz=torch.stack(torch.meshgrid(*[torch.arange(n) for n in dims],indexing='ij'),-1).reshape(-1,3)
  values=[];counts=[]
  for start in range(0,len(xyz),1024):
   coords=xyz[start:start+1024].int().cuda();points=(coords.float()+.5)/res+origin.cuda()
   with torch.autocast('cuda',enabled=False):proj,valid,cam=project_features_on_points(projection,points,features,ext,intr)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    if stage=='ss':v=aggregator(proj,valid,cam)[0]
    else:
     sp=SparseTensor(proj[0].permute(1,0,2).contiguous(),torch.cat([torch.zeros(len(coords),1,device='cuda',dtype=torch.int32),coords],1));v=aggregator(sp,valid[0].T.contiguous()).feats
   values.append(v.cpu());counts.append(valid[0].sum(0).cpu().to(torch.int16))
  field=dict(field=torch.cat(values),valid_view_count=torch.cat(counts),dims_xyz=dims,origin_chunk0=origin,world_to_chunk0=torch.tensor(np.linalg.inv(first),dtype=torch.float32),resolution=res,scene_bounds=p['scene_bounds'],global_indices=case['global_indices'],aggregator_checkpoint=str(Path(json.loads(os.environ['G3R_PATHS_JSON'])['models_root'])/checkpoint))
  save(path,field);fields[stage]=field;del aggregator,projection,values,counts;gc.collect();torch.cuda.empty_cache()
  print('[GLOBAL FIELD]',case['id'],stage,dims,flush=True)
 from g3r.conditions import observed9 as helper
 ds=[];ks=[];es=[]
 for i in case['fusion_indices']:
  r=records[i];d=depth(r);k=depth_k(r,d);ds.append(torch.from_numpy(d));ks.append(k[[0,1,0,1],[0,1,2,2]]);es.append(r['world_to_camera'])
 assert len({tuple(d.shape) for d in ds})==1
 scene=dict(depth=torch.stack(ds).cuda(),world_to_camera=torch.tensor(np.array(es),dtype=torch.float32).cuda(),intrinsics=torch.tensor(np.array(ks),dtype=torch.float32).cuda(),frame_count=len(ds),shape=ds[0].shape,sampling='nearest')
 # Validate that a recorded positive depth backprojects into observed support.
 first_depth=ds[0].numpy();yy,xx=np.where(first_depth>0);assert len(yy)>0
 chosen=len(yy)//2;y,x=int(yy[chosen]),int(xx[chosen]);z=float(first_depth[y,x]);fx,fy,cx,cy=ks[0]
 point=np.array([(x+.5-cx)/fx*z,(y+.5-cy)/fy*z,z]);cam=np.linalg.inv(np.asarray(es[0]));world_point=point@cam[:3,:3].T+cam[:3,3]
 probe,observed=helper.fuse_projective_tsdf(torch.tensor(world_point[None],dtype=torch.float32),scene,.025,8)
 assert int(observed[0])>0 and torch.isfinite(probe).all(), 'Depth projection lost its own observed surface'
 write(dest/'projective_depth_probe.json',dict(complete=True,source_pixel=[x,y],world_point=world_point.tolist(),observed_count=int(observed[0]),tsdf=float(probe[0])))
 for row in p['rows']:
  if config().get('object_ablation_only') and row['kind']!='object':continue
  d=Path(row['preparation'])
  for res in sorted({32,config()['resolution']}):
   xyz,world=grid(row,res);local=(xyz.float()+.5)/res-.5
   candidates=([row['box']]+p['detector_boxes']) if row['kind']=='structure_chunk' else p['detector_boxes']
   b7,meta=helper.build_bbox_features(dict(provenance=dict(bbox=row['box']),identity=dict(sample_id=row['sample_id'])),candidates,local,world,torch.ones(len(world),dtype=torch.bool),.5/16)
   meta.update(outside_room_policy='no spatial room mask; global validity separate',membership_tau=.5/16,native_query_resolution=res)
   tsdf,count=helper.fuse_projective_tsdf(world,scene,.025,8)
   spatial=torch.cat([b7.T.reshape(7,res,res,res),tsdf.reshape(1,res,res,res),(count>0).float().reshape(1,res,res,res)])
   assert not spatial[7][spatial[8]==0].any()
   save(d/f'spatial_condition_{res}.pt',dict(bbox_tsdf=spatial,observed_count=count.reshape(res,res,res),metadata=meta,fusion_indices=case['fusion_indices'],native_query=True,resolution=res))
  spatial=load(d/f"spatial_condition_{config()['resolution']}.pt")['bbox_tsdf']
  # Shape/texture checkpoints still consume native 32^3 conditions.
  save(row['spatial_condition'],load(d/f"spatial_condition_{config()['resolution']}.pt"))
  im=torch.from_numpy(np.array(Image.open(d/'condition_rgb.png').convert('RGB'),copy=True)).permute(2,0,1).float()[None].cuda()/255
  with torch.autocast('cuda',enabled=False):native=dino(im).float().cpu()
  with torch.autocast('cuda',dtype=torch.bfloat16):amp=dino(im).float().cpu()
  _,w16=grid(row,16);feat,valid,restored=interpolate(fields['ss'],w16)
  save(d/'ss_condition.pt',dict(cond_2D=amp,cond_3D=feat,bbox_tsdf=spatial,global_valid=valid,global_floor_restored=restored))
  save(d/'local_image_features.pt',dict(native=native,amp=amp))
  print('[CONDITION]',case['id'],row['sample_id'],flush=True)
 write(dest/'condition_complete.json',dict(complete=True,global_views=len(selected),fusion_views=len(ds),native_stage_resolutions=[s[1] for s in stages],spatial_resolution=config()['resolution'],released_texture_own_aggregator='texture' in fields))
