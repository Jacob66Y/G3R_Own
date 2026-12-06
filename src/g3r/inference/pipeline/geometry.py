"""CPU-only fixed boxes, local RGB crops, exact triangle crops and evaluation targets."""
import argparse, copy, shutil
import numpy as np
import trimesh
from PIL import Image
from .common import *
from .common import depth as read_depth
from g3r.geometry.crops import MeshSource,clip_mesh

def image_for(box,records,folder):
    cube=np.array(box['cube_corners_xyz_m'],np.float32);center=np.array(box['perturbed_center_xyz_m']);rotation=np.array(box['perturbed_rotation_matrix_local_to_world'])
    half=np.array(box['perturbed_size_local_xyz_m'])/2;choices=[]
    for r in records:
        e=np.array(r['world_to_camera'],np.float32);k=np.array(r['intrinsics_rgb_pixels'],np.float32);w,h=r['width'],r['height']
        xyz=cube@e[:3,:3].T+e[:3,3];uvh=xyz@k.T;uv=uvh[:,:2]/np.maximum(uvh[:,2:],1e-6)
        front=uv[xyz[:,2]>0]
        if not len(front):continue
        lo=np.maximum(front.min(0),0);hi=np.minimum(front.max(0),[w,h])
        if np.any(hi<=lo):continue
        fully=bool((xyz[:,2]>0).all() and (uv>=0).all() and (uv[:,0]<=w-1).all() and (uv[:,1]<=h-1).all())
        side=min(max(float((hi-lo).max())*1.3,96),w,h);mid=(lo+hi)/2
        left=int(np.clip(mid[0]-side/2,0,w-side));top=int(np.clip(mid[1]-side/2,0,h-side))
        crop=[left,top,left+int(side),top+int(side)]
        depth=read_depth(r)
        if depth.shape!=(h,w):
            import cv2
            depth=cv2.resize(depth,(w,h),interpolation=cv2.INTER_LINEAR)
        yy,xx=np.mgrid[4:h:8,4:w:8];z=depth[4::8,4::8].ravel()
        p=np.stack([(xx.ravel()+.5-k[0,2])/k[0,0]*z,(yy.ravel()+.5-k[1,2])/k[1,1]*z,z],1)
        inv=np.linalg.inv(e);world=p@inv[:3,:3].T+inv[:3,3]
        count=int(((np.abs((world-center)@rotation)<=half).all(1)&(z>0)).sum())
        choices.append(((int(count>0),int(fully),count,float(np.prod(hi-lo))),r,crop,fully))
    fallback=None
    if choices:
        score,r,crop,fully=max(choices,key=lambda x:x[0])
    else:
        # Sparse selected views can miss a retained object entirely. Keep the
        # same view budget and all objects: supply scene context from the
        # selected camera looking most nearly toward its centre. Do not imply
        # that this is an observed object crop, or borrow an unselected view.
        if not records:raise ValueError('Local RGB requires at least one selected camera')
        def facing(record):
            e=np.asarray(record['world_to_camera'],np.float64)
            p=e[:3,:3]@center+e[:3,3]
            return float(p[2]/max(np.linalg.norm(p),1e-12))
        r=max(records,key=facing)
        crop=[0,0,r['width'],r['height']];fully=False;score=(0,0,0,0.)
        fallback='no_selected_view_intersects_crop; full_frame_context_nearest_optical_direction'
    with Image.open(r['rgb']) as im:im.convert('RGB').crop(crop).resize((512,512),Image.Resampling.LANCZOS).save(folder/'condition_rgb.png')
    k=np.array(r['intrinsics_rgb_pixels'],dtype=np.float64);k[0,2]-=crop[0];k[1,2]-=crop[1];k[0]/=crop[2]-crop[0];k[1]/=crop[3]-crop[1]
    result=dict(source_rgb=r['rgb'],source_frame=r['frame'],registered_camera_index=r['index'],world_to_camera=r['world_to_camera'],
        intrinsics_crop_normalized=k.tolist(),crop_xyxy=crop,fully_framed=fully,observed_bbox_depth_samples=score[2],context_only=score[2]==0)
    if fallback:result['fallback_reason']=fallback
    return result

def ownership(rows):
 chunks=[r for r in rows if r['kind']=='structure_chunk']
 if not chunks:return rows
 centers=np.array([r['bbox_to_world'] for r in chunks])[:,:3,3]
 for row,c in zip(chunks,centers):
  side=row['box']['cube_side_m'];lo=c-side/2;hi=c+side/2
  for axis in range(3):
   below=centers[:,axis][centers[:,axis]<c[axis]-1e-5];above=centers[:,axis][centers[:,axis]>c[axis]+1e-5]
   if len(below):lo[axis]=(below.max()+c[axis])/2
   if len(above):hi[axis]=(above.min()+c[axis])/2
  row['owned_bounds_world']=[lo.tolist(),hi.tolist()]
 return rows

def fixed(sid):
 source=read(OUT/'sources'/(sid+'.json'));dest=OUT/'fixed'/sid
 if (dest/'complete.json').exists():return
 dest.mkdir(parents=True,exist_ok=True);rows=ownership(copy.deepcopy(source['rows']))
 oldrows={}
 if source.get('source_plan'):oldrows={(r['kind'],r['component_id']):r for r in read(source['source_plan'])['rows']}
 for row in rows:
  folder=dest/row['sample_id'];folder.mkdir(exist_ok=True)
  old=oldrows.get((row['kind'],row['component_id']))
  oldimage=Path(old['preparation'])/'condition_rgb.png' if old else None
  if False:  # Never reuse a crop after changing box/camera contracts.
   shutil.copyfile(oldimage,folder/'condition_rgb.png');row['selected_view']=old['selected_view']
  else:row['selected_view']=image_for(row['box'],[source['camera_records'][i] for i in manifest()['cases'][0]['fusion_indices']],folder)
  row['fixed_image']=str(folder/'condition_rgb.png')
  from g3r.visualization.boxes import bbox_wireframe
  bbox_wireframe(row['box']['cube_corners_xyz_m'],folder/'bbox.ply')
  print('[FIXED RGB]',sid,row['sample_id'],flush=True)
 write(dest/'rows.json',rows);write(dest/'complete.json',dict(complete=True,rows=len(rows),local_RGB_fixed_across_all_variants=True))

def geometry(case):
 source=read(OUT/'sources'/(case['scene']+'.json'));dest=case_dir(case)
 if (dest/'geometry_complete.json').exists():return
 assert read(dest/'fusion.json')['complete'];rows=copy.deepcopy(read(OUT/'fixed'/case['scene']/'rows.json'));mesh=MeshSource(dest/'tsdf_mesh.ply')
 # Conservative world-space face AABBs avoid scanning the full scene per crop.
 lo_blocks=[];hi_blocks=[]
 for start in range(0,len(mesh.faces),200000):
  triangles,_=mesh.block(start,start+200000);lo_blocks.append(triangles.min(1).astype(np.float32));hi_blocks.append(triangles.max(1).astype(np.float32))
 face_lo=np.concatenate(lo_blocks);face_hi=np.concatenate(hi_blocks);del lo_blocks,hi_blocks
 def crop_one(row):
  d=dest/'cache/inputs'/row['sample_id'];d.mkdir(parents=True,exist_ok=True)
  if not ((d/'crop_audit.json').exists() and (d/'input_mesh_normalized.ply').exists() and (d/'input_mesh_world.ply').exists()):
   cc=np.asarray(row['box']['cube_corners_xyz_m']);candidate=((face_hi>=cc.min(0)-1e-6)&(face_lo<=cc.max(0)+1e-6)).all(1)
   subset=copy.copy(mesh);subset.faces=mesh.faces[candidate]
   local,audit=clip_mesh(subset,np.asarray(row['bbox_to_world']));local.export(d/'input_mesh_normalized.ply');local.apply_transform(row['bbox_to_world']);local.export(d/'input_mesh_world.ply');write(d/'crop_audit.json',audit)
  audit=read(d/'crop_audit.json')
  for name in ['condition_rgb.png','bbox.ply']:shutil.copyfile(OUT/'fixed'/case['scene']/row['sample_id']/name,d/name)
  row.update(preparation=str(d),spatial_condition=str(d/'spatial_condition.pt'),input_mesh_sha256=sha(d/'input_mesh_normalized.ply'),input_faces=audit['output_faces'])
  print('[GEOMETRY]',case['id'],row['sample_id'],audit['output_faces'],flush=True)
  return row
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(4) as pool:rows=list(pool.map(crop_one,rows))

 chunks=[r for r in rows if r['kind']=='structure_chunk'];m=np.asarray((chunks or rows)[0]['bbox_to_world']);rel=[np.linalg.solve(m[:3,:3],np.asarray(r['bbox_to_world'])[:3,3]-m[:3,3]).tolist() for r in chunks]
 assert np.allclose(np.array(rel)*16,np.round(np.array(rel)*16),atol=1e-4)
 plan=dict(source,rows=rows,case=case,blend=BLEND,structure_relative_centers=rel,source_tsdf=str(dest/'tsdf_mesh.ply'),global_feature_indices=case['global_indices'])
 write(dest/'plan.json',plan);write(dest/'geometry_complete.json',dict(complete=True,objects=len(source['detector_boxes']),chunks=len(chunks)))
