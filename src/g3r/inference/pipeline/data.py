"""Source adapters. All canonical poses are OpenCV world-to-camera in metres.
Intrinsics use boundary coordinates (pixel centres i+.5).
"""
import copy,itertools,shutil,tempfile
import numpy as np
from PIL import Image
from .common import *

def box(center,size,rotation,identifier):
 c=np.asarray(center,float);s=np.asarray(size,float);r=np.asarray(rotation,float);side=float(max(s));corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
 if side<=0 or not np.allclose(r.T@r,np.eye(3),atol=1e-4):raise ValueError('Invalid OBB')
 return dict(node_id=str(identifier),perturbed_center_xyz_m=c.tolist(),perturbed_size_local_xyz_m=s.tolist(),perturbed_rotation_matrix_local_to_world=r.tolist(),cube_center_xyz_m=c.tolist(),cube_side_m=side,cube_rotation_matrix_local_to_world=r.tolist(),cube_corners_xyz_m=(corners*side@r.T+c).tolist())
def row_for(b,i):
 from g3r.geometry.crops import crop_matrix
 return dict(kind='object',component_id=f'{i:03d}',box=b,bbox_to_world=crop_matrix(b).tolist())

BOXFUSION_COORDINATE_CONVENTION = 'boxfusion_local_z_up_v1'

def canonicalize_boxfusion_box(value):
 """Re-express native CuTR -Y-up boxes in the training crop's +Z-up basis.

 This is a signed axis permutation, not a rotation of the physical OBB.
 Reorder dimensions as well as axes so all world-space corners stay fixed.
 The bbox-relative XYZ feature channels must use this same new basis.
 """
 b=copy.deepcopy(value)
 r=np.asarray(b['perturbed_rotation_matrix_local_to_world'],float)
 crop_r=np.asarray(b['cube_rotation_matrix_local_to_world'],float)
 up=np.array([0.,0.,1.])
 if np.allclose(r[:,2],up,atol=1e-4) and np.allclose(crop_r[:,2],up,atol=1e-4):
  b['coordinate_convention']=BOXFUSION_COORDINATE_CONVENTION
  return b
 if not (np.allclose(-r[:,1],up,atol=1e-4) and np.allclose(-crop_r[:,1],up,atol=1e-4)):
  raise ValueError('BoxFusion boxes must have native local -Y up or canonical local +Z up')
 # New axes in the old frame: +X, +Z, -Y. det(Q)=+1.
 q=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
 b['native_boxfusion_basis']=dict(rotation=r.tolist(),size=b['perturbed_size_local_xyz_m'],
                                 crop_rotation=crop_r.tolist(),new_to_native=q.tolist())
 b['perturbed_rotation_matrix_local_to_world']=(r@q).tolist()
 b['perturbed_size_local_xyz_m']=(np.asarray(b['perturbed_size_local_xyz_m'])@np.abs(q)).tolist()
 b['cube_rotation_matrix_local_to_world']=(crop_r@q).tolist()
 corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
 b['cube_corners_xyz_m']=(corners*b['cube_side_m']@(crop_r@q).T+b['cube_center_xyz_m']).tolist()
 b['coordinate_convention']=BOXFUSION_COORDINATE_CONVENTION
 return b

def source(cfg):
 dataset=cfg['dataset'];sid=cfg['scene'];path=cfg.get('source_manifest')
 if path:s=read(path)
 else:raise ValueError('Provide an explicit source_manifest; no historical scene fallback')
 if s['scene']!=sid:raise ValueError('Source scene mismatch')
 aliases={'front3d':'front3d','sage':'sage10k','scannetpp':'scannetpp','scrream':'sccream','sccream':'sccream','sage10k':'sage10k'}
 if aliases[s['dataset']]!=dataset:raise ValueError('Source dataset mismatch')
 s=copy.deepcopy(s);s['source_manifest']=str(path);s['source_manifest_sha256']=sha(path)
 s['dataset']=dataset
 if cfg.get('boxes_manifest'):
  supplied=read(cfg['boxes_manifest'])
  if supplied.get('bbox_source')!=cfg['bbox_source']:raise ValueError('boxes_manifest bbox_source must match requested source')
  if cfg['bbox_source']=='manual_review':
   if supplied.get('schema')!='reviewed_boxes_v1' or supplied.get('scene')!=sid or supplied.get('dataset')!=dataset:raise ValueError('Reviewed box manifest schema/scene/dataset mismatch')
   ids=[str(b.get('node_id',b.get('id'))) for b in supplied['objects']]
   if len(set(ids))!=len(ids):raise ValueError('Duplicate reviewed box IDs')
  raw=supplied['objects'];boxes=[b if 'cube_side_m' in b else box(b['center'],b['size'],b.get('rotation',np.eye(3).tolist()),b.get('id',i)) for i,b in enumerate(raw)]
  # The scene inventory can carry an older detector's filter/crop description.
  # Replacing boxes must also replace that provenance, without changing geometry.
  s['inventory_box_provenance']={k:copy.deepcopy(s[k]) for k in ['source_box_manifest','source_box_sha256','bbox_filter'] if k in s}
  s['source_box_manifest']=str(Path(cfg['boxes_manifest']).resolve())
  s['source_box_sha256']=sha(cfg['boxes_manifest'])
  s['bbox_filter']=copy.deepcopy(supplied.get('filter',{}))
  s['object_crop_policy']=dict(source='explicit supplied box geometry',
    side_over_longest_obb_side={str(b['node_id']):float(b['cube_side_m']/max(b['perturbed_size_local_xyz_m'])) for b in boxes})
 elif s.get('bbox_source')==cfg['bbox_source']:boxes=s['detector_boxes']
 elif cfg['bbox_source']=='gt' and dataset=='sage10k':
  from scipy.spatial.transform import Rotation
  boxes=[box(b['gt_center_xyz_m'],b['gt_size_local_xyz_m'],Rotation.from_euler('xyz',b['gt_euler_xyz_degrees'],degrees=True).as_matrix(),b['node_id']) for b in s['detector_boxes']]
 elif cfg['bbox_source']=='perturbed_gt' and dataset=='sage10k':boxes=s['detector_boxes']
 elif cfg['bbox_source']=='boxfusion' and dataset in ['scannetpp','sccream'] and 'boxfusion' in s.get('source_box_manifest','').lower():boxes=s['detector_boxes']
 else:raise ValueError(f"No certified {cfg['bbox_source']} boxes for this scene; supply boxes_manifest. No automatic substitution.")
 if cfg['bbox_source']=='boxfusion':boxes=[canonicalize_boxfusion_box(b) for b in boxes]
 # An explicit scale sets the absolute crop side, never compounds saved padding.
 # The physical inside-condition OBB and its centre/orientation stay unchanged.
 if cfg.get('object_crop_scale') is not None:
  scale=cfg['object_crop_scale'];corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
  for b in boxes:
   b['cube_side_m']=float(scale*max(b['perturbed_size_local_xyz_m']))
   b['cube_corners_xyz_m']=(corners*b['cube_side_m']@np.asarray(b['cube_rotation_matrix_local_to_world']).T+np.asarray(b['cube_center_xyz_m'])).tolist()
  s['object_crop_policy']=dict(source='explicit object_crop_scale',scale=scale,
    side_over_longest_obb_side={str(b['node_id']):scale for b in boxes})
 # max_objects only limits targets; chunk_only also removes object conditioning.
 if cfg.get('chunk_only'):boxes=[]
 for i,b in enumerate(boxes):b.setdefault('object_index',i)
 chunks=[r for r in s['rows'] if r['kind']=='structure_chunk']
 original_ids={str(r['box']['node_id']):r['component_id'] for r in s['rows'] if r['kind']=='object'}
 objects=[]
 for i,b in enumerate(boxes):
  row=row_for(b,i);stable_id=f"{int(b.get('object_index',i)):03d}";row['component_id']=stable_id if cfg.get('boxes_manifest') else original_ids.get(str(b['node_id']),stable_id);objects.append(row)
 rows=chunks+objects
 if len({(r['kind'],r['component_id']) for r in rows})!=len(rows):raise ValueError('Duplicate component IDs')
 for r in rows:r['sample_id']=f"{sid}_{'chunk' if r['kind']=='structure_chunk' else 'object'}_{r['component_id']}"
 if cfg.get('sample_ids'):rows=[r for r in rows if r['sample_id'] in cfg['sample_ids']];assert len(rows)==len(cfg['sample_ids'])
 if cfg.get('max_chunks') is not None:
  keep=[r for r in rows if r['kind']=='structure_chunk'][:cfg['max_chunks']];rows=keep+[r for r in rows if r['kind']=='object']
 if cfg.get('max_objects') is not None:rows=[r for r in rows if r['kind']=='structure_chunk']+[r for r in rows if r['kind']=='object'][:cfg['max_objects']]
 if not rows:raise ValueError('No crops selected')
 chunks=[r for r in rows if r['kind']=='structure_chunk']
 if chunks:
  first=np.array(chunks[0]['bbox_to_world']);rel=[]
  if first[0,0]<=0 or not np.allclose(first[:3,:3],np.eye(3)*first[0,0]):raise ValueError('Joint owned-cell export requires axis-aligned deterministic cubic chunks')
  for r in chunks:
   m=np.array(r['bbox_to_world'])
   if not np.allclose(m[:3,:3],first[:3,:3]):raise ValueError('Joint chunks require the same scale and rotation')
   rel.append(np.linalg.solve(first[:3,:3],m[:3,3]-first[:3,3]))
  if not np.allclose(np.array(rel)*16,np.round(np.array(rel)*16),atol=1e-4):raise ValueError('Chunks must align to the 16-grid for joint decoding')
 s.update(rows=rows,detector_boxes=boxes,bbox_source=cfg['bbox_source'],box_provenance=dict(selection=cfg['bbox_source'],manifest=cfg.get('boxes_manifest') or s.get('source_box_manifest') or str(path),exact_gt_rebuilt=(cfg['bbox_source']=='gt' and dataset=='sage10k' and not cfg.get('boxes_manifest'))));s.pop('source_plan',None)
 s['box_provenance']['chunk_only']=bool(cfg.get('chunk_only'))
 records=[]
 for i,r in enumerate(s['camera_records']):
  if all(k in r for k in ['width','height','intrinsics_rgb_pixels','intrinsics_normalized']):records.append(dict(r,index=i))
  else:records.append(normalize_camera(r,i))
 for r in records:
  if not Path(r['rgb']).is_file() or not Path(r['depth']).is_file():raise FileNotFoundError(f"Missing RGB/depth for {r['frame']}")
  if np.array(r['world_to_camera']).shape!=(4,4):raise ValueError('Expected 4x4 OpenCV world_to_camera')
 s['camera_records']=records;return s

def depth_k(r,d):
 if 'intrinsics_depth_pixels' in r:return np.asarray(r['intrinsics_depth_pixels'],float)
 k=np.asarray(r['intrinsics_rgb_pixels'],float).copy();k[0]*=d.shape[1]/r['width'];k[1]*=d.shape[0]/r['height'];return k

def prepare_depths(case):
 cfg=config();original=OUT/'sources'/f"{case['scene']}.original.json"
 if not original.exists():write(original,read(OUT/'sources'/f"{case['scene']}.json"))
 s=read(original);records=s['camera_records'];wanted=sorted(set(case['fusion_indices']+case['global_indices']));kind=cfg['depth_source'];dest=case_dir(case)
 if cfg.get('depth_manifest'):
  supplied=read(cfg['depth_manifest'])
  if supplied['depth_source']!=kind or supplied['pixel_convention']!='boundary' or supplied['scene']!=cfg['scene']:raise ValueError('Depth manifest source/scene/calibration mismatch')
  mapped={int(r['index']):r for r in supplied['camera_records']}
  for i in wanted:
   r=mapped[i]
   if Path(r['rgb']).resolve()!=Path(records[i]['rgb']).resolve():raise ValueError('Depth/RGB frame identity mismatch')
   records[i]=normalize_camera(r,i)
  s['depth_provenance']=dict(manifest=cfg['depth_manifest'],sha256=sha(cfg['depth_manifest']),source=kind)
 elif kind=='vggt_omega':
  raise ValueError('Supply a depth_manifest from the established aligned VGGT preprocessing')
 elif kind=='arkit':
  from g3r.preparation.depth.augmentation import augment_depth
  from g3r.preparation.depth.resampling import nearest_pixel_center
  profile=read(PACKAGE/'arkit.json');root=dest/'arkit';root.mkdir(exist_ok=True);audits=[]
  for i in wanted:
   r=records[i];d=depth(r);k=depth_k(r,d);k[0,2]-=.5;k[1,2]-=.5
   noisy,audit=augment_depth(d,k.astype(np.float32),np.linalg.inv(r['world_to_camera']).astype(np.float32),profile,seed=cfg['seed'],scene=cfg['scene'],frame=r['frame'],variant=0,severity=1.,persistent_fraction=None,native_grid=True)
   if not np.isfinite(noisy).all() or (noisy<0).any() or (noisy>65.535).any() or (noisy[d<=0]!=0).any():raise ValueError('Augmented depth violates finite metric uint16-mm/unknown contract')
   mm=np.rint(noisy*1000).astype(np.uint16);low=nearest_pixel_center(mm);path=root/f'{i:06d}.png';Image.fromarray(low).save(path)
   sx=256/d.shape[1];sy=192/d.shape[0];k[0]*=sx;k[1]*=sy;k[0,2]+=(sx-1)*.5+.5;k[1,2]+=(sy-1)*.5+.5
   records[i]=dict(r,depth=str(path),depth_scale=.001,intrinsics_depth_pixels=k.tolist(),depth_source='arkit_simulated_mild_v3',depth_width=256,depth_height=192)
   audits.append(dict(index=i,sha256=sha(path),audit=audit))
  s['depth_provenance']=dict(source='arkit_simulated_mild_v3',profile=profile,frames=audits,native_noise_once=True)
 else:s['depth_provenance']=dict(source='gt',source_manifest=s['source_manifest'])
 for i in wanted:
  d=depth(records[i]);valid=np.isfinite(d)&(d>0)
  if not valid.any():raise ValueError(f'No valid depth in frame {i}')
  if not np.isfinite(d).all() or (d<0).any():raise ValueError('Depth must be finite metric optical Z, invalid=0')
 s['camera_records']=records;write(OUT/'sources'/f"{case['scene']}.json",s);write(dest/'camera_records.json',records)

def cameras(case):
 from .shared_inputs import input_path
 return read(input_path(case_dir(case),'camera_records.json'))

def copy_prepared_tsdf(mesh,target,expected_sha256):
 """Persist exact input bytes; object-store mounts may lose symlink metadata."""
 mesh,target=Path(mesh),Path(target)
 if sha(mesh)!=expected_sha256:raise ValueError('Prepared TSDF contents changed')
 if target.exists() or target.is_symlink():
  if not target.is_file() or sha(target)!=expected_sha256:
   raise ValueError('Different TSDF already exists: '+str(target))
  if not target.is_symlink():return
 target.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.tsdf_',suffix='.tmp',delete=False) as f:
  temporary=Path(f.name)
 try:
  shutil.copyfile(mesh,temporary)
  if sha(temporary)!=expected_sha256:raise ValueError('Prepared TSDF copy verification failed')
  shared=os.environ.get('GENRECON_SHARED_OUTPUT_ROOT')
  if shared and target.resolve().is_relative_to(Path(shared).resolve()):temporary.chmod(0o666)
  temporary.replace(target)
 finally:temporary.unlink(missing_ok=True)

def fuse(case):
 import open3d as o3d,cv2
 cfg=config();dest=case_dir(case);records=cameras(case)
 if cfg.get('prepared_tsdf_manifest'):
  supplied=read(cfg['prepared_tsdf_manifest']);mesh=Path(cfg['prepared_tsdf_manifest']).parent/'tsdf_mesh.ply'
  if not supplied.get('complete') or supplied['source']!=cfg['depth_source'] or supplied['fusion_indices']!=case['fusion_indices'] or supplied['voxel_m']!=cfg['voxel_m'] or supplied['sdf_trunc']!=.025:raise ValueError('Prepared TSDF contract mismatch')
  target=dest/'tsdf_mesh.ply'
  copy_prepared_tsdf(mesh,target,supplied['sha256'])
  write(dest/'fusion.json',dict(supplied,reused_preparation_manifest=cfg['prepared_tsdf_manifest']))
  return
 volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=cfg['voxel_m'],sdf_trunc=.025,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=1)
 for i in case['fusion_indices']:
  r=records[i];d=depth(r);h,w=d.shape;k=depth_k(r,d);rgb=cv2.resize(np.array(Image.open(r['rgb']).convert('RGB')),(w,h),interpolation=cv2.INTER_AREA)
  rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),o3d.geometry.Image(np.ascontiguousarray(d)),depth_scale=1.,depth_trunc=20.,convert_rgb_to_intensity=False)
  # Open3D uses integer pixel centres; canonical records use boundary centres.
  volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2]-.5,k[1,2]-.5),np.array(r['world_to_camera']))
 mesh=volume.extract_triangle_mesh()
 if not len(mesh.triangles):raise ValueError('TSDF fusion produced an empty mesh')
 mesh.compute_vertex_normals();o3d.io.write_triangle_mesh(str(dest/'tsdf_mesh.ply'),mesh)
 write(dest/'fusion.json',dict(complete=True,source=cfg['depth_source'],fusion_indices=case['fusion_indices'],voxel_m=cfg['voxel_m'],sdf_trunc=.025,faces=len(mesh.triangles),sha256=sha(dest/'tsdf_mesh.ply')))
