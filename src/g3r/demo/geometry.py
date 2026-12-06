"""Geometry shared by CPU preparation, inference and the browser contracts."""
import itertools
import json
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

CORNERS = np.array(list(itertools.product([-.5,.5], repeat=3)))
COLORS = ['#6ce0ce','#f4b55e','#869cff','#f087aa','#bce775','#dc95ec','#6cc9f1']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def validate_boxes(value):
    boxes = value.get('objects')
    if not isinstance(boxes, list) or len(boxes)>64:
        raise ValueError('Provide at most 64 boxes.')
    ids = set()
    for b in boxes:
        identity = str(b['node_id'])
        if not identity.isdigit() or identity in ids:
            raise ValueError('Box IDs must be unique nonnegative integers.')
        ids.add(identity)
        c = np.asarray(b['perturbed_center_xyz_m'], float)
        s = np.asarray(b['perturbed_size_local_xyz_m'], float)
        r = np.asarray(b['perturbed_rotation_matrix_local_to_world'], float)
        if c.shape!=(3,) or s.shape!=(3,) or r.shape!=(3,3):
            raise ValueError('Invalid box dimensions.')
        if not all(np.isfinite(x).all() for x in [c,s,r]) or np.any(s<=0):
            raise ValueError('Box dimensions must be positive and all values finite.')
        if not np.allclose(r@r.T,np.eye(3),atol=1e-5) or abs(np.linalg.det(r)-1)>1e-5:
            raise ValueError('Rotations must be orthonormal and right handed.')
        if len(str(b.get('label',''))) > 160:
            raise ValueError('Labels must be at most 160 characters.')
    scale = value.get('viewer_edit',{}).get('object_crop_scale',1.1)
    if not isinstance(scale,(int,float)) or not np.isfinite(scale) or not 1<=scale<=3:
        raise ValueError('Crop scale must be between 1 and 3.')
    return boxes


def backproject(depth, k):
    y,x = np.indices(depth.shape)
    return np.stack([(x+.5-k[0,2])/k[0,0],(y+.5-k[1,2])/k[1,1],np.ones_like(x)],-1)*depth[...,None]


def plane_fit(points, *, automatic=False):
    """RANSAC with camera-up prior only during automatic floor discovery."""
    points = np.asarray(points, float)
    if len(points)<100:
        raise ValueError('Select a floor patch with at least 100 valid depth pixels.')
    rng=np.random.default_rng(20261019)
    points=points[rng.choice(len(points),min(5000,len(points)),replace=False)]
    threshold=max(.0025*float(np.median(np.linalg.norm(points,axis=1))),1e-4)
    best=-1; keep=None
    for _ in range(700):
        p=points[rng.choice(len(points),3,replace=False)]
        n=np.cross(p[1]-p[0],p[2]-p[0]);length=np.linalg.norm(n)
        if length<1e-10:continue
        n/=length
        if automatic and abs(n[1])<.55:continue
        d=-n@p[0];mask=np.abs(points@n+d)<threshold
        score=int(mask.sum())
        if score>best:best=score;keep=mask
    if keep is None or keep.sum()<50:
        raise ValueError('No supported floor plane found. Select a visible floor patch.')
    for _ in range(4):
        origin=points[keep].mean(0)
        _,_,vh=np.linalg.svd(points[keep]-origin,full_matrices=False)
        n=vh[-1];d=-n@origin
        keep=np.abs(points@n+d)<threshold
        if keep.sum()<50:raise ValueError('Floor plane has too few inliers.')
    # Camera convention: +Y down; later world convention: +Z up.
    axis=np.array([0.,-1.,0.]) if automatic else np.array([0.,0.,1.])
    if n@axis<0:n=-n;d=-d
    residual=points[keep]@n+d
    return n,float(d),dict(threshold=threshold,sample_count=len(points),inlier_count=int(keep.sum()),
        inlier_rmse=float(np.sqrt(np.mean(residual**2))))


def floor_record(n, d, stats, regions=None, size=None, automatic=False):
    n=np.asarray(n,float);n/=np.linalg.norm(n)
    x=np.array([1.,0.,0.]);x-=n*(x@n)
    if np.linalg.norm(x)<1e-6:x=np.array([0.,1.,0.]);x-=n*(x@n)
    x/=np.linalg.norm(x);r=np.stack([x,np.cross(n,x),n])
    m=np.eye(4);m[:3,:3]=r;m[:3,3]=r@(d*n)
    return dict(plane_original_world=dict(normal=n.tolist(),offset=d),original_world_to_floor=m.tolist(),
        floor_to_original_world=np.linalg.inv(m).tolist(),surface='Automatic floor estimate' if automatic else 'Selected floor patch',
        regions_pixels=regions or [],region_image_size=size,correction_degrees=float(np.degrees(np.arccos(np.clip(n[2],-1,1)))),
        confidence='low' if stats['inlier_count']/max(1,stats['sample_count'])<.35 else 'supported',
        source='MoGe3 depth; estimated scale',**stats)


def make_scene(job):
    raw=np.load(job/'moge3.npz');depth=raw['depth'];h,w=depth.shape
    k=raw['intrinsics'].astype(float).copy();k[0]*=w;k[1]*=h
    valid=raw['mask'].astype(bool)&np.isfinite(depth)&(depth>0)
    xyz=backproject(np.where(valid,depth,0),k)
    # Discard only the deepest tail for initial scene layout; retain it in raw depth.
    foreground=valid&(depth<=np.quantile(depth[valid],.97))
    y,x=np.indices(depth.shape);candidates=foreground&(y>h*.55)
    try:
        n,d,stats=plane_fit(xyz[candidates],automatic=True)
        floor_note='Automatic floor estimate; inspect the grid and select a patch if needed.'
    except ValueError:
        n=np.array([0.,-1.,0.]);d=-np.quantile(xyz[foreground]@n,.02)
        stats=dict(threshold=0.,sample_count=int(candidates.sum()),inlier_count=0,inlier_rmse=0.)
        floor_note='No reliable floor found. Select a floor patch on the photo before reconstruction.'
    camera_floor=floor_record(n,d,stats,automatic=True)
    frame=np.array(camera_floor['original_world_to_floor'])
    world=xyz@frame[:3,:3].T+frame[:3,3]
    bounds=np.quantile(world[foreground],[.005,.995],axis=0)
    scale=3/max(.1,float(bounds[1,2]-bounds[0,2]))
    world*=scale;bounds*=scale;frame[:3,3]*=scale
    np.save(job/'depth_normalized.npy',np.where(foreground,depth*scale,0).astype('f4'))
    positions=world[valid].astype('<f4');colors=np.asarray(Image.open(job/'input.png').convert('RGB'))[valid]
    if len(positions)<100:raise ValueError('Depth estimation produced too few valid pixels.')
    # Bound upload preview independently of full-resolution depth used in inference.
    indices=np.arange(0,len(positions),max(1,int(np.ceil(len(positions)/350000))))
    positions=positions[indices];colors=colors[indices];fg=foreground[valid][indices].astype('u1');count=len(indices)
    with (job/'points.bin').open('wb') as stream:
        stream.write(struct.pack('<4sIII',b'DPC1',count,w,h));stream.write(positions.tobytes());stream.write(colors.tobytes());stream.write(fg.tobytes())
    camera=dict(index=0,source_index=0,frame='input.png',rgb=str(job/'input.png'),depth=str(job/'depth_normalized.npy'),
        depth_scale=1.,width=w,height=h,depth_width=w,depth_height=h,intrinsics_rgb_pixels=k.tolist(),
        intrinsics_depth_pixels=k.tolist(),intrinsics_normalized=raw['intrinsics'].tolist(),camera_to_world=frame.tolist(),
        world_to_camera=np.linalg.inv(frame).tolist(),depth_source='moge3')
    stats={**stats,'threshold':stats['threshold']*scale,'inlier_rmse':stats['inlier_rmse']*scale}
    floor=floor_record([0,0,1],0,stats,automatic=True,size=[w,h]);floor['note']=floor_note
    scene=dict(id=job.name,title=read(job/'upload.json')['name'],width=w,height=h,point_count=count,foreground_count=int(fg.sum()),
        cloud='points.bin',image='input.png',boxes=dict(schema='reviewed_boxes_v1',scene='demo_'+job.name,dataset='front3d',bbox_source='manual_review',objects=[]),
        camera=camera,normalization_scale=scale,focus_bounds=bounds.tolist(),default_crop_scale=1.1,
        coordinate_frame='normalized MoGe3 Z-up world; no ground truth',floor=floor)
    write(job/'scene.json',scene)


def refit_floor(job, polygons):
    scene=read(job/'scene.json');h,w=scene['height'],scene['width']
    if not isinstance(polygons,list) or not polygons or len(polygons)>20:raise ValueError('Select a floor polygon.')
    canvas=Image.new('1',(w,h));draw=ImageDraw.Draw(canvas)
    for polygon in polygons:
        p=np.asarray(polygon,float)
        if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or len(p)>100 or not np.isfinite(p).all():raise ValueError('Invalid floor polygon.')
        draw.polygon([tuple(x) for x in p],fill=1)
    raw=np.load(job/'moge3.npz');depth=raw['depth'];valid=raw['mask']&np.isfinite(depth)&(depth>0)&np.array(canvas)
    xyz=backproject(np.where(valid,depth,0),np.array(scene['camera']['intrinsics_rgb_pixels']))*scene['normalization_scale']
    m=np.array(scene['camera']['camera_to_world']);xyz=xyz@m[:3,:3].T+m[:3,3]
    n,d,stats=plane_fit(xyz[valid]);scene['floor']=floor_record(n,d,stats,polygons,[w,h]);write(job/'scene.json',scene)
    return scene['floor']
