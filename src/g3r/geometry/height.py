from pathlib import Path
import copy,numpy as np
from g3r.inference.pipeline.common import read,write,sha
VERSION='g3r_centered_height_v1'
def physical(path):return Path(path)


def height_interval(bounds,placement):
    bounds=np.asarray(bounds,dtype=np.float64)
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all():raise ValueError('Invalid GT bounds')
    height=float(bounds[1,2]-bounds[0,2])
    if height<=0:raise ValueError('GT height must be positive')
    side=1.1*height
    if placement=='centered':bottom=float((bounds[0,2]+bounds[1,2]-side)/2)
    elif placement=='floor':bottom=float(bounds[0,2])
    else:raise ValueError(placement)
    return dict(gt_height_m=height,side_m=side,bottom_z=bottom,top_z=bottom+side,center_z=bottom+side/2,placement=placement)

def clip_depth_z(depth,intrinsics,world_to_camera,interval):
    """Boundary-coordinate intrinsics; preserve all retained optical-Z values."""
    depth=np.asarray(depth);k=np.asarray(intrinsics,np.float64)
    c2w=np.linalg.inv(np.asarray(world_to_camera,np.float64))
    v,u=np.indices(depth.shape,dtype=np.float64)
    ray_z=c2w[2,0]*(u+.5-k[0,2])/k[0,0]+c2w[2,1]*(v+.5-k[1,2])/k[1,1]+c2w[2,2]
    world_z=depth*ray_z+c2w[2,3]
    before=np.isfinite(depth)&(depth>0)
    keep=before&np.isfinite(world_z)&(world_z>=interval['bottom_z'])&(world_z<=interval['top_z'])
    result=depth.copy();result[~keep]=0
    return result,dict(valid_before=int(before.sum()),kept=int(keep.sum()),removed=int((before&~keep).sum()),
                       kept_world_z_min=float(world_z[keep].min()) if keep.any() else None,
                       kept_world_z_max=float(world_z[keep].max()) if keep.any() else None,
                       axes_filtered=['z'],unchanged_kept_depths=True)

def layout(source,destination,indices,bounds,placement):
    from g3r.preparation.chunk_layout import TsdfChunker
    from g3r.geometry.crops import native_chunk_box
    dest=Path(destination);mesh=dest/'tsdf_mesh.ply';fusion=read(dest/'fusion.json')
    assert fusion['fusion_indices']==indices and sha(mesh)==fusion['sha256']
    folder=dest/'chunks';folder.mkdir(parents=True,exist_ok=True)
    slab=height_interval(bounds,placement);chunker=TsdfChunker()
    points=chunker._get_clean_points(physical(mesh),folder)
    x0,x1,y0,y1,z0,z1,_=chunker.room_size
    centers=chunker._define_centers(x0,x1,y0,y1,slab['bottom_z'],slab['side_m'])
    centers=chunker._remove_empty_chunks(centers,slab['side_m'],points,folder,n=500)
    del points
    if not centers:raise ValueError('No supported chunks after Z filtering')
    chunker._get_transforms(centers,slab['side_m'],folder)
    chunks=read(folder/'chunk_transforms.json')['chunks']
    matrices=np.asarray([c['M_chunk_to_original'] for c in chunks])
    np.testing.assert_allclose(matrices[:,2,3],slab['center_z'],rtol=0,atol=1e-8)
    rel=np.asarray([c['relative_translation'] for c in chunks]);np.testing.assert_allclose(rel*16,np.round(rel*16),atol=1e-7)
    rows=[dict(kind='structure_chunk',component_id=f"{c['index']:03d}",box=native_chunk_box(c),
               bbox_to_world=c['M_chunk_to_original'],sample_id=f"{source['scene']}_chunk_{c['index']:03d}") for c in chunks]
    contract=dict(schema=VERSION,source_tsdf=str(mesh),source_tsdf_sha256=fusion['sha256'],fusion_indices=indices,
                  chunk_size_m=slab['side_m'],chunk_count=len(chunks),joint_generation=True,
                  height_override=slab,gt_bounds=np.asarray(bounds).tolist(),
                  bounds=[[x0,y0,z0],[x1,y1,z1]],xy_policy='native cleaned observed XY percentiles after Z-only depth filtering',
                  cleaning=dict(stat_nb_neighbors=20,stat_std_ratio=2.,radius_nb_points=10,radius_m=.1),
                  min_overlap_factor=4,min_padding_fraction=3.5/16,atomic_fraction=1/16,min_points_per_chunk=500,
                  raw_points=chunker.raw_count,clean_points=chunker.clean_count,implementation_sha256=sha(__file__))
    write(folder/'source_contract.json',contract)
    result=copy.deepcopy(source);result.update(rows=rows,source_tsdf=str(mesh),scene_bounds=contract['bounds'],
        floor_z=slab['bottom_z'],chunk_policy=contract,chunk_contract=str(folder/'source_contract.json'))
    write(dest/'source.json',result)
    return result
