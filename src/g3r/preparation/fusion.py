from pathlib import Path
import os,numpy as np
from g3r.inference.pipeline.common import read,write,sha,depth


def fuse(records,indices,out):
    import cv2,open3d as o3d
    from PIL import Image
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.005,sdf_trunc=.025,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=1)
    import time
    start=time.time()
    for number,i in enumerate(indices):
        r=records[i];d=depth(r);h,w=d.shape;k=np.asarray(r['intrinsics_depth_pixels'])
        rgb=cv2.resize(np.asarray(Image.open(r['rgb']).convert('RGB')),(w,h),interpolation=cv2.INTER_AREA)
        pair=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),o3d.geometry.Image(np.ascontiguousarray(d)),depth_scale=1.,depth_trunc=20.,convert_rgb_to_intensity=False)
        volume.integrate(pair,o3d.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2]-.5,k[1,2]-.5),np.asarray(r['world_to_camera']))
        if number%8==0 or number+1==len(indices):
            write(out/'fusion_progress.json',dict(stage='integrate',backend='legacy_cpu',frame=number+1,total=len(indices),index=i,elapsed_seconds=time.time()-start,updated_unix=time.time()))
    write(out/'fusion_progress.json',dict(stage='extract_mesh',backend='legacy_cpu',frames=len(indices),updated_unix=time.time()))
    mesh=volume.extract_triangle_mesh()
    if not len(mesh.triangles):raise ValueError('Empty TSDF')
    mesh.compute_vertex_normals();assert o3d.io.write_triangle_mesh(str(out/'tsdf_mesh.ply'),mesh)
    write(out/'fusion_progress.json',dict(stage='complete',backend='legacy_cpu',seconds=time.time()-start,updated_unix=time.time()))
    return dict(complete=True,source='vggt_omega',fusion_indices=indices,voxel_m=.005,sdf_trunc=.025,faces=len(mesh.triangles),sha256=sha(out/'tsdf_mesh.ply'),backend='legacy_cpu',seconds=time.time()-start)
