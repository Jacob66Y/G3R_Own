"""SS geometry/condition helpers without importing evaluation or DINO runners.

Arithmetic and ordering match the original dated inference scripts exactly.
"""
from pathlib import Path
import numpy as np
import torch
import trimesh

from .features import load
from g3r.pipelines.samplers import FlowEulerGuidanceIntervalSampler
from g3r.pipelines.samplers.multi_diff_orchestrator import MultiDiffusionOrchestrator
from g3r.geometry.occupancy import binary_occupancy_surface


def __getattr__(name):
    if name == 'FullSceneImagesTo3DPipeline':
        from g3r.pipelines.full_scene_images_to_3d import FullSceneImagesTo3DPipeline
        return FullSceneImagesTo3DPipeline
    raise AttributeError(name)


def positive(row):
    c=load(Path(row['preparation'])/'ss_condition.pt')
    from .common import config
    c=dict(c,bbox_tsdf=load(Path(row['preparation'])/f"spatial_condition_{config()['resolution']}.pt")['bbox_tsdf'])
    return dict(cond_2D=c['cond_2D'].cuda(),cond_3D=c['cond_3D'][None].float().cuda(),bbox_tsdf=c['bbox_tsdf'][None].cuda())


def relative(rows):
    m=np.asarray(rows[0]['bbox_to_world']);side=np.linalg.norm(m[:3,0])
    rel=[torch.tensor((np.asarray(r['bbox_to_world'])[:3,3]-m[:3,3])/side,device='cuda',dtype=torch.float32) for r in rows]
    assert all(torch.allclose(t*16,(t*16).round(),atol=1e-4) for t in rel)
    return rel


def surface(occ,row,path):
    v,f=binary_occupancy_surface(occ.numpy())
    v=trimesh.transform_points(v/64-.5,np.asarray(row['bbox_to_world']))
    trimesh.Trimesh(v,f,process=False).export(path)
    return len(f)


def merged_surface(rows,occ,rel,path):
    offsets=torch.stack([(r*64).round().long().cpu() for r in rel]);lo=offsets.min(0).values
    dims=(offsets.max(0).values-lo+64).tolist();canvas=torch.zeros(dims,dtype=torch.bool)
    for a,o in zip(occ,offsets-lo):
        x,y,z=o.tolist();canvas[x:x+64,y:y+64,z:z+64]|=a
    vertices,faces=binary_occupancy_surface(canvas.numpy())
    local=vertices/64+lo.numpy()/64-.5
    world=trimesh.transform_points(local,np.array(rows[0]['bbox_to_world']))
    trimesh.Trimesh(world,faces,process=False).export(path)


def overlaps_equal(occupancy,rel,res=64):
    offsets=[tuple((r*res).round().long().cpu().tolist()) for r in rel]
    for i,a in enumerate(offsets):
        for j,b in enumerate(offsets[:i]):
            low=[max(x,y) for x,y in zip(a,b)]
            high=[min(x+res,y+res) for x,y in zip(a,b)]
            if any(x>=y for x,y in zip(low,high)):continue
            sa=tuple(slice(x-o,y-o) for x,y,o in zip(low,high,a))
            sb=tuple(slice(x-o,y-o) for x,y,o in zip(low,high,b))
            if not torch.equal(occupancy[i][sa],occupancy[j][sb]):return False
    return True
