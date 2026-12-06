"""Rigid post-reconstruction alignment and GT-referenced input visibility.

Coordinates and tolerances are metres; camera intrinsics use pixel boundaries.
This module never changes inference meshes, cameras, or prepared conditions.
"""
import gc
from pathlib import Path
import numpy as np
import trimesh
from .geometry import empty
from .metrics import surface


class InputVisibility:
    """Union of input frusta, truncated by the first full-GT surface.

    A point in front of GT remains eligible: this is NOT a near-GT distance
    filter. Occlusion depth tolerance is fixed, never tuned to a prediction.
    """
    def __init__(self, cameras, depths, tolerance_m=.01, device='cpu'):
        if not cameras or len(cameras) != len(depths):
            raise ValueError('Provide actual selected input cameras and full-scene GT depth maps')
        self.cameras, self.depths = cameras, depths
        self.tolerance = float(tolerance_m)
        if not 0 <= self.tolerance <= .05: raise ValueError('Visibility tolerance must be 0..0.05 m')
        self.device = device
        self.arrays = []
        for c, depth in zip(cameras, depths):
            h, w = depth.shape
            k = np.asarray(c['intrinsics_rgb_pixels'], np.float64).copy()
            k[0] *= w/c['width']; k[1] *= h/c['height']
            self.arrays.append((np.asarray(c['world_to_camera'], np.float64), k, depth))
        if device != 'cpu':
            import torch
            self.gpu = [(torch.tensor(e, dtype=torch.float32, device=device),
                         torch.tensor(k, dtype=torch.float32, device=device),
                         torch.tensor(d, dtype=torch.float32, device=device)) for e,k,d in self.arrays]

    def __call__(self, points):
        points = np.asarray(points)
        result = np.zeros(len(points), bool)
        if self.device == 'cpu':
            for e,k,d in self.arrays:
                ids = np.flatnonzero(~result)
                if not len(ids): break
                p = points[ids]@e[:3,:3].T + e[:3,3]
                z = p[:,2]; uv = p@k.T
                xy = np.floor(uv[:,:2]/np.where(z>0,z,1.)[:,None]).astype(np.int64)
                h,w = d.shape
                good = (z>0)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
                ii = np.flatnonzero(good); ref = d[xy[ii,1],xy[ii,0]]
                result[ids[ii]] |= (ref>0)&(z[ii] <= ref+self.tolerance)
            return result
        import torch
        with torch.inference_mode():
            for start in range(0,len(points),131072):
                p = torch.as_tensor(points[start:start+131072], dtype=torch.float32, device=self.device)
                seen = torch.zeros(len(p), dtype=torch.bool, device=self.device)
                # Avoid per-camera host sync; fixed batches give bounded GPU memory.
                for e,k,d in self.gpu:
                    q = p@e[:3,:3].T+e[:3,3]; z=q[:,2]; uv=q@k.T
                    xy=torch.floor(uv[:,:2]/torch.where(z>0,z,torch.ones_like(z))[:,None]).long();h,w=d.shape
                    good=(z>0)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
                    ref=d[xy[:,1].clamp(0,h-1),xy[:,0].clamp(0,w-1)]
                    seen |= good & (ref>0) & (z<=ref+self.tolerance)
                result[start:start+len(p)] = seen.cpu().numpy()
        return result

    def pixel_mask(self, depth, camera):
        h,w=depth.shape;k=np.asarray(camera['intrinsics_rgb_pixels'],float).copy()
        k[0]*=w/camera['width'];k[1]*=h/camera['height']
        y,x=np.where(np.isfinite(depth)&(depth>0));z=depth[y,x]
        rays=np.column_stack([x+.5,y+.5,np.ones(len(x))])@np.linalg.inv(k).T
        c=np.linalg.inv(camera['world_to_camera'])
        points=(rays*z[:,None])@c[:3,:3].T+c[:3,3]
        out=np.zeros(depth.shape,bool);out[y,x]=self(points)
        return out


def sample_visible(mesh, count, seed, visible, extra=None, max_proposals=None):
    """Uniform area rejection sampling; counts and exhaustion are explicit."""
    from g3r.evaluation.scanner import AreaSampler
    sampler=AreaSampler(mesh)
    if sampler.area<=0:return np.empty((0,3)),np.empty((0,3)),dict(proposed=0,accepted=0,returned=0,status='empty_mesh')
    rng=np.random.default_rng(seed); ps=[];ns=[];accepted=proposed=0
    limit=max_proposals or max(1000000,count*50)
    while accepted<count and proposed<limit:
        n=min(max(count-accepted,20000),200000,limit-proposed)
        ids=np.searchsorted(sampler.cdf,rng.random(n)*sampler.area,side='right')
        tri=mesh.vertices[mesh.faces[ids]];uv=rng.random((n,2));u=np.sqrt(uv[:,0])
        p=(tri*np.column_stack([1-u,u*(1-uv[:,1]),u*uv[:,1]])[:,:,None]).sum(1)
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30)
        good=visible(p)
        if extra is not None:good &= extra(p)
        ps.append(p[good]);ns.append(normal[good]);accepted+=int(good.sum());proposed+=n
        # Zero hits in a large deterministic probe is explicit, not a perfect score.
        if proposed>=200000 and accepted==0:break
    p=np.concatenate(ps)[:count];normal=np.concatenate(ns)[:count]
    return p,normal,dict(proposed=proposed,accepted=accepted,returned=len(p),
        status='complete' if len(p)==count else 'no_visible_samples_in_probe' if not len(p) else 'proposal_limit',
        acceptance=accepted/proposed,original_area_m2=sampler.area,seed=seed)


def rigid_icp(mesh, gt, visible, seed=19, samples=100000, voxel_m=.02,
              correspondence_m=.15, max_iterations=80):
    """Exactly one point-to-plane rigid registration_icp call per method/scene."""
    import open3d as o3d
    if not len(mesh.faces):return np.eye(4),dict(status='empty_prediction',icp_calls=0)
    p,pn=surface(mesh,samples,seed)
    g,gn,audit=sample_visible(gt,samples,seed+1,visible)
    if len(g)<32:raise ValueError('Too little visible GT for scene ICP')
    def cloud(x,n):
        q=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x));q.normals=o3d.utility.Vector3dVector(n)
        return q.voxel_down_sample(voxel_m)
    src,dst=cloud(p,pn),cloud(g,gn)
    reg=o3d.pipelines.registration
    before=reg.evaluate_registration(src,dst,correspondence_m,np.eye(4))
    fit=reg.registration_icp(src,dst,correspondence_m,np.eye(4),
        reg.TransformationEstimationPointToPlane(reg.TukeyLoss(correspondence_m)),
        reg.ICPConvergenceCriteria(max_iteration=max_iterations))
    t=np.asarray(fit.transformation)
    if not np.isfinite(t).all() or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-6) or fit.fitness<=0:
        raise ValueError('Rigid ICP failed; no alignment was accepted')
    return t,dict(status='complete',icp_calls=1,transformation=t.tolist(),scale=1.,
        voxel_m=voxel_m,maximum_correspondence_m=correspondence_m,max_iterations=max_iterations,
        estimator='point_to_plane_Tukey',source_samples=len(p),target_sampling=audit,
        before=dict(fitness=before.fitness,inlier_rmse_m=before.inlier_rmse),
        after=dict(fitness=fit.fitness,inlier_rmse_m=fit.inlier_rmse),
        translation_norm_m=float(np.linalg.norm(t[:3,3])),
        rotation_degrees=float(np.degrees(np.arccos(np.clip((np.trace(t[:3,:3])-1)/2,-1,1)))),
        applied_to='all scene components and separately generated objects; GT boxes and cameras stay fixed')


def visible_render_mesh(mesh, visible, max_edge_m=.02, boundary_m=.005):
    """Subdivide large faces before classification, refine mixed boundaries.

    Used ONLY to render through excluded foreground geometry. 3D scores use
    point-wise visibility on original triangles, never this approximate mesh.
    Final per-pixel visibility is tested again after rasterization.
    """
    if not len(mesh.faces):return empty(),dict(input_faces=0,output_faces=0)
    kept=[];splits=0
    for start in range(0,len(mesh.faces),20000):
        pending=np.asarray(mesh.vertices[mesh.faces[start:start+20000]])
        while len(pending):
            lengths=np.linalg.norm(pending[:,[1,2,0]]-pending[:,[0,1,2]],axis=-1)
            largest=lengths.max(1);large=largest>max_edge_m
            keep=np.zeros(len(pending),bool);split=large.copy()
            ids=np.flatnonzero(~large)
            if len(ids):
                t=pending[ids];points=np.concatenate([t,t.mean(1)[:,None]],axis=1)
                mask=visible(points.reshape(-1,3)).reshape(-1,4)
                all_in=mask.all(1);mixed=mask.any(1)&~all_in
                keep[ids]=all_in | (mixed&(largest[ids]<=boundary_m)&mask[:,3])
                split[ids]=mixed&(largest[ids]>boundary_m)
            if keep.any():kept.append(pending[keep])
            t=pending[split];edges=lengths[split].argmax(1)
            if not len(t):break
            rows=np.arange(len(t));a=edges;b=(edges+1)%3;c=(edges+2)%3;mid=(t[rows,a]+t[rows,b])/2
            pending=np.concatenate([np.stack([t[rows,a],mid,t[rows,c]],1),np.stack([mid,t[rows,b],t[rows,c]],1)])
            splits+=len(t)
    if not kept:return empty(),dict(input_faces=len(mesh.faces),output_faces=0,splits=splits)
    v=np.concatenate(kept).reshape(-1,3)
    result=trimesh.Trimesh(v,np.arange(len(v)).reshape(-1,3),process=False)
    return result,dict(input_faces=len(mesh.faces),output_faces=len(result.faces),splits=splits,
        preclassification_max_edge_m=max_edge_m,mixed_boundary_max_edge_m=boundary_m,
        purpose='2D rendering only; original-surface point masks determine 3D scores',caps_added=0)


def context_mask(cropped, full, tolerance_m=1e-4):
    """Reject crop-revealed surfaces hidden by geometry outside the GT box."""
    a,b=cropped['depth'],full['depth']
    return (a>0)&(b>0)&(np.abs(a-b)<=tolerance_m+1e-5*np.abs(b))


def masked_render(rendered, mask):
    return {k:np.where(mask if v.ndim==2 else mask[...,None],v,0) for k,v in rendered.items()}
