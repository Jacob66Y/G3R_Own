import numpy as np
import trimesh
from scipy.spatial import cKDTree

class AreaSampler:
    def __init__(self, mesh):
        self.mesh = mesh
        self.cdf = np.empty(len(mesh.faces), np.float64)
        for start in range(0,len(mesh.faces),100000):
            t = mesh.vertices[mesh.faces[start:start+100000]]
            self.cdf[start:start+len(t)] = np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
        np.cumsum(self.cdf, out=self.cdf)
        self.area = float(self.cdf[-1]) if len(self.cdf) else 0.

    def sample(self, count, seed, envelope=None):
        if self.area <= 0:
            return np.empty((0,3)), np.empty((0,3)), dict(proposed=0, accepted=0)
        rng = np.random.default_rng(seed)
        points, normals = [], []
        accepted = proposed = 0
        if envelope:
            with np.load(envelope) as d:
                mask, origin, voxel = d['mask'], d['origin'], float(d['voxel_m'])
            shape = np.array(mask.shape)
        while accepted < count:
            n = max(10000, min(500000, (count-accepted)*2 if envelope else count-accepted))
            ids = np.searchsorted(self.cdf, rng.random(n)*self.area, side='right')
            tri = self.mesh.vertices[self.mesh.faces[ids]]
            uv = rng.random((n,2)); u = np.sqrt(uv[:,0])
            w = np.column_stack([1-u,u*(1-uv[:,1]),u*uv[:,1]])
            p = (tri*w[:,:,None]).sum(1)
            normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30)
            if envelope:
                cells = np.floor((p-origin)/voxel).astype(np.int64)
                keep = ((cells>=0)&(cells<shape)).all(1)
                good = np.flatnonzero(keep)
                keep[good] &= mask[tuple(cells[good].T)]
                p, normal = p[keep], normal[keep]
            points.append(p); normals.append(normal)
            accepted += len(p); proposed += n
            if proposed > 20_000_000 and accepted < count:
                raise RuntimeError('Insufficient envelope acceptance; do not report an empty/perfect result')
        return np.concatenate(points)[:count], np.concatenate(normals)[:count], dict(
            proposed=proposed, accepted=accepted, returned=count,
            acceptance=accepted/proposed, original_surface_area_m2=self.area,
            envelope_sampling='uniform area conditioned on occupied voxel support' if envelope else None)

def geometry_scores(p,pn,g,gn):
    if not len(p):
        return dict(cd_m=None,cd_status='infinite_empty_prediction',precision_10cm=0.,recall_10cm=0.,
                    f1_10cm=0.,fscore_10cm_paper_mean=0.,normal_consistency_20cm=0.)
    a,ai = cKDTree(g).query(p,workers=4); b,bi = cKDTree(p).query(g,workers=4)
    precision,recall = float((a<=.1).mean()),float((b<=.1).mean())
    nc = .5*(np.mean(np.abs((pn*gn[ai]).sum(1))*(a<=.2))+
              np.mean(np.abs((gn*pn[bi]).sum(1))*(b<=.2)))
    return dict(cd_m=float(.5*(a.mean()+b.mean())),cd_status='finite',precision_10cm=precision,
                recall_10cm=recall,f1_10cm=2*precision*recall/(precision+recall) if precision+recall else 0.,
                fscore_10cm_paper_mean=.5*(precision+recall),normal_consistency_20cm=float(np.clip(nc,0,1)),
                prediction_samples=len(p),gt_samples=len(g))
