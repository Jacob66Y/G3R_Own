"""Appendix B geometry and pooled image statistics; all distances in metres."""
import numpy as np
from scipy.spatial import cKDTree


def surface(mesh, count=200000, seed=19):
    if not len(mesh.faces) or mesh.area <= 0:
        return np.empty((0, 3)), np.empty((0, 3))
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(mesh.faces), count, p=mesh.area_faces / mesh.area)
    uv = rng.random((count, 2)); u = np.sqrt(uv[:, 0])
    weights = np.stack([1-u, u*(1-uv[:, 1]), u*uv[:, 1]], -1)
    return (mesh.triangles[ids] * weights[:, :, None]).sum(1), mesh.face_normals[ids]


def geometry(pred, gt, count=200000, seed=19):
    # Independent deterministic samples, even for identical input meshes.
    p, pn = surface(pred, count, seed); g, gn = surface(gt, count, seed+1)
    if not len(g):
        raise ValueError('GT target has no surface; cannot evaluate it')
    if not len(p):
        return dict(cd_m=None, cd_status='infinite_empty_prediction', precision_10cm=0.,
                    recall_10cm=0., fscore_10cm_paper_mean=0., f1_10cm=0.,
                    normal_consistency_20cm=0., prediction_samples=0, gt_samples=len(g))
    a, ai = cKDTree(g).query(p, workers=4)
    b, bi = cKDTree(p).query(g, workers=4)
    precision, recall = float((a <= .1).mean()), float((b <= .1).mean())
    nc = .5 * ((np.abs((pn*gn[ai]).sum(1))*(a <= .2)).mean() +
               (np.abs((gn*pn[bi]).sum(1))*(b <= .2)).mean())
    return dict(cd_m=float(.5*(a.mean()+b.mean())), cd_status='finite',
                precision_10cm=precision, recall_10cm=recall,
                fscore_10cm_paper_mean=.5*(precision+recall),
                f1_10cm=2*precision*recall/(precision+recall) if precision+recall else 0.,
                normal_consistency_20cm=float(np.clip(nc, 0, 1)),
                prediction_samples=len(p), gt_samples=len(g))


def image_sums(pred, gt, valid_gt=None):
    pd, gd = pred['depth'], gt['depth']
    mask = np.isfinite(gd) & (gd > 0)
    if valid_gt is not None:
        mask &= valid_gt
    hit = mask & np.isfinite(pd) & (pd > 0)
    error = pd[hit].astype(np.float64)-gd[hit]
    pn, gn = pred['normal'][hit].astype(np.float64), gt['normal'][hit].astype(np.float64)
    normal_valid = (np.linalg.norm(pn, axis=1) > .5) & (np.linalg.norm(gn, axis=1) > .5)
    pn, gn = pn[normal_valid], gn[normal_valid]
    pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-12)
    gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12)
    angle = np.degrees(np.arccos(np.clip((pn*gn).sum(1), -1, 1)))
    return dict(gt_pixels=int(mask.sum()), hit_pixels=int(hit.sum()),
                absolute_sum=float(np.abs(error).sum()), squared_sum=float((error**2).sum()),
                absrel_sum=float((np.abs(error)/gd[hit]).sum()),
                sqrel_sum=float((error**2/gd[hit]).sum()),
                normal_pixels=len(angle), normal_degrees_sum=float(angle.sum()))


def pooled(sums):
    keys = ['gt_pixels', 'hit_pixels', 'absolute_sum', 'squared_sum', 'absrel_sum',
            'sqrel_sum', 'normal_pixels', 'normal_degrees_sum']
    s = {k: sum(x[k] for x in sums) for k in keys}
    n, ng, nn = s['hit_pixels'], s['gt_pixels'], s['normal_pixels']
    return dict(depth_mae_m=s['absolute_sum']/n if n else None,
                depth_rmse_m=float(np.sqrt(s['squared_sum']/n)) if n else None,
                depth_absrel=s['absrel_sum']/n if n else None,
                depth_sqrel_m=s['sqrel_sum']/n if n else None,
                normal_error_deg=s['normal_degrees_sum']/nn if nn else None,
                completeness=n/ng if ng else None, **s)


def modality_images(pred, gt, mask, depth_range):
    """Shared fixed depth range, RGB grayscale depth, view normals mapped [-1,1]→[0,1].

    Appendix B does not specify the depth visualization. Never normalize each
    prediction independently: that would hide scale errors. Empty pixels are black.
    """
    lo, hi = depth_range
    pairs = {}
    for key in ('depth', 'normal'):
        images = []
        for result in (pred, gt):
            hit = mask & (result['depth'] > 0)
            x = (np.repeat(np.clip((result['depth']-lo)/(hi-lo), 0, 1)[..., None], 3, -1)
                 if key == 'depth' else (result['normal']+1)/2)
            images.append(np.rint(np.where(hit[..., None], x, 0)*255).clip(0, 255).astype(np.uint8))
        pairs[key] = images
    return pairs
