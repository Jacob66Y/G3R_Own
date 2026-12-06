"""Conservative surface-error model for fusion, with an explicit metric bound.

This model separates local sensor variation from registered-dataset global
depth bias. It deliberately does not redistribute the latter as spatial noise.
All nonzero output pixels remain within the configured metric error bound of
the corresponding clean pixel, including native-grid resampling boundaries.
"""
import cv2
import numpy as np
from scipy.special import ndtr


def augment_surface(depth, intr, c2w, profile, *, seed, scene, frame, variant=0,
                    severity=1., persistent_fraction=None, native_grid=True):
    from g3r.preparation.depth.augmentation import features, image_field, rng_for, world_field
    if profile.get('revision') != 2: raise ValueError('Expected surface profile revision 2')
    if not np.isfinite(severity) or severity < 0:
        raise ValueError('Finite nonnegative severity required')
    rho = profile['persistent_fraction'] if persistent_fraction is None else persistent_fraction
    if not np.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError('persistent_fraction must be in [0,1]')
    clean = np.asarray(depth, np.float32)
    if clean.ndim != 2 or min(clean.shape) < 2: raise ValueError('Expected 2D depth')
    source_valid = np.isfinite(clean) & (clean > 0)
    clean = np.where(source_valid, clean, 0)
    if severity == 0: return clean.copy(), dict(model='bounded_surface_v2', severity=0)
    intr = np.asarray(intr, np.float32).copy()
    c2w = np.asarray(c2w, np.float32)
    if intr.shape != (3,3) or c2w.shape != (4,4) or not np.isfinite(intr).all() or not np.isfinite(c2w).all():
        raise ValueError('Finite 3x3 intrinsics and 4x4 pose required')
    if min(intr[0,0], intr[1,1]) <= 0: raise ValueError('Focal length must be positive')
    h,w=clean.shape
    scale=min(1.,profile['reference_focal_px']/float(intr[0,0])) if native_grid else 1.
    nw,nh=max(2,round(w*scale)),max(2,round(h*scale))
    z=cv2.resize(clean,(nw,nh),interpolation=cv2.INTER_NEAREST_EXACT)
    sx,sy=nw/w,nh/h
    intr[0]*=sx;intr[1]*=sy
    intr[0,2]+=(sx-1)*.5;intr[1,2]+=(sy-1)*.5
    valid,edge,cosine,_,points=features(z,intr)
    world=points@c2w[:3,:3].T+c2w[:3,3]
    key=(seed,scene,variant,profile['sensor'],'surface_v2')
    rng=rng_for(*key,frame)
    shared=world_field(world,rng_for(*key,'surface'),profile['world_correlation_m'])
    temporal=image_field(z.shape,rng,profile['spatial_sigma_px'])
    field=np.sqrt(rho)*shared+np.sqrt(1-rho)*temporal
    # Bound a few extreme random-field samples before the nonlinear stereo map.
    field=np.clip(field,-2.5,2.5)
    range_z=np.minimum(z,profile['noise_growth_limit_m'])
    sigma=profile['sigma_constant_m']+profile['sigma_quadratic_m']*range_z**2
    proposed=field*sigma*severity
    if profile['sensor']=='d435':
        inverse=1/np.maximum(z,1e-6)-proposed/np.maximum(z*z,1e-6)
        measured=np.divide(1.,inverse,out=z.copy(),where=inverse>0)
    else:
        measured=z+proposed
    srng=rng_for(*key,'bias')
    bias=profile['bias_m']+float(srng.uniform(-1,1))*profile['scene_bias_jitter_m']
    measured+=bias*severity
    # Bounded boundary mixing retains rounding/bleeding without allocating
    # arbitrary meter-scale residuals to entire planes or furniture surfaces.
    weights=valid.astype(np.float32)
    smoothed=cv2.GaussianBlur(z,(3,3),.7)/np.maximum(cv2.GaussianBlur(weights,(3,3),.7),1e-6)
    edge_delta=np.clip(smoothed-z,-profile['edge_max_error_m'],profile['edge_max_error_m'])
    measured+=edge.astype(np.float32)*edge_delta*profile['edge_mix']*severity
    cap=profile['max_error_m']*severity
    measured=z+np.clip(measured-z,-cap,cap)
    # Modest, primarily view-dependent missing data; not a permanently damaged
    # 20% of every synthetic surface. No historical dataset bias is injected.
    hole_field=image_field(z.shape,rng,profile['hole_sigma_px'])
    p=(profile['dropout_probability']+profile['edge_dropout_probability']*edge+
       profile['grazing_dropout_probability']*(1-cosine)**2)
    p=1-(1-np.clip(p,0,.9))**severity
    holes=ndtr(hole_field)<p
    measured[~valid | holes | (measured<=0)]=0
    result=cv2.resize(measured,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    # Native pixels straddling a foreground/background edge must not become
    # a fabricated intermediate surface or an expanded object silhouette.
    mismatch=source_valid & (result>0) & (np.abs(result-clean)>cap)
    result[mismatch | ~source_valid]=0
    result=np.rint(np.clip(result,0,65.535)*1000).astype(np.uint16).astype(np.float32)*.001
    return result,dict(model='bounded_surface_v2',native_shape=[nh,nw],severity=severity,
                      persistent_fraction=rho,max_error_m=cap,
                      native_boundary_rejection_fraction=float(mismatch.mean()),
                      valid_fraction=float((result>0).mean()),
                      realized_max_error_m=float(np.max(np.abs(result[result>0]-clean[result>0]))) if np.any(result>0) else 0.,
                      scene_bias_m=bias*severity)
