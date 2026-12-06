"""Localized loss of contours and sub-resolution foreground structure.

This is a training prior, not a calibrated reconstruction of ARKit internals.
Background capture is restricted to observed local depth support. It may exceed
the smooth-surface error bound, deliberately, only at selected detail pixels.
"""
import cv2
import numpy as np
from scipy.special import ndtr


def detail_candidates(z, settings):
    """Find narrow foreground protrusions and foreground-side depth edges.

    Grayscale closing fills narrow near-depth minima using surrounding far
    measurements. It leaves a flat plane and the interior of a wide object
    unchanged. No instance labels, scene sizes or asset identities are used.
    """
    valid=np.isfinite(z)&(z>0)
    z=np.where(valid,z,0).astype(np.float32)
    radius=int(settings['thin_radius_px']); er=int(settings['edge_radius_px'])
    if radius<1 or er<1: raise ValueError('Positive detail radii required')
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    edge_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*er+1,2*er+1))
    closed=cv2.morphologyEx(z,cv2.MORPH_CLOSE,kernel,borderType=cv2.BORDER_REPLICATE)
    far=cv2.dilate(z,edge_kernel,borderType=cv2.BORDER_REPLICATE)
    # Closing has a two-radius dependency. Never infer background across a
    # source hole or outside the image; original invalid pixels stay unknown.
    support_kernel=np.ones((4*radius+1,4*radius+1),np.uint8)
    support=cv2.erode(valid.astype(np.uint8),support_kernel,
                      borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    threshold=np.maximum(settings['min_step_m'],settings['relative_step']*z)
    thin=support&((closed-z)>threshold)
    adjacent_hi=cv2.dilate(z,np.ones((3,3),np.uint8))
    # Inverse depth is affine on a projected plane. Reject large first-order
    # gradients on grazing floors/walls: they are not object discontinuities.
    inverse=np.divide(1.,z,out=np.zeros_like(z),where=valid)
    dx2=cv2.filter2D(inverse,-1,np.array([[1.,-2.,1.]],np.float32))
    dy2=cv2.filter2D(inverse,-1,np.array([[1.],[-2.],[1.]],np.float32))
    curvature=np.maximum(np.abs(dx2),np.abs(dy2))*z*z
    step=valid&((adjacent_hi-z)>threshold)&(curvature>2*threshold)
    band=cv2.dilate(step.astype(np.uint8),edge_kernel)>0
    edge=support&band&((far-z)>threshold)&~thin
    target=np.where(thin,closed,far)
    return thin,edge,target,support


def augment_detail_loss(depth,intr,c2w,profile,*,seed,scene,frame,variant=0,
                        severity=1.,persistent_fraction=None,native_grid=True):
    from g3r.preparation.depth.surface_noise import augment_surface
    from g3r.preparation.depth.augmentation import image_field,rng_for,world_field
    if profile.get('revision')!=3: raise ValueError('Expected detail-loss revision 3')
    settings=profile['detail_loss']
    # Retain the exact v2.1 random realization on unaffected surfaces.
    base_profile=dict(profile,revision=2,model='bounded_surface_v2')
    result,audit=augment_surface(depth,intr,c2w,base_profile,seed=seed,scene=scene,
        frame=frame,variant=variant,severity=severity,persistent_fraction=persistent_fraction,
        native_grid=native_grid)
    audit=dict(audit,model='detail_loss_v3',surface_max_error_m=profile['max_error_m']*severity)
    audit.pop('max_error_m',None)
    if severity==0: return result,audit
    rho=float(settings['persistent_fraction'])
    if not 0<=rho<=1: raise ValueError('Detail persistence must be in [0,1]')
    for name in ['thin_probability','edge_probability','missing_fraction','mixed_fraction']:
        if not 0<=settings[name]<=1: raise ValueError('Invalid detail probability: '+name)
    if settings['missing_fraction']+settings['mixed_fraction']>1:
        raise ValueError('Detail action probabilities exceed one')
    clean=np.asarray(depth,np.float32);valid=np.isfinite(clean)&(clean>0)
    clean=np.where(valid,clean,0)
    h,w=clean.shape;intr=np.asarray(intr,np.float32).copy()
    scale=min(1.,settings['reference_focal_px']/float(intr[0,0]))
    nw,nh=max(2,round(w*scale)),max(2,round(h*scale))
    z=cv2.resize(clean,(nw,nh),interpolation=cv2.INTER_NEAREST_EXACT)
    sx,sy=nw/w,nh/h;intr[0]*=sx;intr[1]*=sy
    intr[0,2]+=(sx-1)*.5;intr[1,2]+=(sy-1)*.5
    thin,edge,target,_=detail_candidates(z,settings)
    yy,xx=np.indices(z.shape,dtype=np.float32)
    points=np.stack(((xx-intr[0,2])/intr[0,0]*z,
                     (yy-intr[1,2])/intr[1,1]*z,z),-1)
    pose=np.asarray(c2w,np.float32);world=points@pose[:3,:3].T+pose[:3,3]
    key=(seed,scene,variant,profile['sensor'],'detail_loss_v3')
    def field(label):
        shared=world_field(world,rng_for(*key,label),settings['world_correlation_m'])
        temporal=image_field(z.shape,rng_for(*key,label,frame),settings['image_sigma_px'])
        return ndtr(np.sqrt(rho)*shared+np.sqrt(1-rho)*temporal)
    probability=np.where(thin,settings['thin_probability'],settings['edge_probability'])
    probability=1-(1-probability)**severity
    chosen=(thin|edge)&(field('selection')<probability)
    action=field('action')
    missing=chosen&((action<settings['missing_fraction'])|
                    ((target-z)>settings['max_background_gap_m']))
    mixed=chosen&~missing&(action<settings['missing_fraction']+settings['mixed_fraction'])
    background=chosen&~missing&~mixed
    # Most failures observe the nearby background or become unknown. A small
    # mixed-pixel fraction produces localized intermediate-depth edge smears.
    alpha=.5+.4*field('mix_weight') if mixed.any() else np.zeros_like(z)
    corrupted=np.where(mixed,z+alpha*(target-z),target)
    def up(a): return cv2.resize(a.astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    target_full=up(target);corrupted_full=up(corrupted)
    threshold=np.maximum(settings['min_step_m'],settings['relative_step']*clean)
    eligible=valid&((target_full-clean)>threshold)
    hole=(up(missing)>0)&eligible
    replacement=(up(background|mixed)>0)&eligible
    # Quantization-grid mismatch can expose a larger gap than the native
    # candidate. Such samples become unknown rather than inventing far depth.
    too_far=replacement&((target_full-clean)>settings['max_background_gap_m'])
    hole|=too_far;replacement&=~too_far
    # Preserve the baseline local noise on the captured surface, bounded by
    # the existing surface model. Missing baseline samples use zero offset.
    offset=np.where(result>0,np.clip(result-clean,-profile['max_error_m']*severity,
                                    profile['max_error_m']*severity),0)
    result[replacement]=corrupted_full[replacement]+offset[replacement]
    result[hole|~valid]=0
    result=np.rint(np.clip(result,0,65.535)*1000).astype(np.uint16).astype(np.float32)*.001
    changed=hole|replacement
    surviving=(result>0)&valid
    untouched=surviving&~changed
    denom=max(1,int(valid.sum()))
    audit.update(detail_grid_shape=[nh,nw],detail_candidate_fraction=float(((up(thin|edge)>0)&valid).sum()/denom),
        detail_changed_fraction=float(changed.sum()/denom),detail_missing_fraction=float(hole.sum()/denom),
        detail_background_fraction=float((replacement&(up(background)>0)).sum()/denom),
        detail_mixed_fraction=float((replacement&(up(mixed)>0)).sum()/denom),
        detail_thin_changed_fraction=float((changed&(up(thin)>0)).sum()/denom),
        unchanged_surface_max_error_m=float(np.max(np.abs(result[untouched]-clean[untouched]))) if untouched.any() else 0.,
        realized_max_error_m=float(np.max(np.abs(result[surviving]-clean[surviving]))) if surviving.any() else 0.,
        valid_fraction=float((result>0).mean()),
        error_bound_scope='Surface cap applies outside changed detail pixels; background capture is limited to local support and max_background_gap_m plus surface noise.')
    return result,audit
