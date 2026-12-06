"""Empirical, metric-depth sensor augmentation; no torch/GPU dependency.

Profiles are fitted by calibrate_depth_sensors.py. Randomness is keyed by scene,
variant and frame, so workers, sharding and resuming cannot change observations.
GT stays immutable. Only observation depth is synthesized, in optical-axis Z.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.special import ndtr

REVISION = 1
DEPTH_BINS = [0, .75, 1.25, 2, 3, 4.5, 6, 10, 65.535]
ANGLE_BINS = [0, .35, .7, 1.001]
QUANTILES = np.unique(np.r_[.001, .005, .01, .025, np.linspace(.05, .95, 37), .975, .99, .995, .999])


def rng_for(*parts):
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def read_depth(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError(f'Expected uint16 millimeter PNG: {path}')
    return raw.astype(np.float32) * .001


def features(depth, intr, rays=None):
    """Depth/range bins, discontinuity band, and cosine of incidence.

    Invalid boundaries count as edges. Features use clean reference geometry,
    never the measured depth whose distribution we want to fit.
    """
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0).astype(np.float32)
    hi = cv2.dilate(z, np.ones((3, 3), np.uint8))
    lo = cv2.erode(np.where(valid, z, 1e6), np.ones((3, 3), np.uint8))
    edge = ((hi-lo) > np.maximum(.03, z*.02)) | (cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    if rays is None:
        yy, xx = np.indices(z.shape, dtype=np.float32)
        rays = np.stack(((xx-intr[0, 2])/intr[0, 0], (yy-intr[1, 2])/intr[1, 1], np.ones_like(z)), -1)
    points = rays*z[..., None]
    dy, dx = np.gradient(points, axis=(0, 1))
    normal = np.cross(dx, dy)
    denom = np.linalg.norm(normal, axis=-1)*np.linalg.norm(rays, axis=-1)
    cosine = np.abs((normal*rays).sum(-1))/np.maximum(denom, 1e-10)
    cosine = np.clip(cosine, 0, 1)
    db = np.clip(np.digitize(z, DEPTH_BINS)-1, 0, len(DEPTH_BINS)-2)
    ab = np.clip(np.digitize(cosine, ANGLE_BINS)-1, 0, len(ANGLE_BINS)-2)
    cell = (db*2+edge.astype(int))*3+ab
    return valid, edge, cosine, cell, points


def metrics(reference, observation, intr, mask=None):
    valid, edge, _, _, _ = features(reference, intr)
    if mask is not None:
        valid &= mask
    measured = np.isfinite(observation) & (observation > 0)
    both = valid & measured
    error = observation[both]-reference[both]
    def rate(a, b):
        return float(a.sum()/max(1, b.sum()))
    return dict(reference_pixels=int(valid.sum()), compared_pixels=int(both.sum()),
                missing_rate=rate(valid & ~measured, valid),
                edge_missing_rate=rate(valid & edge & ~measured, valid & edge),
                interior_missing_rate=rate(valid & ~edge & ~measured, valid & ~edge),
                signed_median_m=float(np.median(error)) if len(error) else None,
                absolute_error_quantiles_m=np.quantile(np.abs(error), [.5, .9, .95, .99]).tolist() if len(error) else [],
                outlier_5cm_rate=float(np.mean(np.abs(error) > .05)) if len(error) else None,
                outlier_20cm_rate=float(np.mean(np.abs(error) > .2)) if len(error) else None)


def image_field(shape, rng, sigma):
    """Unit-variance smooth Gaussian field (variance normalized analytically)."""
    noise = rng.standard_normal(shape).astype(np.float32)
    if sigma <= .25:
        return noise
    radius = max(1, int(np.ceil(3*sigma)))
    kernel = cv2.getGaussianKernel(2*radius+1, sigma).astype(np.float32)
    return cv2.sepFilter2D(noise, -1, kernel, kernel)/float((kernel**2).sum())


def world_field(points, rng, length):
    """Continuous stationary field, shared across views of the same surface.

    Random Fourier features avoid allocating a room-sized voxel grid. This is
    a prior for persistent material/systematic errors, not a fitted ARKit model.
    """
    directions = rng.normal(size=(24, 3)).astype(np.float32)/length
    phases = rng.uniform(0, 2*np.pi, 24).astype(np.float32)
    field = np.zeros(points.shape[:-1], np.float32)
    for direction, phase in zip(directions, phases):
        field += np.cos(np.einsum('...i,i->...', points, direction)+phase)
    return field*np.sqrt(2/24)


def augment_depth(depth, intr, c2w, profile, *, seed, scene, frame, variant=0,
                  severity=1., persistent_fraction=None, native_grid=True):
    """Return same-grid float32 optical Z and audit info; zero means unknown.

    Marginal signed residual and dropout tables are learned. A Gaussian copula
    introduces spatial and cross-view dependence without copying real scenes.
    D435 uses inverse-depth residuals (disparity divided by focal*baseline).
    ARKit uses additive residuals on its low angular-resolution depth grid.
    """
    if profile.get('model') == 'detail_loss_v3':
        from g3r.preparation.depth.detail_loss import augment_detail_loss
        return augment_detail_loss(depth,intr,c2w,profile,seed=seed,scene=scene,frame=frame,
            variant=variant,severity=severity,persistent_fraction=persistent_fraction,native_grid=native_grid)
    if profile.get('model') == 'bounded_surface_v2':
        from g3r.preparation.depth.surface_noise import augment_surface
        return augment_surface(depth,intr,c2w,profile,seed=seed,scene=scene,frame=frame,
                               variant=variant,severity=severity,persistent_fraction=persistent_fraction,native_grid=native_grid)
    persistent_fraction = .5 if persistent_fraction is None else persistent_fraction
    if severity < 0 or not 0 <= persistent_fraction <= 1:
        raise ValueError('severity >= 0 and persistent_fraction in [0,1] required')
    if profile['revision'] != REVISION:
        raise ValueError('Unsupported profile revision')
    depth = np.asarray(depth, np.float32)
    if depth.ndim != 2 or min(depth.shape) < 2:
        raise ValueError('Expected a 2D depth image of at least 2x2')
    original_valid = np.isfinite(depth) & (depth > 0)
    if severity == 0:
        return np.where(original_valid, depth, 0), dict(native_shape=list(depth.shape), severity=0)
    intr = np.asarray(intr, np.float32).copy()
    original_shape = depth.shape
    scale = min(1., profile['reference_focal_px']/float(intr[0, 0])) if native_grid else 1.
    size = (max(2, round(depth.shape[1]*scale)), max(2, round(depth.shape[0]*scale)))
    z = cv2.resize(np.where(original_valid, depth, 0), size, interpolation=cv2.INTER_NEAREST_EXACT)
    sx, sy = size[0]/depth.shape[1], size[1]/depth.shape[0]
    intr[0] *= sx; intr[1] *= sy
    intr[0, 2] += (sx-1)*.5; intr[1, 2] += (sy-1)*.5
    valid, edge, _, cell, points = features(z, intr)
    # Unsupported range is unknown: extrapolating a biased inverse-depth
    # residual toward its singularity can fabricate room-sized surfaces.
    range_supported = z <= profile.get('calibrated_max_reference_depth_m', 65.535)
    valid &= range_supported
    world = points @ np.asarray(c2w, np.float32)[:3, :3].T + np.asarray(c2w, np.float32)[:3, 3]
    key = (seed, scene, variant, profile['sensor'])
    rng = rng_for(*key, frame)
    sigma = profile['spatial_sigma_px']
    def copula(label, smoothing):
        length = profile.get('world_hole_correlation_m', profile['world_correlation_m']) if label == 'holes' else profile['world_correlation_m']
        shared = world_field(world, rng_for(*key, label), length)
        independent = image_field(z.shape, rng, smoothing)
        return ndtr(np.sqrt(persistent_fraction)*shared + np.sqrt(1-persistent_fraction)*independent)
    uniform = copula('error', sigma)
    hole_uniform = copula('holes', profile['hole_sigma_px'])
    residual = np.zeros_like(z)
    missing = np.zeros_like(valid)
    for index in np.unique(cell[valid]):
        mask = valid & (cell == index)
        table = profile['cells'][str(index)]
        residual[mask] = np.interp(uniform[mask], profile['quantiles'], table['residual_quantiles'])*severity
        probability = 1-(1-table['missing_rate'])**severity
        missing[mask] = hole_uniform[mask] < probability
    if profile['residual_space'] == 'inverse_m':
        inv = 1/np.maximum(z, 1e-6)+residual
        result = np.divide(1., inv, out=np.zeros_like(z), where=inv > 0)
    else:
        result = z+residual
    result[~valid | missing | ~np.isfinite(result) | (result <= 0) | (result > 65.535)] = 0
    # Preserve native footprint, avoid interpolating a fabricated foreground-
    # background surface. Real interpolation artifacts are in empirical tails.
    result = cv2.resize(result, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_NEAREST_EXACT)
    result[~original_valid] = 0
    result = np.rint(result*1000).clip(0, 65535).astype(np.uint16).astype(np.float32)*.001
    return result, dict(native_shape=list(z.shape), severity=severity, persistent_fraction=persistent_fraction,
                        valid_fraction=float((result > 0).mean()), edge_fraction=float(edge.mean()),
                        unsupported_range_fraction=float(((z > 0) & ~range_supported).mean()))


def load_profile(path):
    return json.loads(Path(path).read_text())
