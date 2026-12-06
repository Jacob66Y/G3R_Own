"""OpenCV projection plus a legacy alignment helper unused by ICP extraction."""
import torch


def blender_camera_to_opencv(c2w):
    """Invert a validated affine camera without a noisy 4x4 homogeneous row.

    Some Torch/LAPACK versions introduce ~1e-7 in the last row of a generic
    FP32 4x4 inverse. Solve the affine block in FP64 and construct its last
    row exactly. Preserve the actual rotation block, rather than projecting
    it onto SO(3) or silently repairing non-affine input.
    """
    if c2w.shape != (4, 4):
        raise ValueError('Expected Blender camera 4x4')
    validate_cameras(c2w[None], torch.eye(3,device=c2w.device,dtype=c2w.dtype)[None])
    pose = c2w.double()
    rotation = torch.linalg.inv(pose[:3, :3])
    result = torch.eye(4, device=pose.device, dtype=pose.dtype)
    result[:3, :3] = rotation
    result[:3, 3] = -(rotation @ pose[:3, 3])
    result[1:3] *= -1  # Blender -> OpenCV camera axes; world frame unchanged.
    return result.to(c2w.dtype)


def homogeneous(extrinsics):
    if extrinsics.shape[-2:] == (4, 4):
        return extrinsics.clone()
    if extrinsics.shape[-2:] != (3, 4):
        raise ValueError('Expected 3x4 or 4x4 extrinsics')
    row = extrinsics.new_zeros((*extrinsics.shape[:-2], 1, 4))
    row[..., 0, 3] = 1
    return torch.cat((extrinsics, row), -2)


def validate_cameras(extrinsics, intrinsics):
    e, k = homogeneous(extrinsics).double(), intrinsics.double()
    if e.ndim != 3 or k.shape != (len(e), 3, 3) or len(e) == 0:
        raise ValueError('Invalid camera shapes')
    if not torch.isfinite(e).all() or not torch.isfinite(k).all():
        raise ValueError('Nonfinite cameras')
    r = e[:, :3, :3]
    if not torch.allclose(r @ r.transpose(-1, -2), torch.eye(3, device=r.device, dtype=r.dtype).expand_as(r), atol=2e-3, rtol=0):
        raise ValueError('Nonrigid world-to-camera rotation')
    if (torch.linalg.det(r) < .99).any() or (k[:, [0, 1], [0, 1]] <= 0).any():
        raise ValueError('Reflected camera or nonpositive focal length')
    if not torch.allclose(e[:, 3], e.new_tensor([0, 0, 0, 1]).expand(len(e), -1)):
        raise ValueError('Invalid homogeneous row')
    if not torch.allclose(k[:, 2], k.new_tensor([0, 0, 1]).expand(len(k), -1)):
        raise ValueError('Invalid intrinsics row')


def align_predicted(pred_w2c, reference_w2c):
    """One positive-scale Sim(3) from matched camera centres, preserving pose errors.

    Rank-two trajectories use Umeyama. Collinear trajectories use the closest
    proper rotation to the mean relative camera orientations to fix the gauge.
    Zero baseline has no observable scale and is rejected, never replaced by GT.
    """
    pred = torch.linalg.inv(homogeneous(pred_w2c).double())
    ref = torch.linalg.inv(homogeneous(reference_w2c).double())
    if pred.shape != ref.shape or len(pred) < 2 or not torch.isfinite(pred).all() or not torch.isfinite(ref).all():
        raise ValueError('Need at least two matched finite cameras for metric alignment')
    x, y = pred[:, :3, 3], ref[:, :3, 3]
    xc, yc = x - x.mean(0), y - y.mean(0)
    variance = xc.square().sum()
    if variance <= 1e-12 or yc.square().sum() <= 1e-12:
        raise ValueError('Degenerate camera baseline: metric scale is unobservable')
    singular = torch.linalg.svdvals(xc)
    rank = int((singular > singular[0] * 1e-6).sum())
    if rank >= 2:
        covariance = yc.T @ xc
        method = 'umeyama_camera_centres'
    else:
        covariance = (ref[:, :3, :3] @ pred[:, :3, :3].transpose(-1, -2)).mean(0)
        method = 'orientation_gauge_collinear_centres'
    u, _, vh = torch.linalg.svd(covariance)
    sign = torch.eye(3, dtype=torch.float64, device=pred.device)
    sign[2, 2] = torch.linalg.det(u @ vh)
    rotation = u @ sign @ vh
    scale = ((xc @ rotation.T) * yc).sum() / variance
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError('Invalid metric camera scale')
    translation = y.mean(0) - scale * (rotation @ x.mean(0))
    aligned = pred.clone()
    aligned[:, :3, :3] = rotation @ pred[:, :3, :3]
    aligned[:, :3, 3] = scale * (x @ rotation.T) + translation
    position_error = (aligned[:, :3, 3] - y).norm(dim=-1)
    relative = ref[:, :3, :3].transpose(-1, -2) @ aligned[:, :3, :3]
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    angle = torch.rad2deg(torch.acos(cosine))
    report = dict(method=method, scale=float(scale), rotation=rotation.tolist(), translation=translation.tolist(),
                  centre_rmse_m=float(position_error.square().mean().sqrt()), centre_max_m=float(position_error.max()),
                  rotation_median_deg=float(angle.median()), rotation_max_deg=float(angle.max()), baseline_rank=rank)
    return torch.linalg.inv(aligned).float(), report


def patch_projection(points_world, extrinsics, intrinsics, patch_hw=(32, 32)):
    """FP32 geometry; nearest patch centre bin, identical normalized-UV convention."""
    points, e, k = points_world.float(), extrinsics.float(), intrinsics.float()
    camera = torch.einsum('vij,pj->vpi', e[:, :3, :3], points) + e[:, None, :3, 3]
    z = camera[..., 2]
    uvz = torch.einsum('vij,vpj->vpi', k, camera / torch.where(z > 1e-6, z, torch.ones_like(z))[..., None])
    uv = uvz[..., :2]
    valid = (z > 1e-6) & torch.isfinite(uv).all(-1) & (uv >= 0).all(-1) & (uv < 1).all(-1)
    uv = torch.nan_to_num(uv, nan=0, posinf=0, neginf=0)
    h, w = patch_hw
    u = (uv[..., 0] * w).floor().long().clamp(0, w - 1)
    v = (uv[..., 1] * h).floor().long().clamp(0, h - 1)
    return v * w + u, valid
