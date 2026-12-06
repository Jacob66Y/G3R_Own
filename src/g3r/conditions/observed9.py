"""Standalone extracted preparation helpers; historical CLI deliberately omitted."""
from __future__ import annotations
import numpy as np
import torch
FEATURE_ORDER=("target_relative_x","target_relative_y","target_relative_z","target_perturbed_bbox_sdf_normalized","target_membership","nearest_other_perturbed_bbox_sdf_normalized","nearest_other_membership","projective_tsdf")


def box_arrays(box: dict, *, crop_cube: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return center, full size, and local-to-world rotation for an OBB."""
    if crop_cube:
        center = np.asarray(box["cube_center_xyz_m"], dtype=np.float64)
        size = np.full(3, float(box["cube_side_m"]), dtype=np.float64)
        rotation = np.asarray(box["cube_rotation_matrix_local_to_world"], dtype=np.float64)
    else:
        center = np.asarray(box["perturbed_center_xyz_m"], dtype=np.float64)
        size = np.asarray(box["perturbed_size_local_xyz_m"], dtype=np.float64)
        rotation = np.asarray(box["perturbed_rotation_matrix_local_to_world"], dtype=np.float64)
    if center.shape != (3,) or size.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("invalid OBB geometry")
    if np.any(size <= 0):
        raise ValueError("OBB side lengths must be positive")
    return center, size, rotation

def obb_intersects(crop_box: dict, object_box: dict, tolerance: float = 1e-8) -> bool:
    """Use the complete 15-axis separating-axis test for crop/OBB overlap."""
    ca, sa, aa = box_arrays(crop_box, crop_cube=True)
    cb, sb, ab = box_arrays(object_box, crop_cube=False)
    ha, hb = sa * 0.5, sb * 0.5
    rotation = aa.T @ ab
    abs_rotation = np.abs(rotation) + tolerance
    translation = aa.T @ (cb - ca)
    for i in range(3):
        if abs(translation[i]) > ha[i] + np.dot(hb, abs_rotation[i]):
            return False
    for j in range(3):
        if abs(np.dot(translation, rotation[:, j])) > hb[j] + np.dot(ha, abs_rotation[:, j]):
            return False
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            projected = abs(translation[i2] * rotation[i1, j] - translation[i1] * rotation[i2, j])
            radius_a = ha[i1] * abs_rotation[i2, j] + ha[i2] * abs_rotation[i1, j]
            radius_b = hb[j1] * abs_rotation[i, j2] + hb[j2] * abs_rotation[i, j1]
            if projected > radius_a + radius_b:
                return False
    return True

def same_target_box(source_box: dict, manifest_box: dict) -> bool:
    """Check that the target resolves to the identical deterministic box record."""
    if str(source_box["node_id"]) != str(manifest_box["node_id"]):
        return False
    fields = (
        "perturbed_center_xyz_m",
        "perturbed_size_local_xyz_m",
        "perturbed_rotation_matrix_local_to_world",
        "cube_center_xyz_m",
        "cube_side_m",
        "cube_rotation_matrix_local_to_world",
    )
    return all(
        np.allclose(np.asarray(source_box[key]), np.asarray(manifest_box[key]), rtol=0, atol=1e-7)
        for key in fields
    )

def perturbed_box_sdf_m(points_world: torch.Tensor, box: dict) -> torch.Tensor:
    """Evaluate the exact oriented-box signed distance in metres."""
    center = torch.as_tensor(box["perturbed_center_xyz_m"], dtype=torch.float32)
    size = torch.as_tensor(box["perturbed_size_local_xyz_m"], dtype=torch.float32)
    rotation = torch.as_tensor(box["perturbed_rotation_matrix_local_to_world"], dtype=torch.float32)
    local = (points_world.float().cpu() - center) @ rotation
    q = local.abs() - 0.5 * size
    return torch.linalg.vector_norm(torch.clamp_min(q, 0.0), dim=-1) + torch.clamp_max(q.amax(dim=-1), 0.0)

def build_bbox_features(
    archive: dict,
    scene_boxes: list[dict],
    normalized_grid: torch.Tensor,
    world: torch.Tensor,
    scene_valid: torch.Tensor,
    membership_tau: float,
) -> tuple[torch.Tensor, dict]:
    """Build the seven requested bbox channels without boundary or validity."""
    target = archive["provenance"]["bbox"]
    matches = [box for box in scene_boxes if str(box["node_id"]) == str(target["node_id"])]
    if len(matches) != 1 or not same_target_box(target, matches[0]):
        raise ValueError(f"target bbox mismatch for {archive['identity']['sample_id']}")
    others = [
        box for box in scene_boxes
        if str(box["node_id"]) != str(target["node_id"]) and obb_intersects(target, box)
    ]
    center, size, rotation = box_arrays(target, crop_cube=False)
    local = (world.double() - torch.from_numpy(center)) @ torch.from_numpy(rotation)
    relative = (local / torch.from_numpy(0.5 * size)).float()
    crop_side = float(target["cube_side_m"])
    target_sdf = perturbed_box_sdf_m(world, target) / crop_side
    target_membership = torch.sigmoid(-target_sdf / membership_tau)
    if others:
        other_sdf = torch.stack(
            [perturbed_box_sdf_m(world, box) / crop_side for box in others], dim=1
        ).amin(dim=1)
        other_membership = torch.sigmoid(-other_sdf / membership_tau)
    else:
        other_sdf = torch.ones_like(target_sdf)
        other_membership = torch.zeros_like(target_sdf)
    features = torch.cat(
        [
            relative,
            target_sdf[:, None],
            target_membership[:, None],
            other_sdf[:, None],
            other_membership[:, None],
        ],
        dim=1,
    )
    features[~scene_valid] = 0
    metadata = {
        "other_intersecting_box_count": len(others),
        "other_intersecting_boxes": [
            {
                "object_index": int(box["object_index"]),
                "node_id": str(box["node_id"]),
                "type": str(box.get("type", "unknown")),
            }
            for box in others
        ],
        "bbox_feature_order": list(FEATURE_ORDER[:-1]),
        "target_relative_coordinate": "R_target^T(x-c_target) divided by target perturbed half-size; box faces are +/-1",
        "bbox_distance_normalization": "signed distance in metres divided by final crop-cube side length",
        "no_other_box_policy": "d_nearest_other=1 and p_nearest_other=0; no explicit validity channel",
        "outside_room_policy": "all bbox channels set to zero",
    }
    return features, metadata

def bilinear_depth_torch(depth, u, v):
    """Sample BxHxW optical-Z maps at BxN image-boundary coordinates in FP32.

    Pixel i is centered at i+.5. Valid positive finite neighboring depths are
    bilinearly weighted and renormalized; a query without valid support returns
    zero. Outside-image queries return zero (never border extrapolation).
    Inside the outer half-pixel band, border replication matches depth resizing
    and the opt-in Triton fusion kernel. This does not filter depth discontinuities.
    """
    depth=depth.float();u=u.float();v=v.float()
    b,h,w=depth.shape
    inside=torch.isfinite(u)&torch.isfinite(v)&(u>=0)&(u<w)&(v>=0)&(v<h)
    x=torch.nan_to_num(u-.5,nan=0.,posinf=0.,neginf=0.).clamp(0,w-1)
    y=torch.nan_to_num(v-.5,nan=0.,posinf=0.,neginf=0.).clamp(0,h-1)
    x0=x.floor().long();y0=y.floor().long();dx=x-x0;dy=y-y0
    ids=torch.arange(b,device=depth.device)[:,None]
    total=torch.zeros_like(u);weight=torch.zeros_like(u)
    for ix,iy,wx,wy in ((0,0,1-dx,1-dy),(1,0,dx,1-dy),(0,1,1-dx,dy),(1,1,dx,dy)):
        z=depth[ids,(y0+iy).clamp_max(h-1),(x0+ix).clamp_max(w-1)]
        valid=torch.isfinite(z)&(z>0)
        a=wx*wy*valid.float()
        total+=torch.where(valid,z,torch.zeros_like(z))*a;weight+=a
    divisor=torch.where(weight>0,weight,torch.ones_like(weight))
    return torch.where(inside&(weight>0),total/divisor,torch.zeros_like(total))


@torch.no_grad()
def fuse_projective_tsdf(
    world: torch.Tensor,
    scene: dict,
    truncation_m: float,
    frame_batch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse normalized projective TSDF at arbitrary world-space query points.

    Legacy callers retain nearest-pixel projection; profiled callers explicitly
    set scene['sampling']='bilinear' to match the profiled fusion kernel.
    optical-axis Z depth, integration through all free space and only one
    truncation margin behind the measured surface, and uniform frame weight.
    """
    device = scene["depth"].device
    points = world.to(device)
    count = torch.zeros(len(points), dtype=torch.float32, device=device)
    total = torch.zeros_like(count)
    height, width = scene["shape"]
    for start in range(0, scene["frame_count"], frame_batch):
        end = min(scene["frame_count"], start + frame_batch)
        matrices = scene["world_to_camera"][start:end]
        rotation = matrices[:, :3, :3]
        translation = matrices[:, :3, 3]
        camera = torch.einsum("bij,nj->bni", rotation, points) + translation[:, None, :]
        z = camera[..., 2]
        safe_z = torch.where(z != 0, z, torch.ones_like(z))
        k = scene["intrinsics"][start:end]
        # K uses image-boundary coordinates: pixel centers are i+0.5.
        # Nearest pixel index is floor(u), NOT floor(u+0.5).
        u=k[:, None, 0] * camera[..., 0] / safe_z + k[:, None, 2]
        v=k[:, None, 1] * camera[..., 1] / safe_z + k[:, None, 3]
        px = torch.floor(u).long()
        py = torch.floor(v).long()
        visible = (z > 0) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        px_safe = px.clamp(0, width - 1)
        py_safe = py.clamp(0, height - 1)
        frame_ids = torch.arange(end - start, device=device)[:, None]
        if scene.get('sampling','nearest')=='bilinear':
            depth=bilinear_depth_torch(scene['depth'][start:end],u,v)
        elif scene.get('sampling','nearest')=='nearest':
            depth = scene["depth"][start:end][frame_ids, py_safe, px_safe]
        else:raise ValueError('Unsupported depth sampling policy')
        difference = depth - z
        contributes = visible & (depth > 0) & (difference >= -truncation_m)
        value = torch.minimum(torch.ones_like(difference), difference / truncation_m)
        weight = contributes.float()
        total += (value * weight).sum(dim=0)
        count += weight.sum(dim=0)
    tsdf = torch.where(count > 0, total / count.clamp_min(1), torch.zeros_like(total)).clamp(-1, 1)
    return tsdf.cpu(), count.cpu()
