"""Standalone extracted preparation helpers; historical CLI deliberately omitted."""
from __future__ import annotations
import numpy as np
import torch
import trimesh
import o_voxel
from g3r.modules.sparse import SparseTensor
UNIT_AABB=[[-.5,-.5,-.5],[.5,.5,.5]]


def mesh_to_o_voxel(mesh_local: trimesh.Trimesh, resolution: int):
    """Rasterize a local mesh into TRELLIS.2's flexible dual-grid O-Voxel.

    Returns the sparse dual-vertex tensor consumed by the shape encoder, its
    three edge-intersection bits, and a compact CPU archive.  Dual positions
    are stored as uint8 offsets within each voxel exactly as the released
    O-Voxel serialization does.
    """
    vertices = torch.from_numpy(np.asarray(mesh_local.vertices, dtype=np.float32))
    faces = torch.from_numpy(np.asarray(mesh_local.faces, dtype=np.int64))
    coords, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices,
        faces,
        grid_size=resolution,
        aabb=UNIT_AABB,
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )
    order = torch.argsort(o_voxel.serialize.encode_seq(coords))
    coords = coords[order]
    dual_vertices = dual_vertices[order]
    intersected = intersected[order]
    dual_local = torch.clamp(dual_vertices * resolution - coords, 0.0, 1.0)
    dual_u8 = (dual_local * 255.0).to(torch.uint8)
    intersected_u8 = (
        intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]
    ).to(torch.uint8)
    sparse_vertices = SparseTensor(
        feats=dual_u8.float() / 255.0,
        coords=torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1),
    )
    sparse_intersected = sparse_vertices.replace(
        torch.cat(
            [intersected_u8 % 2, intersected_u8 // 2 % 2, intersected_u8 // 4 % 2],
            dim=1,
        ).bool()
    )
    packed = {
        "grid_size": resolution,
        "voxel_indices": coords.cpu().to(torch.int32),
        "dual_vertices_uint8": dual_u8.cpu(),
        "intersected_uint8": intersected_u8.cpu(),
    }
    return sparse_vertices, sparse_intersected, packed

def occupancy_from_coords(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    """Rasterize sparse shape-SLat support coordinates into a dense occupancy.

    TRELLIS sparse coordinates are ``[batch,x,y,z]`` integer indices.  This
    helper discards feature values and marks every listed spatial coordinate as
    occupied in a float32 ``[1,1,R,R,R]`` tensor.  In the full-region inverse
    runner, ``R=64`` and this support is subsequently intersected with the
    precomputed scene-valid mask before SS encoding.
    """
    occupancy = torch.zeros(1, 1, resolution, resolution, resolution, dtype=torch.float32)
    xyz = coords[:, 1:].long().cpu()
    occupancy[0, 0, xyz[:, 0], xyz[:, 1], xyz[:, 2]] = 1.0
    return occupancy
