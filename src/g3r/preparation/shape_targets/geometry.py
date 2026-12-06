"""Geometry-only v7 preparation; no CUDA imports or legacy dataset dependencies.

Boxes are column-vector local-to-world transforms; row-vector points therefore
use (p-c) @ R. Clipping is performed in a [-.5,.5]^3 crop. It cuts triangles,
not vertices, and never invents caps on crop faces.
"""
from __future__ import annotations
import hashlib
import itertools
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

CHUNK_RETENTION_POLICY = 'uniform_count_0_to_floor_30pct_min3_v1'


def rng_for(seed, *identity):
    """Stable random stream independent of traversal order, shards and Python hash."""
    key = ':'.join(map(str, (seed,) + identity))
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little'))


def corners(center, rotation, size):
    """Return all eight OBB corners in world metres (ordering is not an edge list)."""
    return np.asarray(list(itertools.product((-.5, .5), repeat=3))) * np.asarray(size) @ np.asarray(rotation).T + center


def crop_matrix(box):
    """Map the normalized crop cube to world; do not normalize by the GT bbox."""
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(box['cube_rotation_matrix_local_to_world']) * box['cube_side_m']
    matrix[:3, 3] = box['cube_center_xyz_m']
    return matrix


def object_world_mesh(root, scene, entry):
    """Place the supplied bottom-aligned, metrically scaled SAGE asset in the room.

    Match SAGE's placement: Euler XYZ degrees and position only. Do not fit or
    rescale the asset to its annotation bbox, and do not clip it before coverage.
    """
    path = Path(root) / 'rooms_raw' / scene / 'objects' / (entry['source_id'] + '.ply')
    mesh = trimesh.load(path, force='mesh', process=False)
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', [entry.get('rotation', {}).get(k, 0) for k in 'xyz'], degrees=True).as_matrix()
    matrix[:3, 3] = [entry['position'][k] for k in 'xyz']
    mesh.apply_transform(matrix)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f'Invalid GT asset: {path}')
    return mesh


def object_box(scene, index, entry, vertices_world, seed=20260910):
    """Keep old detector perturbation, then compute coverage analytically.

    With fixed perturbed center c and axes R, a cube covering points P needs
    L_cover=2*max(abs((P-c)@R)). We also cover the annotated GT box corners and
    keep at least max(perturbed side lengths). Finally L=U[1,1.5]*L_cover.
    A separate RNG stream chooses this margin; detector perturbations retain
    their previous values. Only the crop grows, not the target condition OBB.
    """
    node = entry['id']
    size = np.array([entry['dimensions'][k] for k in ('width', 'length', 'height')], dtype=float)
    if np.any(size <= 0):
        raise ValueError(f'Nonpositive dimensions: {node}')
    euler = [entry.get('rotation', {}).get(k, 0) for k in 'xyz']
    rotation = Rotation.from_euler('xyz', euler, degrees=True).as_matrix()
    center = np.array([entry['position'][k] for k in 'xyz']) + rotation @ np.array([0, 0, size[2]/2])
    rng = rng_for(seed, scene, node)
    scale = rng.uniform(.9, 1.1, 3)
    yaw = rng.uniform(-20, 20)
    delta = rng.uniform(-.1*size.min(), .1*size.min(), 3)
    pert_r = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ rotation
    pert_c, pert_size = center + delta, size * scale
    gt_corners = corners(center, rotation, size)
    mesh_cover = 2 * np.abs((np.asarray(vertices_world) - pert_c) @ pert_r).max()
    annotation_cover = 2 * np.abs((gt_corners - pert_c) @ pert_r).max()
    required = max(float(mesh_cover), float(annotation_cover), float(pert_size.max()))
    factor = float(rng_for(seed, scene, node, 'coverage_margin_v7').uniform(1., 1.5))
    side = required * factor
    return dict(object_index=index, node_id=node, type=entry.get('type', 'unknown'), source_id=entry['source_id'],
        gt_center_xyz_m=center.tolist(), gt_size_local_xyz_m=size.tolist(), gt_euler_xyz_degrees=euler,
        gt_box_corners_xyz_m=gt_corners.tolist(), scale_xyz=scale.tolist(),
        rotation_delta_world_z_degrees=float(yaw), translation_world_xyz_m=delta.tolist(),
        translation_limit_each_world_axis_m=float(.1*size.min()),
        perturbed_center_xyz_m=pert_c.tolist(), perturbed_size_local_xyz_m=pert_size.tolist(),
        perturbed_rotation_matrix_local_to_world=pert_r.tolist(),
        cube_center_xyz_m=pert_c.tolist(), cube_side_m=side,
        cube_rotation_matrix_local_to_world=pert_r.tolist(), cube_corners_xyz_m=corners(pert_c, pert_r, [side]*3).tolist(),
        coverage=dict(policy='analytic_actual_GT_vertices_and_annotation_then_uniform_1_to_1p5',
            minimum_cover_side_m=required, actual_mesh_required_side_m=float(mesh_cover),
            annotation_required_side_m=float(annotation_cover), random_region_scale=factor,
            actual_mesh_max_abs_normalized=float(mesh_cover/(2*side)), covers_entire_object=bool(mesh_cover<=side+1e-10)))


def native_chunk_box(chunk):
    """Positive condition and crop are exactly the unexpanded native chunk."""
    matrix = np.asarray(chunk['M_chunk_to_original'])
    scales = np.linalg.norm(matrix[:3, :3], axis=0)
    rotation = matrix[:3, :3] / scales
    if not np.allclose(scales, scales[0]) or not np.allclose(rotation.T@rotation, np.eye(3)):
        raise ValueError('Native chunk must be an isotropically scaled rotation')
    c, side = matrix[:3, 3].tolist(), float(scales[0])
    return dict(node_id=f"native_chunk_{chunk['index']:04d}", object_index=chunk['index'], type='scene_chunk',
        perturbed_center_xyz_m=c, perturbed_size_local_xyz_m=[side]*3,
        perturbed_rotation_matrix_local_to_world=rotation.tolist(), cube_center_xyz_m=c, cube_side_m=side,
        cube_rotation_matrix_local_to_world=rotation.tolist(), cube_corners_xyz_m=corners(c, rotation, [side]*3).tolist(),
        positive_box_policy='exact native GenRecon chunk; scale=1; no perturbation')


def retained_objects(scene, chunk_index, intersecting_ids, seed=20260921):
    """Sample K uniformly from 0..floor(0.30*N); keep none for N<3.

    N counts GT objects with actual triangle surface intersecting this chunk,
    not loose detector boxes. Returned IDs must appear in target geometry and
    must NOT appear among negative conditions, including partially cut objects.
    Integer flooring guarantees the realized fraction never exceeds 30%; N=3
    also retains zero because one object would exceed the cap. There is no
    five-object cap. Count and subset are reproducible per scene/chunk/seed.
    """
    ids = sorted(set(map(str, intersecting_ids)))
    maximum = 3*len(ids)//10 if len(ids)>=3 else 0
    rng = rng_for(seed, scene, chunk_index, CHUNK_RETENTION_POLICY)
    k = int(rng.integers(maximum+1))
    return sorted(rng.choice(ids, k, replace=False).tolist()) if k else []


def clip_polygon(polygon, axis, bound, sign):
    """Clip packed [XYZ,RGBA] vertices against one halfspace, interpolating color."""
    if not len(polygon):
        return []
    out, previous = [], polygon[-1]
    was_inside = sign*(previous[axis]-bound) >= 0
    for current in polygon:
        inside = sign*(current[axis]-bound) >= 0
        if inside != was_inside:
            t = (bound-previous[axis])/(current[axis]-previous[axis])
            intersection = previous + t*(current-previous)
            intersection[axis] = bound
            out.append(intersection)
        if inside:
            out.append(current)
        previous, was_inside = current, inside
    return out


class MeshSource:
    """Read standard PLY lazily where possible; bound room-crop working memory.

    PLY scalar vertex fields and fixed triangle index lists can be memory mapped.
    Other supported meshes use trimesh as a fallback. Face batching avoids an
    all-scene transformed-vertex buffer for every crop; retained faces alone are
    materialized. Color is kept, and normals are recomputed after clipping.
    """
    def __init__(self, source):
        self.mesh = None
        if isinstance(source, (str, Path)) and Path(source).suffix.lower() == '.ply':
            from plyfile import PlyData
            # Both names are used by the two existing TSDF exporters.
            with Path(source).open('rb') as stream:
                header = b''
                while not header.endswith(b'end_header\n'):
                    line = stream.readline()
                    if not line or len(header)>65536:
                        raise ValueError('Invalid PLY header')
                    header += line
            key = 'vertex_indices' if b'vertex_indices' in header else 'vertex_index'
            ply = PlyData.read(str(source), mmap='r', known_list_len={'face':{key:3}})
            self.vertices = ply['vertex'].data
            self.faces = ply['face'].data[key]
            self.packed = True
        else:
            self.mesh = source if isinstance(source, trimesh.Trimesh) else trimesh.load(source, force='mesh', process=False)
            self.vertices, self.faces, self.packed = self.mesh.vertices, self.mesh.faces, False

    def block(self, start, stop):
        """Gather one triangle batch in world coordinates and attached RGBA."""
        return self._gather(self.faces[start:stop])

    def prepare_witness_probes(self, count=8192):
        """Cache a small deterministic surface sample for positive-only proofs.

        A failed probe never rejects a crop: input_surface_witness then scans
        the source and, if necessary, runs the original clipping algorithm.
        """
        ids=np.linspace(0,len(self.faces)-1,min(count,len(self.faces)),dtype=np.int64)
        world,colors=self._gather(self.faces[ids])
        self.witness_probes=(ids,world,colors)

    def _gather(self, indices):
        indices = np.asarray(indices)
        if indices.dtype == object:
            indices = np.stack(indices)
        if self.packed:
            v = self.vertices[indices]
            xyz = np.stack([v[k] for k in ('x','y','z')], -1).astype(np.float64)
            if all(k in v.dtype.names for k in ('red','green','blue')):
                rgb = np.stack([v[k] for k in ('red','green','blue')], -1)
            else:
                rgb = np.full(xyz.shape, 180, dtype=np.uint8)
            colors = np.concatenate([rgb, np.full((*rgb.shape[:-1],1),255)], -1)
        else:
            xyz = self.vertices[indices]
            colors = np.asarray(self.mesh.visual.vertex_colors)[indices]
        return xyz, colors


def input_surface_witness(source, matrix, batch=100_000):
    """Prove the original crop is nonempty without materializing the full crop.

    Only robust, fully interior triangles take the shortcut. Their minimum
    altitude is far above both the 1e-10 vertex-welding precision and the
    1e-12 degeneracy threshold of clip_mesh. Boundary-only and near-degenerate
    cases use the original full clipping algorithm, including vertex welding.
    The returned triangle is an acceptance witness, never an encoder input.
    """
    source = source if isinstance(source, MeshSource) else MeshSource(source)
    inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    def prove(world,colors,face_ids,examined):
        tri = world @ inverse[:3,:3].T + inverse[:3,3]
        inside = (np.abs(tri) <= .5).all((1,2))
        indices = np.flatnonzero(inside)
        if not len(indices):
            return None
        candidate = tri[indices]
        edges = np.roll(candidate, -1, axis=1)-candidate
        longest = np.linalg.norm(edges, axis=2).max(axis=1)
        twice_area = np.linalg.norm(np.cross(edges[:,0], -edges[:,2]), axis=1)
        good = np.flatnonzero(twice_area > 1e-7 * np.maximum(longest, 1e-7))
        if len(good):
            i = indices[good[0]]
            mesh = trimesh.Trimesh(tri[i], [[0,1,2]], vertex_colors=colors[i], process=False)
            return mesh, dict(policy='robust_interior_witness_v1', source_faces=len(source.faces),
                              examined_faces=examined,
                              source_face=int(face_ids[i]), full_clip_fallback=False)
        return None
    if hasattr(source,'witness_probes'):
        ids,world,colors=source.witness_probes
        result=prove(world,colors,ids,len(ids))
        if result is not None:return result
    for start in range(0, len(source.faces), batch):
        world, colors = source.block(start, start+batch)
        result=prove(world,colors,np.arange(start,start+len(world)),min(start+batch,len(source.faces)))
        if result is not None:return result
    mesh, audit = clip_mesh(source, matrix, batch)
    if len(mesh.faces):
        indices = mesh.faces[0]
        mesh = trimesh.Trimesh(mesh.vertices[indices], [[0,1,2]],
                               vertex_colors=np.asarray(mesh.visual.vertex_colors)[indices], process=False)
    return mesh, dict(policy='robust_interior_witness_v1', source_faces=len(source.faces),
                      examined_faces=len(source.faces), full_clip_fallback=True, full_clip_audit=audit)


def clip_mesh(source, matrix, batch=100_000):
    """Return exact normalized crop and audit stats without adding cap surfaces.

    Fully interior triangles are vectorized; only candidate boundary triangles
    enter polygon clipping. Conservative triangle-AABB filtering cannot reject
    a triangle merely because its three vertices are outside. Winding and RGB
    survive clipping. Shared vertices are welded after clipping to avoid an
    artificially disconnected triangle soup at the VAE input.
    """
    source = source if isinstance(source, MeshSource) else MeshSource(source)
    inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    blocks, color_blocks = [], []
    stats = dict(source_faces=len(source.faces), old_all_vertices_inside_faces=0, boundary_candidate_faces=0,
                 boundary_output_triangles=0, boundary_area_normalized=0., caps_added=0)
    for start in range(0, len(source.faces), batch):
        world, colors = source.block(start, start+batch)
        tri = world @ inverse[:3,:3].T + inverse[:3,3]
        candidates = ((tri.max(1)>=-.5)&(tri.min(1)<=.5)).all(1)
        tri, colors = tri[candidates], colors[candidates]
        inside = (np.abs(tri)<=.5).all((1,2))
        stats['old_all_vertices_inside_faces'] += int(inside.sum())
        if inside.any():
            blocks.append(tri[inside]); color_blocks.append(colors[inside])
        boundary = []
        stats['boundary_candidate_faces'] += int((~inside).sum())
        for xyz, rgb in zip(tri[~inside], colors[~inside]):
            polygon = list(np.concatenate([xyz,rgb], -1))
            for axis in range(3):
                polygon = clip_polygon(polygon, axis, -.5, 1)
                polygon = clip_polygon(polygon, axis, .5, -1)
            for j in range(1,len(polygon)-1):
                t = np.stack([polygon[0], polygon[j], polygon[j+1]])
                area = .5*np.linalg.norm(np.cross(t[1,:3]-t[0,:3],t[2,:3]-t[0,:3]))
                if area>1e-16:
                    boundary.append(t)
                    stats['boundary_area_normalized'] += float(area)
        if boundary:
            boundary = np.stack(boundary)
            blocks.append(boundary[:,:,:3]); color_blocks.append(boundary[:,:,3:])
            stats['boundary_output_triangles'] += len(boundary)
    if blocks:
        xyz, rgba = np.concatenate(blocks).reshape(-1,3), np.concatenate(color_blocks).reshape(-1,4)
        mesh = trimesh.Trimesh(xyz, np.arange(len(xyz)).reshape(-1,3), vertex_colors=np.rint(rgba).clip(0,255).astype(np.uint8), process=False)
        mesh.merge_vertices(digits_vertex=10)
        mesh.update_faces(mesh.nondegenerate_faces(height=1e-12))
        mesh.remove_unreferenced_vertices()
    else:
        mesh = trimesh.Trimesh(vertices=np.empty((0,3)), faces=np.empty((0,3),dtype=np.int64), process=False)
    stats.update(output_faces=len(mesh.faces), output_vertices=len(mesh.vertices))
    return mesh, stats
