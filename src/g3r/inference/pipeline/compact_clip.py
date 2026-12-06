"""Exact ownership clipping without expanding every interior vertex per face."""
import os
import numpy as np
import trimesh
from g3r.geometry.crops import clip_polygon


def compact_clip(index, matrix, batch=100_000):
    inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    vertex_count = len(index.vertices)
    normalized = np.empty((vertex_count, 3), np.float64)
    face_blocks, boundary_xyz, boundary_rgba = [], [], []
    appended = 0
    for start in range(0, len(index.faces), batch):
        lo, hi = index.bounds
        keep = ((index.high[start:start+batch] >= lo) & (index.low[start:start+batch] <= hi)).all(1)
        ids = index.faces[start:start+batch][keep]
        world = index.vertices[ids]
        colors = np.asarray(index.mesh.visual.vertex_colors)[ids]
        tri = world @ inverse[:3,:3].T + inverse[:3,3]
        candidates = ((tri.max(1)>=-.5)&(tri.min(1)<=.5)).all(1)
        tri, colors, ids = tri[candidates], colors[candidates], ids[candidates]
        inside = (np.abs(tri)<=.5).all((1,2))
        if inside.any():
            interior = ids[inside]
            normalized[interior.reshape(-1)] = tri[inside].reshape(-1,3)
            face_blocks.append(interior)
        if os.environ.get('GENRECON_COMPILED_CLIP','0')=='1':
            from .compiled_clip import clip_boundary
            boundary = clip_boundary(tri[~inside], colors[~inside])
        else:
            boundary = []
            for xyz, rgb in zip(tri[~inside], colors[~inside]):
                polygon = list(np.concatenate([xyz,rgb], -1))
                for axis in range(3):
                    polygon = clip_polygon(polygon, axis, -.5, 1)
                    polygon = clip_polygon(polygon, axis, .5, -1)
                for j in range(1,len(polygon)-1):
                    t = np.stack([polygon[0], polygon[j], polygon[j+1]])
                    area = .5*np.linalg.norm(np.cross(t[1,:3]-t[0,:3],t[2,:3]-t[0,:3]))
                    if area>1e-16:boundary.append(t)
        if len(boundary):
            boundary = np.stack(boundary)
            xyz = boundary[:,:,:3].reshape(-1,3)
            boundary_xyz.append(xyz)
            boundary_rgba.append(boundary[:,:,3:].reshape(-1,4))
            face_blocks.append(np.arange(vertex_count+appended,vertex_count+appended+len(xyz)).reshape(-1,3))
            appended += len(xyz)
    if not face_blocks:
        return trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),np.int64),process=False)
    faces = np.concatenate(face_blocks)
    # Original-ID deduplication is cheaper than welding a 3F-row XYZ soup.
    # Order the surviving IDs by their FIRST occurrence in that original soup,
    # so color precedence and the subsequent coordinate weld stay identical.
    flat = faces.reshape(-1)
    first = np.full(vertex_count+appended,len(flat),np.int64)
    np.minimum.at(first,flat,np.arange(len(flat)))
    used = np.flatnonzero(first<len(flat))
    used = used[np.argsort(first[used])]
    remap = np.empty_like(first);remap[used]=np.arange(len(used))
    vertices = np.empty((len(used),3),np.float64)
    colors = np.empty((len(used),4),np.float64)
    original = used<vertex_count
    vertices[original]=normalized[used[original]]
    colors[original]=np.asarray(index.mesh.visual.vertex_colors)[used[original]]
    if appended:
        vertices[~original]=np.concatenate(boundary_xyz)[used[~original]-vertex_count]
        colors[~original]=np.concatenate(boundary_rgba)[used[~original]-vertex_count]
    mesh=trimesh.Trimesh(vertices,remap[faces],vertex_colors=np.rint(colors).clip(0,255).astype(np.uint8),process=False)
    mesh.merge_vertices(digits_vertex=10)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-12))
    mesh.remove_unreferenced_vertices()
    return mesh
