"""Method-independent loading, exact uncapped OBB and voxel-envelope clipping."""
from pathlib import Path
import numpy as np
import trimesh
from g3r.geometry.crops import clip_mesh, clip_polygon


def empty():
    return trimesh.Trimesh(np.empty((0, 3)), np.empty((0, 3), np.int64), process=False)


def load_parts(parts):
    meshes = []
    for entry in parts:
        entry = {'path': entry} if isinstance(entry, str) else entry
        loaded = trimesh.load(entry['path'], process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.to_mesh()  # Applies GLB scene graph node transforms.
        if not isinstance(loaded, trimesh.Trimesh):
            raise ValueError(f"Expected a triangle mesh: {entry['path']}")
        mesh = loaded.copy()
        if entry.get('face_indices'):
            indices = np.load(entry['face_indices'])
            if indices.dtype == bool:
                if indices.shape != (len(mesh.faces),): raise ValueError('Face mask length mismatch')
            elif indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or (len(indices) and (indices.min()<0 or indices.max()>=len(mesh.faces))):
                raise ValueError('face_indices must contain valid integer indices or a boolean face mask')
            mesh.update_faces(indices); mesh.remove_unreferenced_vertices()
        units=float(entry.get('units_to_m', 1))
        if not np.isfinite(units) or units<=0: raise ValueError('units_to_m must be finite and positive')
        mesh.apply_scale(units)
        matrix = np.asarray(entry.get('to_world', np.eye(4)), dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0,0,0,1]) or abs(np.linalg.det(matrix[:3, :3])) < 1e-12:
            raise ValueError('Invalid mesh to_world transform')
        mesh.apply_transform(matrix)
        if not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Nonfinite mesh: {entry['path']}")
        if len(mesh.faces):
            mesh.update_faces(mesh.nondegenerate_faces(height=1e-12))
            meshes.append(mesh)
    return trimesh.util.concatenate(meshes) if meshes else empty()


def crop(mesh, bbox_to_world, scale=1.):
    matrix = np.array(bbox_to_world, dtype=float, copy=True)
    if matrix.shape != (4, 4) or abs(np.linalg.det(matrix[:3, :3])) < 1e-12:
        raise ValueError('bbox_to_world must map [-.5,.5]^3 to a nonempty GT OBB')
    matrix[:3, :3] *= scale
    result, audit = clip_mesh(mesh, matrix)
    result.apply_transform(matrix)
    return result, audit


class SceneCropper:
    """Cache conservative world face bounds; exact OBB clipping still follows.

    The prefilter retains crossing triangles even with no vertex in the box.
    It changes no geometry and adds no cap surfaces. Colors are not scored.
    """
    def __init__(self, mesh):
        self.mesh = mesh
        self.lo = np.empty((len(mesh.faces), 3), dtype=np.float64)
        self.hi = np.empty_like(self.lo)
        for start in range(0, len(mesh.faces), 100000):
            tri = mesh.vertices[mesh.faces[start:start+100000]]
            self.lo[start:start+100000] = tri.min(1)
            self.hi[start:start+100000] = tri.max(1)

    def crop(self, bbox_to_world, scale=1.1):
        matrix = np.asarray(bbox_to_world, float)
        center = matrix[:3, 3]
        radius = np.abs(matrix[:3, :3]).sum(1) * scale / 2
        # Tolerance only broadens candidate selection, never the exact clip.
        select = ((self.hi >= center-radius-1e-10) &
                  (self.lo <= center+radius+1e-10)).all(1)
        faces = self.mesh.faces[select]
        vertices, inverse = np.unique(faces, return_inverse=True)
        candidate = trimesh.Trimesh(self.mesh.vertices[vertices],
                                   inverse.reshape(-1, 3), process=False)
        result, audit = crop(candidate, matrix, scale)
        audit.update(full_scene_faces=len(self.mesh.faces),
                     candidate_faces=len(faces), prefilter='conservative_world_triangle_AABB')
        return result, audit


def aabb_matrix(bounds, scale=1.2):
    lo, hi = np.asarray(bounds)
    matrix = np.eye(4); matrix[:3, :3] = np.diag((hi-lo)*scale); matrix[:3, 3] = (hi+lo)/2
    return matrix


class StructuralMask:
    """GT-only mask of architectural surfaces, independent of method object labels.

    A predicted surface is structural if it is near GT structure, agrees with its
    normal, and is closer to structure than to the target GT object. The last
    condition protects object surfaces touching/near walls and floors. Mixed
    triangles are recursively split; final mask boundary tolerance is recorded.
    """
    def __init__(self, structure):
        import open3d as o3d
        if not len(structure.faces): raise ValueError('GT structure has no surfaces for wall/floor exclusion')
        self.o3d=o3d;self.scene=self.accel(structure)

    def accel(self, mesh):
        o3d=self.o3d;scene=o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices,np.float32)),
                            o3d.core.Tensor(np.asarray(mesh.faces,np.uint32)))
        return scene

    def nearest(self, scene, points):
        answer=scene.compute_closest_points(self.o3d.core.Tensor(np.asarray(points,np.float32)),nthreads=4)
        return np.linalg.norm(answer['points'].numpy()-points,axis=-1),answer['primitive_normals'].numpy()

    def exclude(self, mesh, gtobject, distance_m=.05, normal_degrees=15., boundary_m=.01):
        if not len(mesh.faces): return mesh,dict(input_faces=0,removed_area_m2=0.,mask_boundary_m=boundary_m)
        target=self.accel(gtobject);retained=[];removed_area=0.;subdivisions=0
        cosine=np.cos(np.deg2rad(normal_degrees))
        pending=mesh.triangles.copy()
        while len(pending):
            next_pending=[]
            for start in range(0,len(pending),50000):
                tri=pending[start:start+50000]
                normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(normal,axis=-1)/2
                normal/=np.maximum(2*area[:,None],1e-20)
                points=np.concatenate([tri,tri.mean(1)[:,None]],axis=1)
                ds,ns=self.nearest(self.scene,points.reshape(-1,3));do,_=self.nearest(target,points.reshape(-1,3))
                ds,do,ns=ds.reshape(-1,4),do.reshape(-1,4),ns.reshape(-1,4,3)
                structural=(ds<=distance_m)&(ds+1e-5<do)&(np.abs((ns*normal[:,None]).sum(-1))>=cosine)
                all_structural=structural.all(1);any_structural=structural.any(1)
                if (~any_structural).any():retained.append(tri[~any_structural])
                removed_area+=float(area[all_structural].sum())
                mixed=any_structural&~all_structural
                mixed_tri=tri[mixed];mixed_mask=structural[mixed];mixed_area=area[mixed]
                if not len(mixed_tri):continue
                lengths=np.linalg.norm(mixed_tri[:,[1,2,0]]-mixed_tri[:,[0,1,2]],axis=-1)
                terminal=lengths.max(1)<=boundary_m
                keep=terminal&~mixed_mask[:,3];drop=terminal&mixed_mask[:,3]
                if keep.any():retained.append(mixed_tri[keep])
                removed_area+=float(mixed_area[drop].sum())
                for t,edge in zip(mixed_tri[~terminal],lengths[~terminal].argmax(1)):
                    a,b,c=[(0,1,2),(1,2,0),(2,0,1)][edge];mid=(t[a]+t[b])/2
                    next_pending.extend([np.stack([t[a],mid,t[c]]),np.stack([mid,t[b],t[c]])]);subdivisions+=1
            pending=np.asarray(next_pending)
        if retained:
            vertices=np.concatenate(retained).reshape(-1,3)
            result=trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)
        else:result=empty()
        return result,dict(input_faces=len(mesh.faces),output_faces=len(result.faces),
                           input_area_m2=float(mesh.area),removed_area_m2=removed_area,
                           distance_m=distance_m,normal_degrees=normal_degrees,mask_boundary_m=boundary_m,
                           subdivisions=subdivisions,protect_GT_object_nearer_than_structure=True)


def make_envelope(occupied_file, output, dilation_m=.15):
    """Input NPZ: integer occupied[N,3], origin[3] (cell corner), voxel_m=.011.

    Occupancy must come from the full scanner fusion, never inferred from a
    partial prediction. Dilation is Euclidean between voxel centres.
    """
    from scipy.ndimage import distance_transform_edt
    data = np.load(occupied_file); vox = float(data['voxel_m'])
    if not np.isclose(vox, .011):
        raise ValueError('ScanNet++ Appendix B requires 0.011 m scanner fusion voxels')
    occupied = np.asarray(data['occupied'], np.int64)
    if len(occupied) == 0: raise ValueError('Empty scanner occupancy')
    pad = int(np.ceil(dilation_m/vox))+1
    offset = occupied.min(0)-pad; shape = occupied.max(0)-offset+pad+1
    if np.prod(shape) > 500_000_000: raise ValueError('Envelope grid too large; check units')
    mask = np.zeros(shape, bool); mask[tuple((occupied-offset).T)] = True
    distance = distance_transform_edt(~mask, sampling=vox)
    np.savez_compressed(output, mask=distance <= dilation_m,
                        origin=np.asarray(data['origin'])+offset*vox, voxel_m=vox,
                        dilation_m=dilation_m, occupied_source=str(Path(occupied_file).resolve()))


def voxel_clip(mesh, path):
    """Exact triangle intersection with union of occupied closed voxel cells.

    Integral occupancy counts retain fully contained triangles cheaply. Boundary
    triangles are subdivided before cell clipping to bound candidate memory.
    No new cap faces are introduced. This clips surfaces before area sampling.
    """
    data = np.load(path); mask = data['mask'].astype(bool); origin = data['origin']; v = float(data['voxel_m'])
    integral = np.pad(mask.astype(np.int64), ((1,0),)*3).cumsum(0).cumsum(1).cumsum(2)
    shape = np.array(mask.shape); retained = []; boundary_count = 0
    def count(lo, hi):
        total = np.zeros(len(lo), np.int64)
        for x in (0,1):
            for y in (0,1):
                for z in (0,1):
                    indices = np.stack([hi[:,0]+1 if x else lo[:,0], hi[:,1]+1 if y else lo[:,1], hi[:,2]+1 if z else lo[:,2]], 0)
                    total += (-1)**(3-x-y-z)*integral[tuple(indices)]
        return total
    for start in range(0, len(mesh.faces), 50000):
        triangles = (mesh.vertices[mesh.faces[start:start+50000]]-origin)/v
        pending = list(triangles)
        while pending:
            tri = np.asarray(pending); pending = []
            rawlo = np.floor(tri.min(1)).astype(int); rawhi = np.floor(tri.max(1)).astype(int)
            valid = ((rawhi >= 0)&(rawlo < shape)).all(1)
            tri, rawlo, rawhi = tri[valid], rawlo[valid], rawhi[valid]
            if not len(tri): continue
            lo, hi = np.maximum(rawlo, 0), np.minimum(rawhi, shape-1)
            n = count(lo, hi); full = (n == np.prod(rawhi-rawlo+1, axis=1))
            if full.any(): retained.append(tri[full])
            for t, low, high in zip(tri[(n>0)&~full], lo[(n>0)&~full], hi[(n>0)&~full]):
                if np.max(high-low) > 8:
                    edges = [(0,1,2), (1,2,0), (2,0,1)]
                    a,b,c = max(edges, key=lambda e: np.linalg.norm(t[e[0]]-t[e[1]]))
                    mid = (t[a]+t[b])/2
                    pending.extend([np.stack([t[a],mid,t[c]]), np.stack([mid,t[b],t[c]])]); continue
                cells = np.argwhere(mask[tuple(slice(a,b+1) for a,b in zip(low,high))])+low
                for cell in cells:
                    polygon = list(t.copy())
                    for axis in range(3):
                        polygon = clip_polygon(polygon, axis, cell[axis], 1)
                        polygon = clip_polygon(polygon, axis, cell[axis]+1, -1)
                    for j in range(1,len(polygon)-1):
                        piece = np.stack([polygon[0],polygon[j],polygon[j+1]])
                        if np.linalg.norm(np.cross(piece[1]-piece[0],piece[2]-piece[0])) > 1e-12:
                            retained.append(piece[None]); boundary_count += 1
    if not retained: return empty(), {'boundary_triangles': 0}
    vertices = np.concatenate(retained).reshape(-1,3)*v+origin
    result = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1,3), process=False)
    return result, {'boundary_triangles': boundary_count, 'output_faces':len(result.faces), 'caps_added':0}
