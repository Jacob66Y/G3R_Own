"""Signed bbox12 on the native cell-center grid; exposed solid-voxel surfaces.

No dilation, cavity filling, convex hull, positive-minus-negative operation, or
nearest-occupied-center approximation. All vectors point query -> surface.
"""
from functools import lru_cache
import hashlib
import numpy as np
import scipy
from scipy.ndimage import distance_transform_edt

SCHEMA = 'sage_bbox12_signed64_v1'
CHANNELS = ['crop_relative_x', 'crop_relative_y', 'crop_relative_z',
            'center_distance_normalized', 'positive_surface_dx',
            'positive_surface_dy', 'positive_surface_dz',
            'positive_signed_distance_normalized', 'negative_surface_dx',
            'negative_surface_dy', 'negative_surface_dz',
            'negative_signed_distance_normalized', 'observed_tsdf', 'observation_validity']
RESOLUTION = 64
TSDF_INDEX, OBSERVATION_INDEX = 12, 13


@lru_cache(maxsize=4)
def query_coordinates(n=64):
    axis = (np.arange(n, dtype=np.float64)+.5)/n-.5
    q = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1)
    q.setflags(write=False)
    return q


def exposed_boundary(occupancy):
    occ = np.asarray(occupancy, dtype=bool)
    if occ.ndim != 3 or len(set(occ.shape)) != 1 or occ.shape[0] < 1:
        raise ValueError('Expected cubic occupancy')
    n = occ.shape[0]
    boundary = np.zeros((2*n+1,)*3, dtype=bool)
    for axis in range(3):
        padding = [(0, 0)]*3
        padding[axis] = (1, 1)
        padded = np.pad(occ, padding, constant_values=False)
        left, right = [slice(None)]*3, [slice(None)]*3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        faces = np.argwhere(padded[tuple(left)] != padded[tuple(right)])
        other = [a for a in range(3) if a != axis]
        for i in range(3):
            for j in range(3):
                indices = faces*2
                indices[:, other[0]] += i
                indices[:, other[1]] += j
                boundary[tuple(indices.T)] = True
    return boundary


def surface_field(occupancy):
    occ = np.asarray(occupancy, dtype=bool)
    if occ.ndim != 3 or len(set(occ.shape)) != 1:
        raise ValueError('Expected cubic occupancy')
    n = occ.shape[0]
    result = np.zeros((4, n, n, n), dtype=np.float32)
    if not occ.any():
        result[3] = 1  # Exact empty-set sentinel, not a norm-derived distance.
        return result
    boundary = exposed_boundary(occ)
    # All nine half-grid points of every exposed face are represented. At
    # aligned native queries, this includes an exact closest point on the face.
    nearest = distance_transform_edt(~boundary, return_distances=False, return_indices=True)
    query_indices = np.indices(occ.shape, dtype=np.int32)*2+1
    result[:3] = (nearest[:, 1::2, 1::2, 1::2]-query_indices).astype(np.float32)/(2*n)
    result[3] = np.sqrt(np.sum(result[:3]**2, axis=0)/3)
    result[3, occ] *= -1
    return result


def encode_occupancies(positive, negative):
    p, q = np.asarray(positive, dtype=bool), np.asarray(negative, dtype=bool)
    if p.shape != q.shape or p.ndim != 3 or len(set(p.shape)) != 1:
        raise ValueError('Positive and negative must share a cubic grid')
    xyz = (2*query_coordinates(p.shape[0])).transpose(3, 0, 1, 2).astype(np.float32)
    result = np.concatenate([xyz, np.sqrt(np.sum(xyz**2, axis=0, keepdims=True)/3),
                             surface_field(p), surface_field(q)], axis=0)
    validate_features(result, p, q)
    return result


def validate_features(features, positive, negative):
    n = positive.shape[0]
    if features.shape != (12, n, n, n) or features.dtype != np.float32:
        raise ValueError('Expected FP32 bbox12')
    if not np.isfinite(features).all() or np.max(np.abs(features)) > 1.000001:
        raise ValueError('Nonfinite or out-of-bounds features (never silently clamped)')
    expected = (2*query_coordinates(n)).transpose(3, 0, 1, 2)
    if not np.allclose(features[:3], expected, rtol=0, atol=1e-7):
        raise ValueError('Wrong crop coordinates')
    if not np.allclose(features[3], np.sqrt(np.sum(features[:3]**2, axis=0)/3), atol=1e-7):
        raise ValueError('Wrong center distance')
    for offset, occupancy in ((4, positive), (8, negative)):
        distance = features[offset+3]
        if not occupancy.any():
            if np.any(features[offset:offset+3]) or not np.all(distance == 1):
                raise ValueError('Wrong empty-region sentinel')
        elif (not np.array_equal(distance < 0, occupancy)
              or not np.allclose(np.abs(distance), np.sqrt(np.sum(features[offset:offset+3]**2, axis=0)/3), atol=1e-7)):
            raise ValueError('Wrong occupancy signs or displacement lengths')


def box_arrays(box):
    c = np.asarray(box['perturbed_center_xyz_m'], dtype=np.float64)
    s = np.asarray(box['perturbed_size_local_xyz_m'], dtype=np.float64)
    r = np.asarray(box['perturbed_rotation_matrix_local_to_world'], dtype=np.float64)
    if c.shape != (3,) or s.shape != (3,) or r.shape != (3, 3):
        raise ValueError('Invalid box shape')
    if not all(np.isfinite(x).all() for x in (c, s, r)) or np.any(s <= 0):
        raise ValueError('Invalid box values')
    if not np.allclose(r.T@r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1, atol=1e-6):
        raise ValueError('Box rotation must be proper orthonormal')
    return c, s, r


def validate_crop(matrix, bbox=None):
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1]):
        raise ValueError('Invalid crop transform')
    side = np.linalg.norm(m[:3, :3], axis=0)
    if np.any(side <= 0) or not np.allclose(side, side[0], rtol=1e-6):
        raise ValueError('Crop must be isotropic')
    r = m[:3, :3]/side[0]
    if not np.allclose(r.T@r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1, atol=1e-6):
        raise ValueError('Invalid crop rotation')
    if bbox is not None:
        expected = np.eye(4)
        expected[:3, :3] = np.asarray(bbox['cube_rotation_matrix_local_to_world'])*float(bbox['cube_side_m'])
        expected[:3, 3] = bbox['cube_center_xyz_m']
        if not np.allclose(m, expected, rtol=0, atol=2e-5):
            raise ValueError('Saved bbox/crop transform mismatch')
    return m


def rasterize_boxes(boxes, matrix, n=64):
    """Closed-box cell-center inclusion, Boolean union, clipped to fixed crop."""
    m = validate_crop(matrix)
    q = query_coordinates(n).reshape(-1, 3)
    world = q@m[:3, :3].T+m[:3, 3]
    occupied = np.zeros(len(q), dtype=bool)
    for box in boxes:
        center, size, rotation = box_arrays(box)
        local = (world-center)@rotation
        occupied |= np.all(np.abs(local) <= size/2, axis=1)
    return occupied.reshape((n,)*3)


def build_from_shared(shared):
    matrix = validate_crop(np.asarray(shared['bbox_to_world']), shared['bbox'])
    # Existing caches use a regular positive box. Explicit components, if
    # supplied, denote a union; never infer components from target supervision.
    positive_boxes = shared.get('positive_bboxes', [shared['bbox']])
    negative_boxes = shared['negative_bboxes']
    positive = rasterize_boxes(positive_boxes, matrix)
    negative = rasterize_boxes(negative_boxes, matrix)
    return encode_occupancies(positive, negative), positive, negative


def backend_identity():
    """Freeze dependency versions and a tie-sensitive EDT signature at init."""
    probe = np.zeros((8,)*3, bool)
    probe[1:7, 1:7, 1:7] = True
    probe[3:5, 3:5, 3:5] = False
    field = surface_field(probe)
    return dict(algorithm='scipy_edt_exposed_half_voxel_indices_v1',
                scipy=scipy.__version__, numpy=np.__version__,
                tie_probe_sha256=hashlib.sha256(field.astype('<f4').tobytes()).hexdigest())


def analytic_box_surface(points, center, size, rotation):
    """Independent cuboid oracle; nearest face for interior points, XYZ ties."""
    local = (np.asarray(points)-center)@rotation
    half = np.asarray(size)/2
    closest = np.clip(local, -half, half)
    inside = np.all(np.abs(local) <= half, axis=-1)
    ids = np.flatnonzero(inside)
    axis = np.argmin(half-np.abs(local[ids]), axis=-1)
    closest[ids, axis] = np.where(local[ids, axis] < 0, -1, 1)*half[axis]
    return closest@np.asarray(rotation).T+center
