import sys
from pathlib import Path
import unittest
import numpy as np
from g3r.preparation.bbox12.geometry import (encode_occupancies, surface_field, query_coordinates, exposed_boundary,
                      rasterize_boxes, analytic_box_surface, backend_identity, validate_crop)


def box(center=(0, 0, 0), size=(.5, .5, .5), rotation=None):
    return dict(perturbed_center_xyz_m=list(center), perturbed_size_local_xyz_m=list(size),
                perturbed_rotation_matrix_local_to_world=(np.eye(3) if rotation is None else rotation).tolist())


def exposed_faces(occ):
    """Independent unit-face rectangle oracle (no half-grid EDT)."""
    n = len(occ)
    lower, upper = [], []
    for cell in np.argwhere(occ):
        for axis in range(3):
            for direction in (-1, 1):
                neighbor = cell.copy()
                neighbor[axis] += direction
                if np.all((neighbor >= 0) & (neighbor < n)) and occ[tuple(neighbor)]:
                    continue
                lo, hi = cell/n-.5, (cell+1)/n-.5
                lo[axis] = hi[axis] = (cell[axis]+(direction == 1))/n-.5
                lower.append(lo)
                upper.append(hi)
    return np.array(lower), np.array(upper)


class GeometryTests(unittest.TestCase):
    def assert_exact_surface(self, occ):
        n = len(occ)
        fields = surface_field(occ)
        queries = query_coordinates(n)
        boundary = exposed_boundary(occ)
        reconstructed = queries + fields[:3].transpose(1, 2, 3, 0)
        indices = np.rint((reconstructed+.5)*2*n).astype(int)
        self.assertTrue(boundary[tuple(indices.reshape(-1, 3).T)].all())
        lo, hi = exposed_faces(occ)
        rng = np.random.default_rng(10)
        selected = rng.choice(n**3, min(55, n**3), replace=False)
        x = queries.reshape(-1, 3)[selected]
        nearest = np.clip(x[:, None], lo[None], hi[None])
        oracle = np.linalg.norm(nearest-x[:, None], axis=-1).min(axis=1)
        actual = np.linalg.norm(fields[:3].reshape(3, -1)[:, selected], axis=0)
        np.testing.assert_allclose(actual, oracle, atol=1e-7)
        np.testing.assert_array_equal(fields[3] < 0, occ)

    def test_empty_full_single_voxel_and_crop_edges(self):
        empty = np.zeros((8,)*3, bool)
        result = encode_occupancies(empty, empty)
        self.assertTrue(np.all(result[[7, 11]] == 1))
        self.assertFalse(result[[4, 5, 6, 8, 9, 10]].any())
        for occ in (np.ones_like(empty), np.pad(np.ones((1,)*3, bool), ((0,7),)*3)):
            self.assert_exact_surface(occ)

    def test_table_gap_cavity_disconnected_and_overlapping_union(self):
        table = np.zeros((8,)*3, bool)
        table[1:7, 1:7, 6:7] = True
        for x in (1, 6):
            for y in (1, 6):table[x, y, 1:6] = True
        cavity = np.zeros_like(table)
        cavity[1:7, 1:7, 1:7] = True
        cavity[3:5, 3:5, 3:5] = False
        disconnected = np.zeros_like(table)
        disconnected[1:3, 1:3, 1:3] = True
        disconnected[5:7, 5:7, 5:7] = True
        union = rasterize_boxes([box(center=(-.1,0,0)), box(center=(.1,0,0))], np.eye(4), 8)
        for occ in (table, cavity, disconnected, union):self.assert_exact_surface(occ)
        self.assertGreater(surface_field(table)[3, 4, 4, 3], 0)
        self.assertGreater(surface_field(cavity)[3, 3, 3, 3], 0)

    def test_analytic_aligned_elongated_cube_and_interior_displacement(self):
        n = 16
        for size in ((.5,.5,.5), (.75,.25,.375)):
            occ = rasterize_boxes([box(size=size)], np.eye(4), n)
            f = surface_field(occ)
            points = query_coordinates(n).reshape(-1,3)
            closest = analytic_box_surface(points, np.zeros(3), size, np.eye(3))
            np.testing.assert_allclose(np.linalg.norm(f[:3].reshape(3,-1).T,axis=1),
                                       np.linalg.norm(closest-points,axis=1), atol=1e-7)
            self.assertTrue(np.all(np.linalg.norm(f[:3,occ],axis=0)>0))

    def test_rotated_cuboid_oracle_and_rasterization_error(self):
        angle = .37
        r = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        n=32
        occ=rasterize_boxes([box(size=(.6,.25,.5),rotation=r)],np.eye(4),n)
        q=query_coordinates(n).reshape(-1,3)
        exact=analytic_box_surface(q,np.zeros(3),(.6,.25,.5),r)
        voxel=np.linalg.norm(surface_field(occ)[:3].reshape(3,-1).T,axis=1)
        error=np.abs(voxel-np.linalg.norm(exact-q,axis=1))
        self.assertLess(error.max(),np.sqrt(3)/n)

    def test_overlap_signs_preserved_no_negative_subtraction(self):
        occ=rasterize_boxes([box()],np.eye(4),8)
        result=encode_occupancies(occ,occ)
        self.assertTrue(np.all(result[7,occ]<0))
        self.assertTrue(np.all(result[11,occ]<0))

    def test_rigid_and_scale_invariance(self):
        angle=.713
        r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        original=box(center=(.071,-.023,.061),size=(.37,.53,.21))
        reference=rasterize_boxes([original],np.eye(4),16)
        for scale in (.1,3.7):
            shift=np.array([2.,-3.,1.])
            matrix=np.eye(4);matrix[:3,:3]=scale*r;matrix[:3,3]=shift
            transformed=box(center=scale*r@np.array(original['perturbed_center_xyz_m'])+shift,
                            size=scale*np.array(original['perturbed_size_local_xyz_m']),rotation=r)
            np.testing.assert_array_equal(rasterize_boxes([transformed],matrix,16),reference)

    def test_native64_normalization_and_repeatable_ties(self):
        occ=np.zeros((64,)*3,bool);occ[16:48,16:48,16:48]=True
        a=encode_occupancies(occ,np.zeros_like(occ))
        b=encode_occupancies(occ,np.zeros_like(occ))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a[0,0,0,0],-.984375)
        self.assertEqual(a[0,-1,0,0],.984375)
        self.assertEqual(a[4,15,32,32],1/128)
        self.assertAlmostEqual(float(a[7,15,32,32]),1/128/np.sqrt(3),places=7)
        self.assertEqual(backend_identity(),backend_identity())

    def test_invalid_crop_rejected(self):
        for m in (np.diag([1,2,1,1]),np.diag([-1,1,1,1])):
            with self.assertRaises(ValueError):validate_crop(m)


if __name__=='__main__':unittest.main()
