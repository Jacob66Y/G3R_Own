"""Regression checks for physical OBB preservation and training-frame alignment."""
import copy
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from g3r.inference.pipeline.data import box, canonicalize_boxfusion_box, row_for

def corners(b):
    signs = np.array(list(itertools.product([-0.5, 0.5], repeat=3)))
    return signs * np.asarray(b['perturbed_size_local_xyz_m']) @ np.asarray(b['perturbed_rotation_matrix_local_to_world']).T + b['perturbed_center_xyz_m']

class PoseConventions(unittest.TestCase):

    def test_chunk_only_cannot_reuse_full_scene_conditions(self):
        from g3r.inference.pipeline import cli, common
        (old_cli, old_common) = (cli.OUT, common.OUT)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = cli.defaults()
                cfg.update(output=tmp)
                cli.initialize(cfg, 'prepare')
                with self.assertRaisesRegex(ValueError, 'Different preparation contract'):
                    cli.initialize(dict(cfg, chunk_only=True), 'prepare')
        finally:
            (cli.OUT, common.OUT) = (old_cli, old_common)

    def test_native_y_down_becomes_z_up_without_moving_geometry(self):
        for yaw in [0.0, 0.37, -1.6, 2.8]:
            (c, s) = (np.cos(yaw), np.sin(yaw))
            rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            native = rz @ np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
            original = box([1.2, -0.7, 0.8], [0.3, 0.9, 0.6], native, 'native')
            original['cube_side_m'] *= 1.1
            before = copy.deepcopy(original)
            fixed = canonicalize_boxfusion_box(original)
            self.assertEqual(original, before)
            np.testing.assert_allclose(cdist(corners(original), corners(fixed)).min(1), 0, atol=1e-12)
            np.testing.assert_allclose(fixed['perturbed_rotation_matrix_local_to_world'], rz, atol=1e-12)
            np.testing.assert_allclose(fixed['perturbed_size_local_xyz_m'], [0.3, 0.6, 0.9])
            matrix = np.array(row_for(fixed, 0)['bbox_to_world'])
            np.testing.assert_allclose(matrix[:3, 2], [0, 0, 0.99], atol=1e-12)
            self.assertEqual(canonicalize_boxfusion_box(fixed), fixed)
            p = np.array(fixed['perturbed_center_xyz_m']) + [0, 0, 0.45]
            rel = (p - fixed['perturbed_center_xyz_m']) @ np.array(fixed['perturbed_rotation_matrix_local_to_world']) / (np.array(fixed['perturbed_size_local_xyz_m']) / 2)
            np.testing.assert_allclose(rel, [0, 0, 1], atol=1e-12)

    def test_z_up_boxes_keep_their_transform(self):
        b = box([2, 3, 4], [0.2, 0.5, 0.7], np.eye(3), 'canonical')
        np.testing.assert_array_equal(row_for(b, 0)['bbox_to_world'], row_for(canonicalize_boxfusion_box(b), 0)['bbox_to_world'])

    def test_unrecognized_tilt_is_not_silently_changed(self):
        angle = 0.2
        (c, s) = (np.cos(angle), np.sin(angle))
        b = box([0, 0, 0], [1, 2, 3], [[1, 0, 0], [0, c, -s], [0, s, c]], 'tilted')
        with self.assertRaisesRegex(ValueError, 'native local -Y up'):
            canonicalize_boxfusion_box(b)

    def test_old_boxfusion_cache_is_rejected(self):
        from g3r.inference.pipeline import cli, common
        (old_cli, old_common) = (cli.OUT, common.OUT)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = cli.defaults()
                cfg.update(output=tmp, bbox_source='boxfusion')
                cli.initialize(cfg, 'prepare')
                path = Path(tmp) / 'data_contract.json'
                saved = common.read(path)
                self.assertEqual(saved.pop('object_coordinate_convention'), 'boxfusion_local_z_up_v1')
                common.write(path, saved)
                with self.assertRaisesRegex(ValueError, 'Different preparation contract'):
                    cli.initialize(cfg, 'prepare')
        finally:
            (cli.OUT, common.OUT) = (old_cli, old_common)
if __name__ == '__main__':
    unittest.main()