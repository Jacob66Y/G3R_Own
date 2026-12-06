import tempfile
import unittest
from pathlib import Path
import numpy as np
import trimesh
from g3r.evaluation.protocol.metrics import geometry, image_sums, pooled, modality_images
from g3r.evaluation.protocol.geometry import crop, empty, voxel_clip, load_parts, StructuralMask


class MetricTests(unittest.TestCase):
    def test_identical_surface_sampling(self):
        box=trimesh.creation.box()
        result=geometry(box,box,30000)
        self.assertLess(result['cd_m'],.01)
        self.assertEqual(result['f1_10cm'],1.)
        self.assertGreater(result['normal_consistency_20cm'],.97)

    def test_missing_and_far_geometry(self):
        box=trimesh.creation.box();far=box.copy();far.apply_translation([10,0,0])
        result=geometry(far,box,1000)
        self.assertGreater(result['cd_m'],9.)
        self.assertEqual(result['f1_10cm'],0.)
        self.assertEqual(result['normal_consistency_20cm'],0.)
        missing=geometry(empty(),box,100)
        self.assertIsNone(missing['cd_m']);self.assertEqual(missing['f1_10cm'],0.)

    def test_normal_consistency_is_unsigned(self):
        box=trimesh.creation.box();reversed_mesh=box.copy();reversed_mesh.invert()
        self.assertGreater(geometry(reversed_mesh,box,10000)['normal_consistency_20cm'],.95)

    def test_pooled_pixels_and_completeness(self):
        def maps(d): return dict(depth=np.array([d],float),normal=np.tile([0.,0.,-1.],(1,len(d),1)))
        first=image_sums(maps([2,0]),maps([1,1]))
        second=image_sums(maps([1,1,1]),maps([1,1,1]))
        r=pooled([first,second])
        self.assertAlmostEqual(r['depth_mae_m'],.25)
        self.assertAlmostEqual(r['depth_rmse_m'],.5)
        self.assertAlmostEqual(r['depth_absrel'],.25)
        self.assertAlmostEqual(r['depth_sqrel_m'],.25)
        self.assertAlmostEqual(r['completeness'],.8)
        self.assertEqual(r['normal_error_deg'],0.)

    def test_gt_mask_and_normal_angle(self):
        gt=dict(depth=np.ones((1,2)),normal=np.tile([0.,0.,1.],(1,2,1)))
        pred=dict(depth=np.array([[2.,100.]]),normal=np.tile([0.,1.,0.],(1,2,1)))
        r=pooled([image_sums(pred,gt,np.array([[True,False]]))])
        self.assertEqual(r['depth_mae_m'],1.);self.assertEqual(r['normal_error_deg'],90.)
        images=modality_images(pred,gt,np.array([[True,False]]),[0,10])
        self.assertEqual(images['depth'][0][0,1].sum(),0)
        self.assertGreater(images['depth'][0][0,0,0],images['depth'][1][0,0,0])

    def test_exact_triangle_crossing_crop(self):
        tri=trimesh.Trimesh([[-2,-2,0],[2,-2,0],[0,2,0]],[[0,1,2]],process=False)
        clipped,_=crop(tri,np.eye(4),1.1)
        self.assertGreater(clipped.area,1.)
        self.assertLessEqual(abs(clipped.vertices).max(),.5500001)
        self.assertEqual(np.ptp(clipped.vertices[:,2]),0.)

    def test_oriented_crop_and_full_side_scaling(self):
        from scipy.spatial.transform import Rotation
        m=np.eye(4);m[:3,:3]=Rotation.from_euler('z',35,degrees=True).as_matrix()@np.diag([2,1,3]);m[:3,3]=[4,2,1]
        box=trimesh.creation.box(extents=[5,5,5]);box.apply_transform(m)
        # Surface outside the box remains outside; clipping does not create caps.
        clipped,_=crop(box,m,1.1);self.assertEqual(len(clipped.faces),0)

    def test_voxel_envelope_disconnected_regions(self):
        mask=np.zeros((3,1,1),bool);mask[0]=True;mask[2]=True
        tri=trimesh.Trimesh([[-10,-10,.5],[10,-10,.5],[1.5,10,.5]],[[0,1,2]],process=False)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'envelope.npz';np.savez(path,mask=mask,origin=np.zeros(3),voxel_m=1.)
            clipped,_=voxel_clip(tri,path)
        self.assertAlmostEqual(clipped.area,2.,places=6)
        centers=clipped.triangles_center
        self.assertTrue(((centers[:,0]<1)|(centers[:,0]>=2)).all())

    def test_scene_transform_and_units(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'scene.glb';scene=trimesh.Scene()
            t=np.eye(4);t[:3,3]=[1000,0,0]
            scene.add_geometry(trimesh.creation.box(extents=[1000]*3),transform=t);scene.export(path)
            mesh=load_parts([dict(path=str(path),units_to_m=.001)])
            np.testing.assert_allclose(mesh.bounds,[[.5,-.5,-.5],[1.5,.5,.5]],atol=1e-6)

    def test_scene_crop_excludes_floor_but_protects_object(self):
        floor=trimesh.Trimesh([[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],[[0,1,2],[0,2,3]],process=False)
        obj=trimesh.creation.box(extents=[.3,.3,.3]);obj.apply_translation([0,0,.16])
        combined=trimesh.util.concatenate([floor,obj])
        result,audit=StructuralMask(floor).exclude(combined,obj,boundary_m=.02)
        self.assertGreater(audit['removed_area_m2'],15.)
        self.assertAlmostEqual(result.area,obj.area,places=3)
        # A true object surface very close to the floor wins the nearest-target guard.
        np.testing.assert_allclose(result.bounds,obj.bounds,atol=1e-6)


if __name__=='__main__':unittest.main()
