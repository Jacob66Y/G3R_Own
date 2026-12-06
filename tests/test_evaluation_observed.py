"""Geometry/occlusion regressions for the new evaluation contract."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from g3r.evaluation.protocol.observed import InputVisibility, sample_visible, rigid_icp, visible_render_mesh, context_mask
from g3r.evaluation.protocol.geometry import load_parts


def camera():
    return dict(id='input',width=64,height=64,intrinsics_rgb_pixels=[[32,0,32],[0,32,32],[0,0,1]],world_to_camera=np.eye(4).tolist())


def plane(z):
    return trimesh.Trimesh([[-1,-1,z],[1,-1,z],[1,1,z],[-1,1,z]],[[0,1,2],[0,2,3]],process=False)


class ObservedTests(unittest.TestCase):
    def test_occlusion_free_space_and_frustum(self):
        visible=InputVisibility([camera()],[np.full((64,64),2.,np.float32)])
        p=np.array([[0,0,1.],[0,0,2.],[0,0,2.1],[0,0,-1],[5,0,1]])
        np.testing.assert_array_equal(visible(p),[True,True,False,False,False])
        # A 1 m front-surface error is still counted; no near-GT accuracy band.
        self.assertTrue(visible(p[:1])[0])

    def test_union_missing_reference_and_pixel_centres(self):
        a=np.zeros((64,64),np.float32);a[:,:32]=2
        b=np.zeros_like(a);b[:,32:]=2
        c=camera();v=InputVisibility([c,c],[a,b])
        np.testing.assert_array_equal(v(np.array([[-.5,0,2],[.5,0,2]])),[True,True])
        mask=InputVisibility([c],[a]).pixel_mask(np.full((64,64),2),c)
        self.assertTrue(mask[:,:32].all());self.assertFalse(mask[:,32:].any())

    def test_surface_samples_exclude_hidden_GT_and_predictions(self):
        mesh=trimesh.util.concatenate([plane(2),plane(4)])
        v=InputVisibility([camera()],[np.full((64,64),2.)])
        p,n,a=sample_visible(mesh,3000,19,v)
        np.testing.assert_allclose(p[:,2],2);self.assertEqual(len(p),3000)
        self.assertGreater(a['proposed'],a['returned'])
        p,n,a=sample_visible(plane(4),100,19,v)
        self.assertEqual(len(p),0);self.assertEqual(a['status'],'no_visible_samples_in_probe')

    def test_large_triangle_does_not_hide_visible_window(self):
        depth=np.zeros((64,64),np.float32);depth[25:40,20:24]=2.
        visible=InputVisibility([camera()],[depth])
        mesh=plane(2)
        clipped,a=visible_render_mesh(mesh,visible,max_edge_m=.08,boundary_m=.02)
        self.assertGreater(len(clipped.faces),0)
        self.assertTrue(visible(clipped.triangles_center).all())
        self.assertEqual(a['caps_added'],0)

    def test_object_crop_cannot_reveal_hidden_surface(self):
        cropped={'depth':np.array([[2.,2.,0.]])};full={'depth':np.array([[1.,2.,0.]])}
        np.testing.assert_array_equal(context_mask(cropped,full),[[False,True,False]])

    def test_single_rigid_icp_recovers_scene_motion(self):
        box=trimesh.creation.box(extents=[1.2,.7,.9])
        sphere=trimesh.creation.icosphere(subdivisions=2,radius=.22);sphere.apply_translation([.7,.4,.1])
        gt=trimesh.util.concatenate([box,sphere]);pred=gt.copy()
        motion=np.eye(4);motion[:3,:3]=Rotation.from_euler('xyz',[1.,-1.,2.],degrees=True).as_matrix();motion[:3,3]=[.035,-.025,.02]
        pred.apply_transform(motion)
        transform,a=rigid_icp(pred,gt,lambda p:np.ones(len(p),bool),samples=15000)
        self.assertEqual(a['icp_calls'],1);self.assertEqual(a['scale'],1.)
        np.testing.assert_allclose(transform@motion,np.eye(4),atol=.006)
        self.assertLess(a['after']['inlier_rmse_m'],a['before']['inlier_rmse_m'])

    def test_non_affine_object_transform_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'box.ply';trimesh.creation.box().export(path)
            t=np.eye(4);t[3,0]=.2
            with self.assertRaisesRegex(ValueError,'to_world'):load_parts([dict(path=str(path),to_world=t.tolist())])


if __name__=='__main__':unittest.main()
