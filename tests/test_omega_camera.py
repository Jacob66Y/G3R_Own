import unittest
import torch
from g3r.preparation.omega.cameras import blender_camera_to_opencv,validate_cameras


class AffineCameraTests(unittest.TestCase):
    def camera(self):
        # Real transforms.json camera from scene 00112555, frame index 1.
        # Generic torch2.6 FP32 inverse produces last-row terms near 3e-8.
        return torch.tensor([
            [-0.9964030981063843,0.043583355844020844,0.07267226278781891,2.7499589920043945],
            [0.08473940193653107,0.5124723315238953,0.8545123338699341,3.321755886077881],
            [-6.0139875301956636e-09,0.8575969934463501,-0.5143222212791443,0.774378776550293],
            [0,0,0,1]],dtype=torch.float32)

    def test_real_camera_affine_inverse_and_projection(self):
        c=self.camera();e=blender_camera_to_opencv(c)
        self.assertTrue(torch.equal(e[3],torch.tensor([0.,0.,0.,1.])))
        validate_cameras(e[None],torch.eye(3)[None])
        flip=torch.diag(torch.tensor([1.,-1.,-1.,1.],dtype=torch.float64))
        torch.testing.assert_close(e.double(),flip@torch.linalg.inv(c.double()),atol=3e-7,rtol=1e-7)
        point=torch.tensor([.2,-.3,-2.,1.],dtype=torch.float64)
        torch.testing.assert_close(e.double()@(c.double()@point),flip@point,atol=3e-7,rtol=1e-7)

    def test_reject_non_affine_and_nonrigid_inputs(self):
        for row,col,value in [(3,0,.001),(3,3,.99),(0,0,2.),(0,0,float('nan'))]:
            with self.subTest(row=row,col=col,value=value):
                c=self.camera();c[row,col]=value
                with self.assertRaises(ValueError):blender_camera_to_opencv(c)

    def test_validator_still_rejects_malformed_output(self):
        e=blender_camera_to_opencv(self.camera());e[3,1]=.001
        with self.assertRaisesRegex(ValueError,'homogeneous row'):
            validate_cameras(e[None],torch.eye(3)[None])
