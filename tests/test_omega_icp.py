import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from g3r.preparation.omega.common import atomic_json,sha
from g3r.preparation.omega.icp import load_scene,sidecar_digest,index_sidecar
from g3r.preparation.omega.features import resample_omega_patches,dino_pixel_map,verify_raw_camera_reproduction
from g3r.preparation.omega.conditioning import ExpandedAggregator,aggregate_crop

class ICPTests(unittest.TestCase):
    def fixture(self,root):
        raw=root/'raw/s';result=root/'results/s';raw.mkdir(parents=True);result.mkdir(parents=True)
        ids=['a','b'];paths=[]
        for name in ids:
            p=root/(name+'.png');Image.new('RGB',(32,32)).save(p);paths.append(p)
        e=np.repeat(np.eye(4)[None],2,0);e[1,0,3]=1
        k=np.repeat(np.diag([100.,100.,1.])[None],2,0)
        np.savez(raw/'predicted_cameras.npz',world_to_camera=e[:,:3],intrinsic=k)
        rotation=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
        s=np.eye(4);s[:3,:3]=2*rotation;s[:3,3]=[3,2,1]
        np.save(result/'S_selected.npy',s)
        aligned=e.copy();aligned[:,:3,:3]=e[:,:3,:3]@rotation.T
        aligned[:,:3,3]=2*e[:,:3,3]-aligned[:,:3,:3]@s[:3,3]
        np.savez(result/'aligned_predicted_cameras.npz',world_to_camera=aligned,intrinsic=k,frame_ids=ids)
        np.savez(result/'gt_cameras.npz',world_to_camera=aligned,intrinsic=k,frame_ids=ids)
        model={'checkpoint_sha256':'checkpoint','source_sha256':{'vggt_omega/a.py':'source'}}
        rm=dict(scene_id='s',frame_ids=ids,inference_group=ids,model=model,
            preprocessing=[{'image':str(p)} for p in paths],rgb_sha256=[sha(p) for p in paths],
            inference_config={},files={'predicted_cameras.npz':sha(raw/'predicted_cameras.npz')})
        atomic_json(raw/'metadata.json',rm);(raw/'COMPLETE').write_text(sidecar_digest(rm))
        meta=dict(scene_id='s',frame_ids=ids,camera_mode='predicted',depth_unit='meter',world_frame='SAGE Blender scene world',
            raw_metadata_sha256=sha(raw/'metadata.json'),preprocessing=rm['preprocessing'],model=model,selection={'accepted':False})
        atomic_json(result/'metadata.json',meta);(result/'COMPLETE').write_text(sidecar_digest(meta))
        entry=dict(scene=dict(scene_id='s',frames=[dict(frame_id=n,rgb=str(p)) for n,p in zip(ids,paths)]),
            qc={n:dict(source_index=i,qc_status='passed' if i==0 else 'abnormal',transform_consistent=True,
                       camera_file=str(result/'aligned_predicted_cameras.npz')) for i,n in enumerate(ids)})
        c=dict(icp_root=str(root),models={'omega':{'sha256':'checkpoint'}},omega_source_sha256=model['source_sha256'],camera_qc_policy='exclude')
        return c,entry,aligned

    def test_selected_transform_and_quality_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c,entry,expected=self.fixture(root)
            np.save(root/'results/s/S_candidate.npy',np.eye(4))
            value=load_scene(c,'s',entry,verify_rgb=True)
            torch.testing.assert_close(value['w2c'],torch.tensor(expected).float())
            self.assertEqual(value['eligible'].tolist(),[True,False])
            c['camera_qc_policy']='keep'
            self.assertEqual(load_scene(c,'s',entry)['eligible'].tolist(),[True,True])

    def test_reject_changed_rgb_source_frame_order_and_transform(self):
        for mutation,match in [('rgb','RGB differs'),('source','source differs'),('order','frame IDs'),('transform','S_selected')]:
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);c,entry,_=self.fixture(root)
                if mutation=='rgb':Image.new('RGB',(32,32),color='red').save(root/'a.png')
                elif mutation=='source':c['omega_source_sha256']={}
                elif mutation=='order':entry['scene']['frames'].reverse()
                else:np.save(root/'results/s/S_selected.npy',np.eye(4))
                with self.assertRaisesRegex(ValueError,match):load_scene(c,'s',entry,verify_rgb=True)

    def test_complete_marker_and_missing_qc_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c,entry,_=self.fixture(root);entry['qc'].pop('a')
            with self.assertRaisesRegex(ValueError,'QC'):load_scene(c,'s',entry)
            (root/'raw/s/COMPLETE').write_text('bad')
            with self.assertRaisesRegex(ValueError,'Incomplete'):load_scene(c,'s',entry)

    def test_index_and_missing_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c,entry,_=self.fixture(root)
            atomic_json(root/'direct_inputs/manifest.json',{'scenes':[entry['scene']]})
            values,deps=index_sidecar(root,['s'],'keep');self.assertEqual(len(deps),1)
            self.assertEqual(values['s']['scene'],entry['scene'])
            with self.assertRaisesRegex(ValueError,'Missing ICP'):index_sidecar(root,['absent'],'keep')

    def test_replayed_camera_mismatch_fails(self):
        e=torch.eye(4)[None];k=torch.eye(3)[None];ref=dict(raw_w2c=e.clone(),raw_K=k.clone())
        verify_raw_camera_reproduction(e,k,ref)
        e[0,0,3]=1
        with self.assertRaisesRegex(ValueError,'poses differ'):verify_raw_camera_reproduction(e,k,ref)

    def test_pixel_mapping_identity_rectangle_and_padding(self):
        tokens=torch.arange(1024).float()[:,None];identity=torch.eye(3)
        record=dict(padding_ltrb=[0,0,0,0],resized_wh=[512,512])
        result,valid=resample_omega_patches(tokens,[512,512],identity,identity,record)
        torch.testing.assert_close(result,tokens.bfloat16());self.assertTrue(valid.all())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'wide.png';Image.new('RGB',(768,512)).save(path)
            intr=torch.tensor([[1.,0,.5],[0,1,.5],[0,0,1.]])
            a=dino_pixel_map(path,intr)
            self.assertEqual(a[0,2].item(),-128)
            wide=torch.arange(48).repeat(32,1).reshape(-1,1).float()
            result,valid=resample_omega_patches(wide,[512,768],identity,a,dict(padding_ltrb=[0,0,0,0],resized_wh=[768,512]))
            torch.testing.assert_close(result[:32,0],torch.arange(8,40).bfloat16())
            self.assertTrue(valid.all())
        _,valid=resample_omega_patches(tokens,[512,512],identity,identity,dict(padding_ltrb=[128,0,128,0],resized_wh=[256,512]))
        self.assertEqual(int(valid.sum()),512)

    def test_qc_and_patch_masks_reach_aggregation(self):
        torch.set_num_threads(2)
        model=ExpandedAggregator(2,4)
        patches=torch.ones(2,1024,2);patches[1]=99
        cam=dict(w2c=torch.eye(4).repeat(2,1,1),K=torch.eye(3).repeat(2,1,1),view_valid=torch.tensor([True,False]),patch_valid=torch.ones(2,1024,dtype=torch.bool))
        grid=dict(resolution=16,dims_xyz=(16,16,16),origin_chunk0=torch.zeros(3),world_to_chunk0=torch.eye(4))
        args=(cam,grid,torch.tensor([[.1,.1,.5]]),dict(width=1,length=1))
        y,_=aggregate_crop(model,patches,*args,use_checkpoint=False)
        torch.testing.assert_close(y,torch.ones_like(y))
        cam['patch_valid'].zero_();y,_=aggregate_crop(model,patches,*args,use_checkpoint=False)
        self.assertEqual(float(y.detach().abs().sum()),0)

if __name__=='__main__':unittest.main()
