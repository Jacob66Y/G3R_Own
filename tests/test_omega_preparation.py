import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import numpy as np
from PIL import Image

from g3r.preparation.omega import common, worker
from g3r.preparation.omega.cameras import align_predicted, patch_projection
from g3r.preparation.omega.conditioning import ExpandedAggregator, aggregate_crop, interpolation_plan
from g3r.preparation.omega.features import concatenate_patches
from g3r.preparation.omega.targets import file_module, validate_shape, reused_shape


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)

    def test_split_linear_matches_naive_and_gradients(self):
        model=ExpandedAggregator(6,8)
        torch.nn.init.normal_(model.feature_mlp[-1].weight,std=.1)
        reference=copy.deepcopy(model)
        x=torch.randn(3,5,6); mask=torch.rand(3,5)>.3;mask[:,0]=False
        y=model(x,mask)
        count=mask.sum(0).clamp_min(1)[:,None]
        mu=(x*mask[...,None]).sum(0)/count
        var=((x-mu).square()*mask[...,None]).sum(0)/count
        h=torch.cat([x,mu.expand_as(x),var.expand_as(x)],-1)
        weights=reference.weight_mlp(h).masked_fill(~mask[...,None],-1e9).softmax(0)*mask[...,None]
        expected=mu+(reference.feature_mlp(h)*weights).sum(0)
        torch.testing.assert_close(y,expected,rtol=1e-5,atol=1e-6)
        self.assertEqual(y[0].abs().sum(),0)
        y.square().sum().backward();expected.square().sum().backward()
        for a,b in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-6)

    def test_expand_retains_old_output_and_new_residual(self):
        old=ExpandedAggregator(3,7);new=ExpandedAggregator(9,7)
        torch.nn.init.normal_(old.feature_mlp[-1].weight,std=.1)
        new.initialize_dino(old.state_dict())
        x=torch.randn(4,5,9);mask=torch.rand(4,5)>.2
        actual=new(x,mask)
        torch.testing.assert_close(actual[:,:3],old(x[:,:,:3],mask),rtol=1e-5,atol=1e-6)
        mu=(x[:,:,3:]*mask[...,None]).sum(0)/mask.sum(0).clamp_min(1)[:,None]
        torch.testing.assert_close(actual[:,3:],mu)

    def test_projection_matches_old_package(self):
        from g3r.modules.cond_3D import projection as old
        points=torch.randn(41,3);points[:,2]+=1
        extr=torch.eye(4).repeat(2,1,1);extr[1,0,3]=.2
        intr=torch.tensor([[.8,0,.5],[0,.7,.5],[0,0,1.]]).repeat(2,1,1)
        ids,valid=patch_projection(points,extr,intr)
        hom=torch.cat([points,torch.ones(len(points),1)],-1)
        _,old_valid,old_ids=old.project_points_to_patches(hom[None],extr[:,None],intr[:,None],32,5)
        self.assertTrue(torch.equal(valid,old_valid))
        self.assertTrue(torch.equal(ids,old_ids-5))

    def test_interpolation_matches_old_shape_package(self):
        from g3r.preparation.shape_targets import shape_global as old
        grid=dict(resolution=32,dims_xyz=(32,35,32),origin_chunk0=torch.zeros(3),world_to_chunk0=torch.eye(4))
        points=torch.rand(100,3)*1.2-.1
        points[:3]=torch.tensor([[.1,.1,0],[.1,.1,-.001],[.1,.1,.001]])
        dimensions=dict(width=1.,length=1.1)
        for actual,expected in zip(interpolation_plan(grid,points,dimensions),old.interpolation_plan(grid,points,dimensions)):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_checkpoint_retains_parameter_gradients_at_both_resolutions(self):
        for res in (16,32):
            model=ExpandedAggregator(4,8)
            torch.nn.init.normal_(model.feature_mlp[-1].weight,std=.2)
            reference=copy.deepcopy(model)
            grid=dict(resolution=res,dims_xyz=(res,res,res),origin_chunk0=torch.zeros(3),world_to_chunk0=torch.eye(4))
            cameras=dict(w2c=torch.eye(4).repeat(2,1,1),K=torch.eye(3).repeat(2,1,1))
            patches=torch.randn(2,1024,4)  # frozen inputs, no requires_grad
            world=torch.tensor([[.12,.12,.4],[.2,.1,.5],[.1,.1,-.01]])
            args=(patches,cameras,grid,world,dict(width=1,length=1))
            y,valid=aggregate_crop(model,*args,block=5,use_checkpoint=True)
            expected,_=aggregate_crop(reference,*args,block=19,use_checkpoint=False)
            torch.testing.assert_close(y,expected)
            self.assertEqual(valid.tolist(),[True,True,False])
            y.square().sum().backward();expected.square().sum().backward()
            for a,b in zip(model.parameters(),reference.parameters()):
                self.assertIsNotNone(a.grad)
                torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-6)

    def test_feature_order_prefix_and_full_width(self):
        dino=torch.ones(1,1029,1024,dtype=torch.bfloat16);dino[:,:5]=-100
        layers=[None]*24
        for i in common.LAYERS:
            layers[i]=torch.full((1,1,1041,2048),i,dtype=torch.bfloat16)
            layers[i][:,:,:17]=-100
        result=concatenate_patches(dino,layers,17)
        self.assertEqual(result.shape,(1,1024,9216))
        self.assertEqual(result[0,0,[0,1024,3072,5120,7168]].tolist(),[1,4,11,17,23])
        self.assertTrue((result>=0).all())
        with self.assertRaises(ValueError):concatenate_patches(dino,layers,16)


class CameraTests(unittest.TestCase):
    def test_sim3_recovery_and_pose_error_preservation(self):
        pred=torch.eye(4).repeat(4,1,1)
        pred[:,:3,3]=torch.tensor([[0.,0,0],[1,0,0],[0,1,0],[1,1,.3]])
        rotation=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]])
        ref=pred.clone();ref[:,:3,:3]=rotation
        ref[:,:3,3]=2.4*(pred[:,:3,3]@rotation.T)+torch.tensor([3.,4,1])
        actual,quality=align_predicted(torch.linalg.inv(pred),torch.linalg.inv(ref))
        torch.testing.assert_close(actual,torch.linalg.inv(ref),rtol=1e-5,atol=1e-6)
        self.assertAlmostEqual(quality['scale'],2.4,places=5)
        # A global alignment must not copy individual reference poses.
        ref[2,2,3]+=.2
        _,quality=align_predicted(torch.linalg.inv(pred),torch.linalg.inv(ref))
        self.assertGreater(quality['centre_rmse_m'],.01)

    def test_collinear_and_zero_baseline(self):
        pred=torch.eye(4).repeat(3,1,1);pred[:,0,3]=torch.arange(3)
        ref=pred.clone();ref[:,0,3]*=3
        actual,quality=align_predicted(torch.linalg.inv(pred),torch.linalg.inv(ref))
        torch.testing.assert_close(actual,torch.linalg.inv(ref))
        self.assertEqual(quality['baseline_rank'],1)
        with self.assertRaisesRegex(ValueError,'Degenerate'):
            align_predicted(torch.eye(4).repeat(3,1,1),torch.linalg.inv(ref))


class ReuseTests(unittest.TestCase):
    def payload(self):
        return dict(schema='sage_shape_shared64_v1',contract_hash='old',sample_id='a',scene_id='s',
            resolution=32,geometry_resolution=512,bbox_to_world=torch.eye(4),retained_object_ids=[],
            coords=torch.tensor([[1,2,3],[3,4,5]],dtype=torch.int32),feats=torch.ones(2,32))

    def test_target_crop_retention_and_coordinates(self):
        row=dict(sample_id='a',scene_id='s',kind='chunk');value=self.payload()
        self.assertTrue(validate_shape(value,row,torch.eye(4),'old'))
        value['retained_object_ids']=['chair']
        self.assertFalse(validate_shape(value,row,torch.eye(4),'old'))
        value['retained_object_ids']=[];value['bbox_to_world'][0,3]=.1
        self.assertFalse(validate_shape(value,row,torch.eye(4),'old'))
        value['bbox_to_world']=torch.eye(4);value['coords'][1]=value['coords'][0]
        with self.assertRaisesRegex(ValueError,'Invalid sparse'):
            validate_shape(value,row,torch.eye(4),'old')

    def test_compatible_partial_target_without_old_global_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'scenes/s/a/shape.pt'
            common.atomic_pt(path,self.payload())
            target,_=reused_shape(dict(sample_id='a',scene_id='s',kind='chunk'),torch.eye(4),
                dict(recent_shape=dict(root=tmp,contract_hash='old')))
            self.assertTrue(target['reused'])
            self.assertEqual(target['path'],str(path))

    def test_missing_audit_never_constructs_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);source=out/'source';source.write_text('fixture')
            row=dict(sample_id='a',scene_id='s',kind='chunk',target_shared=str(source),geometry=str(source),image=str(source))
            jobs=out/'jobs/s.json';common.atomic_json(jobs,[row])
            c=dict(jobs_sha256={'s':common.sha(jobs)},allow_encode_missing=False)
            ss=dict(fingerprint=common.stamp(source))
            with patch.object(worker,'shared_and_ss',return_value=(torch.eye(4),ss)),patch.object(worker,'check_bbox'),\
                 patch.object(worker,'reused_shape',return_value=(None,['wrong crop'])),\
                 patch.object(worker,'MissingShapeEncoder') as encoder:
                self.assertEqual(worker.targets_for_scene(out,c,'s',{},audit=True),[])
                with self.assertRaisesRegex(RuntimeError,'Reuse-only'):
                    worker.targets_for_scene(out,c,'s',{})
                encoder.assert_not_called()
            self.assertEqual(common.read(out/'audits/s.json')['shape_missing'],1)

    def test_receipt_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input';source.write_text('first');c={'a':1}
            path=root/'receipt';common.atomic_json(path,dict(complete=True,contract_hash=common.digest(c),
                dependencies=[common.stamp(source)],outputs=[]))
            worker.verify_receipt(path,c)
            source.write_text('changed length')
            with self.assertRaisesRegex(ValueError,'Dependency changed'):worker.verify_receipt(path,c)

    def test_lock_exclusion_and_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'lock'
            with common.lock(path):
                with self.assertRaises(RuntimeError):
                    with common.lock(path):pass
            self.assertFalse(path.exists())
            with common.lock(path) as lease:lease['preserve']=True
            self.assertTrue((path/'owner.json').exists())

    def test_scene_resume_finalize_and_both_stage_readers(self):
        from g3r.preparation.omega import prepare
        from g3r.preparation.omega.reader import PreparedDataset
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);matrix=torch.eye(4)
            target=out/'old_ss.pt';shared=out/'old_shared.pt';shape=out/'old_shape.pt'
            ss=dict(schema='sage_global_token_shared32_v1',resolution=32,contract_hash='target',
                sample_id='a',scene_id='s',bbox_to_world=matrix,target_policy='structure_only',
                retained_object_ids=[],ss_latent=torch.ones(8,16,16,16))
            common.atomic_pt(target,ss);common.atomic_pt(shared,ss);common.atomic_pt(shape,self.payload())
            bbox=out/'bbox.npz';np.savez(bbox,bbox12=np.zeros((12,64,64,64),np.float32),bbox_to_world=matrix.numpy())
            image=out/'rgb.png';Image.new('RGB',(32,32)).save(image)
            row=dict(sample_id='a',scene_id='s',kind='chunk',split='train',pool='trainval',target=str(target),
                target_shared=str(shared),target_contract_hash='target',geometry=str(bbox),image=str(image),
                shape_candidates=[dict(path=str(shape),contract_hash='old')])
            jobs=out/'jobs/s.json';common.atomic_json(jobs,[row])
            inv=out/'inventory.json';common.atomic_json(inv,dict(scenes=['s'],samples=1,assignments={'0':['s'],'1':[]}))
            c=dict(jobs_sha256={'s':common.sha(jobs)},inventory_sha256=common.sha(inv),allow_encode_missing=False,
                clean_root='unused',omega_checkpoint='unused',dino_root='unused',omega_python='unused')
            icp_entry=out/'icp_inputs/s.json';common.atomic_json(icp_entry,{})
            c['icp_jobs_sha256']={'s':common.sha(icp_entry)}
            common.atomic_json(out/'contract.json',c)
            cams=dict(w2c=torch.eye(4)[None],K=torch.eye(3)[None])
            features=dict(patches=torch.zeros(1,1024,9),cameras=dict(gt=cams,omega=cams),
                grids={str(r):dict(resolution=r,dims_xyz=(r,r,r),origin_chunk0=torch.zeros(3),world_to_chunk0=matrix) for r in (16,32)},
                dimensions=dict(width=1,length=1),omega_alignment={'fixture':True})
            from g3r.preparation.omega import features as feature_module
            with patch.object(worker,'load_scene',return_value=dict(eligible=torch.tensor([True]),frame_ids=['a'],selection={})),patch.object(worker,'check_bbox'),patch.object(feature_module,'scene_images',return_value=(torch.zeros(1,3,512,512),{'dependencies':[]})),\
                 patch.object(feature_module,'Extractor') as extractor:
                extractor.return_value.return_value=features
                worker.process_scene(out,c,'s',{})
                first=common.stamp(out/'scenes/s/features.pt')
                worker.process_scene(out,c,'s',{})
                self.assertEqual(first,common.stamp(out/'scenes/s/features.pt'))
                self.assertEqual(extractor.return_value.call_count,1)
            with patch.object(prepare,'verify_code'),patch.object(worker,'verify_inputs'):
                prepare.finalize(out,deep=True)
            ss_sample=PreparedDataset(out,'ss')[0];shape_sample=PreparedDataset(out,'shape')[0]
            self.assertEqual(ss_sample['x_0'].shape,(8,16,16,16))
            self.assertEqual(shape_sample['x_0'].shape,(2,32))
            self.assertEqual(ss_sample['query_world'].shape,(4096,3))
            self.assertEqual(shape_sample['query_world'].shape,(2,3))
            self.assertEqual(ss_sample['grid']['resolution'],16)
            self.assertEqual(shape_sample['grid']['resolution'],32)
            self.assertTrue(torch.equal(ss_sample['per_view_features'],shape_sample['per_view_features']))


if __name__=='__main__':unittest.main()
