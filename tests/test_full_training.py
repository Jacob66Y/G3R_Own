import os
os.environ['ATTN_BACKEND']='sdpa'
os.environ['SPARSE_ATTN_BACKEND']='sdpa'
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
from g3r.training.bbox14.launch import recipe
from g3r.models.bbox14_full import FullSSBBox14Concat,FullShapeBBox14Concat
from g3r.modules.sparse import SparseTensor
from g3r.datasets.full_bbox14 import FullSourceSampler
from g3r.datasets.bbox12_sampler import kind_quota
from g3r.datasets.full_bbox14 import FullShapeBBox14Dataset
from g3r.trainers.flow_matching.full_bbox14 import FullShapeBBox14Trainer
from g3r.trainers.flow_matching.full_bbox14 import FullSSBBox14Trainer,FullInitialization
from g3r.utils.full_init import merged_released_state

torch.set_num_threads(2)


class FullTrainingTests(unittest.TestCase):
    def test_recipes(self):
        for stage,lr in [('ss',5e-5),('shape',3e-5)]:
            cfg=recipe(stage,'pool','released','dino','shape_cache');t=cfg['trainer']['args'];m=cfg['models']['denoiser']
            self.assertNotIn('lora',m)
            self.assertEqual((t['max_steps'],t['i_save'],t['ema_rate']),(1000000,20000,[.9999]))
            self.assertEqual(t['optimizer']['args']['lr'],lr)
            self.assertEqual(t['optimizer']['args']['weight_decay'],.01)
            self.assertEqual(t['batch_split'],8)
            self.assertEqual(t['batch_size_per_gpu'],8)
            self.assertEqual(t['t_schedule']['name'],'logitNormal')
            self.assertTrue(m['args']['use_checkpoint'])
            self.assertEqual(cfg['dataset']['args']['mesh_drop_probability'],.05)

    def test_sampler_quota_and_resume(self):
        class Dataset:
            kind_indices=[list(range(53)),list(range(53,130))]
            mesh_drop_probability=.05
            contract_hash='test'
            def __len__(self):return 6400
        dataset=Dataset();ranks=[]
        for rank in range(8):
            with patch('torch.distributed.is_initialized',return_value=True),patch('torch.distributed.get_world_size',return_value=8),patch('torch.distributed.get_rank',return_value=rank):
                s=FullSourceSampler(dataset,8,42)
            tickets=list(s);ranks.append(tickets)
            for consumed in (0,8,16,24,32,40,792):
                s.idx=consumed;state=s.state_dict();s.load_state_dict(state)
                self.assertEqual(list(s),tickets[consumed:])
            s.epoch=1;s.idx=0;self.assertNotEqual(list(s),tickets)
        drops=0
        for step in range(100):
            batch=[t for rank in ranks for t in rank[step*8:step*8+8]]
            self.assertEqual(sum(t[0]>=53 for t in batch),kind_quota(step,64)[1])
            self.assertEqual([sum(t[1]==source for t in batch) for source in range(3)],[36,12,16])
            drops+=sum(t[2] for t in batch)
        self.assertTrue(.03<drops/6400<.07)
        for start in range(0,100,5):
            cycle=[t for rank in ranks for t in rank[start*8:(start+5)*8]]
            self.assertEqual(sum(t[0]>=53 for t in cycle),128)
            for kind,expected in ((False,[108,36,48]),(True,[72,24,32])):
                self.assertEqual([sum((t[0]>=53)==kind and t[1]==source for t in cycle) for source in range(3)],expected)

    def test_global64_trainer_quota_checks(self):
        from g3r.trainers.flow_matching.full_bbox14 import ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer,ShapeTSDFObservedTrainer
        for cls,parent in ((FullSSBBox14Trainer,ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer),(FullShapeBBox14Trainer,ShapeTSDFObservedTrainer)):
            trainer=cls.__new__(cls);trainer.is_master=False
            for step in range(5):
                trainer.step=step;objects,chunks=kind_quota(step,64)
                batch=dict(_kind=torch.tensor([0]*objects+[1]*chunks),
                    _depth_source=torch.tensor([0]*36+[1]*12+[2]*16),_mesh_dropped=torch.zeros(64,dtype=torch.bool))
                with patch.object(parent,'run_step',return_value={}):
                    cls.run_step(trainer,[batch])
                    batch['_kind'][0]=1
                    with self.assertRaises(ValueError):cls.run_step(trainer,[batch])

    def test_lora_merge(self):
        class Model:
            num_blocks=1
            def state_dict(self):return {f'layer{i}.weight':torch.empty(4,6) for i in range(5)}
        state={};expected={}
        for i in range(5):
            prefix=f'layer{i}.';w=torch.randn(4,6);a=torch.randn(8,6);b=torch.randn(4,8)
            state.update({prefix+'weight':w,prefix+'lora_A':a,prefix+'lora_B':b})
            expected[prefix+'weight']=w+2*b@a
        result=merged_released_state(Model(),state)
        for k in result:torch.testing.assert_close(result[k],expected[k])
        state.pop('layer0.lora_A')
        with self.assertRaises(ValueError):merged_released_state(Model(),state)

    def test_full_resume_loader(self):
        import copy
        class Sampler:
            def __init__(self):self.idx=12
            def state_dict(self):return {'idx':self.idx}
            def load_state_dict(self,state):self.idx=state['idx']
        trainer=FullSSBBox14Trainer.__new__(FullSSBBox14Trainer)
        model=nn.Linear(3,2);trainer.models={'denoiser':model};trainer.is_master=True
        trainer.master_params=list(model.parameters());trainer.ema_rate=[.9999]
        trainer.ema_params=[copy.deepcopy(trainer.master_params)];trainer.mix_precision_mode='amp'
        trainer.optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
        model(torch.ones(1,3)).sum().backward();trainer.optimizer.step()
        trainer.lr_scheduler=torch.optim.lr_scheduler.StepLR(trainer.optimizer,1,.5)
        trainer.lr_scheduler_config={};trainer.lr_scheduler.step();trainer.grad_clip=None
        trainer.data_sampler=Sampler()
        expected={k:v.detach().clone() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ckpts';path.mkdir()
            torch.save(model.state_dict(),path/'denoiser_step0000002.pt')
            torch.save(model.state_dict(),path/'denoiser_ema0.9999_step0000002.pt')
            torch.save(dict(step=2,optimizer=trainer.optimizer.state_dict(),data_sampler=trainer.data_sampler.state_dict(),lr_scheduler=trainer.lr_scheduler.state_dict()),path/'misc_step0000002.pt')
            with torch.no_grad():model.weight.zero_()
            trainer.data_sampler.idx=0
            FullInitialization.load(trainer,d,2)
        self.assertEqual(trainer.step,2);self.assertEqual(trainer.data_sampler.idx,12)
        self.assertEqual(trainer.optimizer.param_groups[0]['lr'],.005)
        for k,v in model.state_dict().items():torch.testing.assert_close(v,expected[k])
        for actual,expected_param in zip(trainer.ema_params[0],model.parameters()):torch.testing.assert_close(actual,expected_param)

    def test_ss_forward_backward_entire_backbone(self):
        m=FullSSBBox14Concat(resolution=2,in_channels=8,out_channels=8,model_channels=48,cond_channels=16,
            num_blocks=2,num_heads=2,mlp_ratio=2,pe_mode='ape',share_mod=True,dtype='float32',use_checkpoint=True,
            spatial_condition_input_resolution=8,spatial_condition_base_channels=8,spatial_condition_feature_channels=8)
        m.add_projections(32)
        self._optimize(m,torch.randn(2,8,2,2,2),dict(cond_2D=torch.randn(2,5,16),cond_3D=torch.randn(2,8,16),bbox_tsdf=torch.randn(2,14,8,8,8)))

    def test_shape_forward_backward_native64(self):
        m=FullShapeBBox14Concat(resolution=32,in_channels=32,out_channels=32,model_channels=48,cond_channels=16,
            num_blocks=2,num_heads=2,mlp_ratio=2,pe_mode='rope',share_mod=True,dtype='float32',use_checkpoint=True,
            spatial_condition_base_channels=8,spatial_condition_feature_channels=8)
        m.add_projections(32)
        coords=torch.tensor([[0,0,0,0],[0,15,20,31],[0,31,31,31]],dtype=torch.int32)
        x=SparseTensor(torch.randn(3,32),coords);g=x.replace(torch.randn(3,16))
        self._optimize(m,x,dict(cond_2D=torch.randn(1,5,16),cond_3D=g,bbox_tsdf=torch.randn(1,14,64,64,64)))

    def _optimize(self,m,x,cond):
        self.assertTrue(all(p.requires_grad and p.dtype==torch.float32 for p in m.parameters()))
        self.assertFalse(any('lora_' in n for n,_ in m.named_parameters()))
        self.assertFalse(hasattr(m,'aggregator'))
        nn.init.normal_(m.out_layer.weight,std=.1)
        optimizer=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
        before=m.blocks[0].cross_attn.to_q.weight.detach().clone()
        observed=[]
        m.condition_mlps[0].register_forward_pre_hook(lambda module,args:observed.append(args[0].detach().clone()))
        for step in range(2):
            optimizer.zero_grad();out=m(x,torch.ones(x.shape[0]),cond)
            feats=out.feats if hasattr(out,'feats') else out
            self.assertTrue(torch.isfinite(feats).all());feats.square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in m.parameters()))
            if step:self.assertGreater(m.bbox_tsdf_encoder.stem.weight.grad.abs().sum().item(),0)
            optimizer.step()
        self.assertFalse(torch.equal(before,m.blocks[0].cross_attn.to_q.weight))
        g=cond['cond_3D'].feats if hasattr(cond['cond_3D'],'feats') else cond['cond_3D']
        torch.testing.assert_close(observed[0][...,:16],g)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'resume.pt';torch.save(dict(model=m.state_dict(),optimizer=optimizer.state_dict()),path)
            state=torch.load(path,weights_only=True);m.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])

    def test_shape_collation_and_mesh_cfg(self):
        batch=[]
        for i in range(8):
            batch.append(dict(coords=torch.tensor([[0,0,0],[31,31,31]],dtype=torch.int32),feats=torch.randn(2,32),global_features=torch.randn(2,1024),
                bbox_tsdf=torch.randn(14,64,64,64),cond=torch.randn(3,4,4),_kind=torch.tensor(i%2),_depth_source=torch.tensor(i%3),_mesh_dropped=torch.tensor(i==0)))
        groups=FullShapeBBox14Dataset.collate_fn(batch,8)
        self.assertEqual(len(groups),8)
        self.assertTrue(all(g['x_0'].shape[0]==1 and (g['x_0'].coords[:,0]==0).all() for g in groups))
        packed=FullShapeBBox14Dataset.collate_fn(batch)
        trainer=FullShapeBBox14Trainer.__new__(FullShapeBBox14Trainer);trainer.p_uncond=1.;trainer._mesh_only_drop_mask=packed['_mesh_dropped']
        trainer.encode_image=lambda x:x
        positive,negative=trainer._assemble_condition(packed['cond'],packed['cond_3D'],packed['bbox_tsdf'])
        from g3r.trainers.flow_matching.mixins.classifier_free_guidance import ClassifierFreeGuidanceMixin
        result=ClassifierFreeGuidanceMixin.get_cond(trainer,positive,negative)
        for key,value in result.items():
            if hasattr(value,'feats'):
                torch.testing.assert_close(value.feats[:2],positive[key].feats[:2]);self.assertEqual(value.feats[2:].count_nonzero(),0)
            else:
                torch.testing.assert_close(value[0],positive[key][0]);self.assertEqual(value[1:].count_nonzero(),0)


if __name__=='__main__':unittest.main(verbosity=2)
