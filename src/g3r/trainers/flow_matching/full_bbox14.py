"""Full-parameter recipes, exact mixed batches, original dense/sparse flow losses."""
import torch
import torch.distributed as dist
import functools
from pathlib import Path
from torch.utils.data import DataLoader
from ..basic import BasicTrainer
from .bbox12_concat import BBox12ConcatTrainer
from .object_bbox_tsdf_mixed_depth_flow_matching import ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer
from ...datasets.bbox12_sampler import kind_quota
from .shape_tsdf_observed import ShapeTSDFObservedTrainer
from ...utils.full_init import merged_released_state
from ...utils.data_utils import cycle


class FullInitialization:
    def load(self,load_dir,step=0):
        # Full optimizer checkpoints are ~12GB. Do not stage their serialized
        # byte stream on every GPU through the legacy read_file_dist helper.
        root=Path(load_dir)/'ckpts'
        if self.is_master:print('[resume] reading full checkpoint on CPU:',root,step,flush=True)
        for name,model in self.models.items():
            state=torch.load(root/f'{name}_step{step:07d}.pt',map_location='cpu',weights_only=True,mmap=True)
            model.load_state_dict(state,strict=True)
            del state
        if self.is_master:
            for i,rate in enumerate(self.ema_rate):
                states={name:torch.load(root/f'{name}_ema{rate}_step{step:07d}.pt',map_location='cpu',weights_only=True,mmap=True) for name in self.models}
                self._state_dicts_to_master_params(self.ema_params[i],states)
                del states
        misc=torch.load(root/f'misc_step{step:07d}.pt',map_location='cpu',weights_only=False,mmap=True)
        if self.is_master:print('[resume] restoring full AdamW state to GPU',flush=True)
        if misc['step']!=step:raise ValueError('Resume step mismatch')
        self.optimizer.load_state_dict(misc['optimizer'])
        self.data_sampler.load_state_dict(misc['data_sampler'])
        if self.lr_scheduler_config is not None:self.lr_scheduler.load_state_dict(misc['lr_scheduler'])
        if self.grad_clip is not None and not isinstance(self.grad_clip,float):self.grad_clip.load_state_dict(misc['grad_clip'])
        self.best_val_metric=float(misc.get('best_val_metric',float('inf')))
        self.best_val_step=misc.get('best_val_step');self.step=step
        del misc
        if dist.is_initialized():dist.barrier()
        if self.is_master:print('[resume] full model, FP32 EMA, optimizer, scheduler, clipper and sampler restored:',step,flush=True)

    def load_finetune_model_ckpt(self, path, model_name):
        # CPU mmap avoids loading a second complete backbone on each GPU.
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        merged = merged_released_state(self.models[model_name], state)
        if self.is_master:
            print('[full initialization] released LoRA merged (alpha/rank=2); all backbone tensors loaded; fresh CNN/concat MLPs',flush=True)
        return merged

    def init_optimizer_and_more(self):
        for model in self.models.values():
            if any(not p.requires_grad or p.dtype != torch.float32 for p in model.parameters()):
                raise ValueError('All flow/CNN/MLP parameters must be trainable FP32 masters')
            if any('lora_' in n for n,_ in model.named_parameters()):
                raise ValueError('Unexpected LoRA parameter')
        super().init_optimizer_and_more()
        actual = {id(p) for group in self.optimizer.param_groups for p in group['params']}
        expected = {id(p) for m in self.models.values() for p in m.parameters()}
        if actual != expected:
            raise ValueError('Optimizer does not cover the entire model')

    def save(self, non_blocking=True):
        return super().save(non_blocking=False)


class FullSSBBox14Trainer(FullInitialization, BBox12ConcatTrainer):
    def run_step(self, data_list):
        counts=torch.bincount(torch.cat([b['_kind'] for b in data_list]),minlength=2)
        if dist.is_initialized():dist.all_reduce(counts)
        expected=kind_quota(self.step,64)
        if counts.tolist()!=list(expected):raise ValueError('Global64 chunk/object quota mismatch')
        log=ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer.run_step(self,data_list)
        log['sample_kinds']=dict(objects=expected[0],chunks=expected[1])
        return log


class FullShapeBBox14Trainer(FullInitialization, ShapeTSDFObservedTrainer):
    def prepare_dataloader(self, **kwargs):
        self.data_sampler=self.dataset.make_training_sampler(self.batch_size_per_gpu)
        self.dataloader=DataLoader(self.dataset,batch_size=self.batch_size_per_gpu,
            num_workers=self.num_workers_per_gpu,pin_memory=True,drop_last=True,
            persistent_workers=self.num_workers_per_gpu>0,timeout=120 if self.num_workers_per_gpu else 0,
            collate_fn=functools.partial(self.dataset.collate_fn,split_size=self.batch_split),sampler=self.data_sampler)
        self.data_iterator=cycle(self.dataloader)
        self.val_dataloader=None

    def _assemble_condition(self, image, cond_3d, bbox_tsdf):
        if cond_3d.feats.shape[1] != 1024 or bbox_tsdf.shape[1:] != (14,64,64,64):
            raise ValueError('Invalid shape bbox14 condition')
        positive = dict(cond_2D=self.encode_image(image),cond_3D=cond_3d,bbox_tsdf=bbox_tsdf)
        negative = super()._negative_condition(positive)
        mask = getattr(self,'_mesh_only_drop_mask',None)
        if mask is not None:
            for key,value in positive.items():
                if hasattr(value,'feats'):
                    selected = mask[value.coords[:,0].long(),None]
                    negative[key] = value.replace(torch.where(selected,value.feats,negative[key].feats))
                else:
                    negative[key] = torch.where(mask.reshape(-1,*([1]*(value.ndim-1))),value,negative[key])
        return positive,negative

    def training_losses(self,*args,_kind=None,_depth_source=None,_mesh_dropped=None,**kwargs):
        self._mesh_only_drop_mask = _mesh_dropped
        try:
            return super().training_losses(*args,**kwargs)
        finally:
            self._mesh_only_drop_mask = None

    def run_step(self,data_list):
        kinds=torch.bincount(torch.cat([b['_kind'] for b in data_list]),minlength=2)
        depths=torch.bincount(torch.cat([b['_depth_source'] for b in data_list]),minlength=3)
        drops=torch.cat([b['_mesh_dropped'] for b in data_list]).sum().reshape(1)
        counts=torch.cat((kinds,depths,drops))
        if dist.is_initialized():dist.all_reduce(counts)
        if counts[:5].tolist()!=[*kind_quota(self.step,64),36,12,16]:raise ValueError('Global batch quota mismatch')
        log=super().run_step(data_list)
        log['mixture']=dict(zip(('objects','chunks','vggt','arkit','gt','mesh_dropped'),counts.tolist()))
        if self.is_master and (self.step<5 or (self.step+1)%self.i_print==0):
            print('[mixture]',self.step+1,log['mixture'],flush=True)
        return log
