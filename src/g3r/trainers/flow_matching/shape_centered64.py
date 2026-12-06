"""Sparse shape continuation with strict one-layer migration and mixed depths."""
import functools
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from .shape_tsdf_observed import ShapeTSDFObservedTrainer
from ..basic import BasicTrainer
from .centered64_flow_matching import migrate_state
from ...models.shape_centered64_flow import ADDED_PREFIX
from ...utils.data_utils import cycle


class ShapeCentered64Trainer(ShapeTSDFObservedTrainer):
    def __init__(self,*args,adapter_only_steps=2000,lineage_step_offset=0,**kwargs):
        self.adapter_only_steps=int(adapter_only_steps)
        self.lineage_step_offset=int(lineage_step_offset)
        self._mesh_only_drop_mask=None;self._last_phase=None
        if kwargs.get('prefetch_data',False):raise ValueError('GPU lookahead would advance the checkpoint cursor')
        kwargs['prefetch_data']=False
        if kwargs.get('mix_precision_mode')!='amp' or kwargs.get('mix_precision_dtype')!='bfloat16':raise ValueError('Requires BF16 AMP')
        super().__init__(*args,**kwargs)

    def load_finetune_model_ckpt(self,path,model_name):
        state=BasicTrainer.load_finetune_model_ckpt(self,path,model_name)
        # Same strict key/shape contract as32->64 SS migration, but validated
        # against the actual shape model (32 channels, sparse projections).
        return migrate_state(self.models[model_name],state,'sage500k')

    def prepare_dataloader(self,**kwargs):
        self.data_sampler=self.dataset.make_training_sampler(self.batch_size_per_gpu)
        workers=self.num_workers_per_gpu
        self.dataloader=DataLoader(self.dataset,batch_size=self.batch_size_per_gpu,
            num_workers=workers,pin_memory=True,drop_last=True,persistent_workers=workers>0,
            timeout=120 if workers else 0,
            collate_fn=functools.partial(self.dataset.collate_fn,split_size=self.batch_split),
            sampler=self.data_sampler)
        self.data_iterator=cycle(self.dataloader)
        if self.val_dataset is not None:raise ValueError('Both recipes use train+val with no validation')
        self.val_dataloader=None

    def _assemble_condition(self,image,cond_3d,bbox_tsdf):
        if cond_3d.feats.shape[1]!=1024 or tuple(bbox_tsdf.shape[1:])!=(9,64,64,64):raise ValueError('Wrong shape64 conditions')
        if image.shape[0]!=cond_3d.shape[0] or image.shape[0]!=bbox_tsdf.shape[0]:raise ValueError('Condition batch mismatch')
        positive=dict(cond_2D=self.encode_image(image),cond_3D=cond_3d,bbox_tsdf=bbox_tsdf)
        return positive,self._negative_condition(positive)

    def _negative_condition(self,condition):
        negative=super()._negative_condition(condition)
        mask=self._mesh_only_drop_mask
        if mask is not None:
            for key,value in condition.items():
                if hasattr(value,'feats'):
                    keep=mask[value.coords[:,0].long()].reshape(-1,1)
                    negative[key]=value.replace(torch.where(keep,value.feats,negative[key].feats))
                else:
                    negative[key]=torch.where(mask.reshape(-1,*([1]*(value.ndim-1))),value,negative[key])
        return negative

    def training_losses(self,*args,_depth_source=None,_mesh_dropped=None,_pool_source=None,**kwargs):
        self._mesh_only_drop_mask=_mesh_dropped
        try:return super().training_losses(*args,**kwargs)
        finally:self._mesh_only_drop_mask=None

    def before_optimizer_step(self):
        adapter_only=self.step<self.adapter_only_steps
        if adapter_only:
            for name,param in self.trainable_named_params:
                if not name.startswith('denoiser.'+ADDED_PREFIX):param.grad=None
        phase='added_conv_only' if adapter_only else 'lora_and_existing_conditions'
        if phase!=self._last_phase:
            if self.is_master:print(f'[train phase] update={self.step+1} {phase}',flush=True)
            self._last_phase=phase

    def run_step(self,data_list):
        sources=torch.cat([b['_depth_source'] for b in data_list]);drops=torch.cat([b['_mesh_dropped'] for b in data_list]);pools=torch.cat([b['_pool_source'] for b in data_list])
        counts=torch.cat((torch.bincount(sources,minlength=3),drops.sum().reshape(1),torch.bincount(pools,minlength=len(self.dataset.parts))))
        if dist.is_initialized():dist.all_reduce(counts)
        values=counts.tolist()
        kind_counts=tuple(sum(values[4+i] for i,p in enumerate(self.dataset.composition['parts']) if p['kind']==k) for k in self.data_sampler.kinds)
        if tuple(values[:3])!=self.data_sampler.quota or kind_counts!=self.data_sampler.kind_quota:
            raise RuntimeError('Global source/kind quotas violated: '+str(values))
        log=super().run_step(data_list)
        log['depth_mixture']=dict(zip(('vggt','arkit','gt','mesh_dropped'),values[:4]))
        log['pool_mixture']=dict(zip(self.dataset.labels,values[4:]))
        log['kind_mixture']=dict(zip(self.data_sampler.kinds,kind_counts))
        log['training_steps']={'phase':self.step+1,'cumulative':self.lineage_step_offset+self.step+1}
        if self.is_master and (self.step<5 or (self.step+1)%self.i_print==0):
            print(f'[mixture] step={self.step+1} depth={log["depth_mixture"]} pools={log["pool_mixture"]} loss={log["loss"]["loss"]:.6f}',flush=True)
        return log
