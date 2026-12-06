"""Shared64 trainer, strict checkpoint migration, and added-conv-only warmup."""
from .object_bbox_tsdf_mixed_depth_flow_matching import ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer
from ..basic import BasicTrainer
from ...models.sparse_structure_centered64_flow import ADDED_PREFIX

def migrate_state(model,state,initialization):
    expected=model.state_dict()
    if initialization=='centered64':
        missing=set(expected)-set(state); extra=set(state)-set(expected)
        mismatch=[k for k in set(state)&set(expected) if state[k].shape!=expected[k].shape]
        if missing or extra or mismatch:
            raise ValueError(f'Expected complete 64^3 checkpoint: missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}, mismatch={mismatch[:8]}')
        return state
    if initialization=='sage500k':
        # BasicTrainer saves full state including frozen backbone weights.
        allowed={k for k in expected if k.startswith(ADDED_PREFIX)}
        missing=set(expected)-set(state); extra=set(state)-set(expected)
        mismatch=[k for k in set(state)&set(expected) if state[k].shape!=expected[k].shape]
        if missing!=allowed or extra or mismatch:
            raise ValueError(f'Expected exact 32^3 observed checkpoint: missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}, mismatch={mismatch[:8]}')
        return state
    if initialization=='genrecon':
        # Never import a spatial CNN from an accidentally substituted checkpoint.
        state={k:v for k,v in state.items() if not k.startswith(('bbox_tsdf_encoder.','bbox_tsdf_projections.'))}
        required={k for k in expected if not k.startswith(('bbox_tsdf_encoder.','bbox_tsdf_projections.')) and '.lora_' not in k}
        missing=required-set(state)
        mismatch=[k for k in set(state)&set(expected) if state[k].shape!=expected[k].shape]
        if missing or mismatch: raise ValueError(f'Incomplete released checkpoint: missing={sorted(missing)[:8]}, mismatched={mismatch[:8]}')
        return state
    raise ValueError('Unknown initialization')

class Centered64FlowMatchingCFGTrainer(ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer):
    def __init__(self,*args,initialization='genrecon',adapter_only_steps=0,**kwargs):
        self.initialization=initialization; self.adapter_only_steps=int(adapter_only_steps)
        self._last_phase=None
        if kwargs.get('mix_precision_mode')!='amp' or kwargs.get('mix_precision_dtype')!='bfloat16':
            raise ValueError('Centered64 warmup requires AMP bfloat16 with unflattened parameters')
        kwargs['strict_finetune']=False
        super().__init__(*args,**kwargs)
    def load_finetune_model_ckpt(self,path,model_name):
        state=BasicTrainer.load_finetune_model_ckpt(self,path,model_name)
        return migrate_state(self.models[model_name],state,self.initialization)
    def _assemble_condition(self,image,cond_3d,bbox_tsdf):
        if tuple(cond_3d.shape[1:])!=(4096,1024) or tuple(bbox_tsdf.shape[1:])!=(9,64,64,64):
            raise ValueError('Expected global [B,4096,1024] and spatial [B,9,64,64,64]')
        if image.shape[0]!=cond_3d.shape[0] or image.shape[0]!=bbox_tsdf.shape[0]: raise ValueError('Batch sizes differ')
        positive=dict(cond_2D=self.encode_image(image),cond_3D=cond_3d,bbox_tsdf=bbox_tsdf)
        return positive,self._negative_condition(positive)
    def before_optimizer_step(self):
        # Keep DDP parameter registration stable. Clearing gradients before clip
        # and AdamW prevents BOTH updates and weight decay on protected weights.
        # Existing LoRA/backbone policy resumes after update 2000, not full backbone tuning.
        adapter_only=self.step<self.adapter_only_steps
        if adapter_only:
            for name,param in self.trainable_named_params:
                if not name.startswith('denoiser.'+ADDED_PREFIX): param.grad=None
        phase='added_conv_only' if adapter_only else 'normal_lora_and_conditions'
        if phase!=self._last_phase:
            if self.is_master: print(f'[train phase] update={self.step+1} {phase}',flush=True)
            self._last_phase=phase
