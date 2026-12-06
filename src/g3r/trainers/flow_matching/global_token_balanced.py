"""Released initialization and audited balanced batches; original flow/CFG loss."""
import torch
import torch.distributed as dist
from .object_bbox_tsdf_mixed_depth_flow_matching import ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer
from ..basic import BasicTrainer
NEW_PREFIXES=('bbox_tsdf_encoder.','bbox_tsdf_projections.','global_token_blend.')

def released_state(model,state):
    expected=model.state_dict()
    # Fail on accidental global-token/observed finetuned initializer.
    if any(k.startswith(NEW_PREFIXES) for k in state):raise ValueError('Use original released GenRecon SS checkpoint')
    required={k for k in expected if not k.startswith(NEW_PREFIXES) and '.lora_' not in k}
    missing=required-set(state);extra=set(state)-set(expected)
    mismatch=[k for k in set(state)&set(expected) if state[k].shape!=expected[k].shape]
    if missing or extra or mismatch:raise ValueError(f'Released checkpoint mismatch: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}, shapes={mismatch[:5]}')
    return state

class GlobalTokenBalancedTrainer(ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer):
    def load_finetune_model_ckpt(self,path,model_name):
        return released_state(self.models[model_name],BasicTrainer.load_finetune_model_ckpt(self,path,model_name))
    def training_losses(self,*args,_kind=None,**kwargs):return super().training_losses(*args,**kwargs)
    def run_step(self,data_list):
        kinds=torch.cat([b['_kind'] for b in data_list]);counts=torch.bincount(kinds,minlength=2)
        if dist.is_initialized():dist.all_reduce(counts)
        if counts.tolist()!=[16,16]:raise RuntimeError('Object/chunk quota violated')
        if any(bool(b['_mesh_dropped'].any()) for b in data_list):raise RuntimeError('Mesh dropout must stay disabled')
        log=super().run_step(data_list);log['sample_kinds']={'objects':16,'chunks':16}
        if self.is_master and (self.step<5 or (self.step+1)%self.i_print==0):print('[kind-mixture] objects=16 chunks=16 mesh_dropout=0',flush=True)
        return log
