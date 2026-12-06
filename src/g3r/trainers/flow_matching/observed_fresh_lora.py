"""Fresh LoRA, structure-only chunk training, exact depth mixture."""
import torch
import torch.distributed as dist
from .object_bbox_tsdf_mixed_depth_flow_matching import ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer
from ..basic import BasicTrainer
from ...utils.fresh_lora import fresh_lora_state, NEW_PREFIXES


class ObservedFreshLoRATrainer(ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer):
    def load_finetune_model_ckpt(self, path, model_name):
        state = BasicTrainer.load_finetune_model_ckpt(self, path, model_name)
        filtered = fresh_lora_state(self.models[model_name], state)
        if self.is_master:
            print(f'[fresh-lora] discarded {len(state)-len(filtered)} released LoRA tensors; '
                  f'loaded {len(filtered)} non-LoRA tensors; no merge', flush=True)
        return filtered

    def training_losses(self, *args, _kind=None, **kwargs):
        return super().training_losses(*args, **kwargs)

    def validation_losses(self, *args, _kind=None, _depth_source=None, _mesh_dropped=None, **kwargs):
        return super().validation_losses(*args, **kwargs)

    def run_step(self, data_list):
        kinds = torch.cat([b['_kind'] for b in data_list])
        counts = torch.bincount(kinds, minlength=2)
        if dist.is_initialized():
            dist.all_reduce(counts)
        if counts.tolist() != [0, 32]:
            raise RuntimeError(f'Expected 32 chunks and zero objects, got {counts.tolist()}')
        if any(bool(b['_mesh_dropped'].any()) for b in data_list):
            raise RuntimeError('Mesh dropout must remain disabled')
        log = super().run_step(data_list)
        log['sample_kinds'] = {'objects': 0, 'chunks': 32}
        if self.is_master and (self.step < 5 or (self.step + 1) % self.i_print == 0):
            print('[kind-mixture] objects=0 chunks=32 mesh_dropout=0', flush=True)
        return log
