"""Released LoRA, observed concat conditioning, and exact balanced batches."""
import torch
import torch.distributed as dist
from .object_bbox_tsdf_mixed_depth_flow_matching import ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer
from ..basic import BasicTrainer
from ...utils.released_concat import released_concat_state


class ObservedConcatTrainer(ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer):
    def _assemble_condition(self, image, cond_3d, bbox_tsdf):
        if cond_3d.ndim != 3 or tuple(cond_3d.shape[1:]) != (4096, 1024):
            raise ValueError('Expected global [B,4096,1024]')
        if bbox_tsdf.ndim != 5 or tuple(bbox_tsdf.shape[1:]) != (9, 64, 64, 64):
            raise ValueError('Expected native observed condition [B,9,64,64,64]')
        if image.shape[0] != cond_3d.shape[0] or image.shape[0] != bbox_tsdf.shape[0]:
            raise ValueError('Condition batch sizes differ')
        positive = dict(cond_2D=self.encode_image(image), cond_3D=cond_3d, bbox_tsdf=bbox_tsdf)
        return positive, self._negative_condition(positive)

    def load_finetune_model_ckpt(self, path, model_name):
        state = BasicTrainer.load_finetune_model_ckpt(self, path, model_name)
        filtered = released_concat_state(self.models[model_name], state)
        if self.is_master:
            print(f'[initialization] loaded {len(filtered)} released tensors including ALL LoRA; '
                  f'replaced {len(state)-len(filtered)} global-projection tensors; '
                  'fresh CNN and per-block three-layer MLPs; no LoRA merge', flush=True)
        return filtered

    def training_losses(self, *args, _kind=None, **kwargs):
        return super().training_losses(*args, **kwargs)

    def run_step(self, data_list):
        counts = torch.bincount(torch.cat([b['_kind'] for b in data_list]), minlength=2)
        if dist.is_initialized():
            dist.all_reduce(counts)
        if counts.tolist() != [16, 16]:
            raise RuntimeError(f'Expected 16 objects and 16 chunks, got {counts.tolist()}')
        log = super().run_step(data_list)
        log['sample_kinds'] = dict(objects=16, chunks=16)
        return log
