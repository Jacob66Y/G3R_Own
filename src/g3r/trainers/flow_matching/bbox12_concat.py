"""Fourteen-channel signed bbox12 conditioning; inherited released-LoRA recipe."""
import torch
import torch.distributed as dist
from .observed_concat import ObservedConcatTrainer
from .object_bbox_tsdf_mixed_depth_flow_matching import ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer
from ...datasets.bbox12_sampler import kind_quota

class BBox12ConcatTrainer(ObservedConcatTrainer):
    def __init__(self, *args, condition_channels=14, **kwargs):
        if condition_channels not in (12,14):
            raise ValueError('Expected 12 or 14 channels')
        self.condition_channels = condition_channels
        super().__init__(*args, **kwargs)

    def run_step(self, data_list):
        counts = torch.bincount(torch.cat([b['_kind'] for b in data_list]), minlength=2)
        if dist.is_initialized():
            dist.all_reduce(counts)
        expected = kind_quota(self.step)
        if counts.tolist() != list(expected):
            raise RuntimeError(f'Chunk/object schedule mismatch: {counts.tolist()} != {expected}')
        log = ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer.run_step(self, data_list)
        log['sample_kinds'] = dict(objects=expected[0], chunks=expected[1])
        return log

    def _assemble_condition(self, image, cond_3d, bbox_tsdf):
        if cond_3d.ndim != 3 or tuple(cond_3d.shape[1:]) != (4096, 1024):
            raise ValueError('Expected global [B,4096,1024]')
        if bbox_tsdf.ndim != 5 or tuple(bbox_tsdf.shape[1:]) != (self.condition_channels, 64, 64, 64):
            raise ValueError(f'Expected native bbox condition [B,{self.condition_channels},64,64,64]')
        if image.shape[0] != cond_3d.shape[0] or image.shape[0] != bbox_tsdf.shape[0]:
            raise ValueError('Condition batch sizes differ')
        positive = dict(cond_2D=self.encode_image(image), cond_3D=cond_3d, bbox_tsdf=bbox_tsdf)
        return positive, self._negative_condition(positive)
