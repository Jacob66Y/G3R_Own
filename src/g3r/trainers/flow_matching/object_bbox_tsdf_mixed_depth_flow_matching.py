"""Observed SS trainer with exact source-mixture audits and mesh-only dropout."""
import torch
import torch.distributed as dist

from .object_bbox_tsdf_obs_flow_matching import ObjectBBoxTSDFObservedFlowMatchingCFGTrainer


class ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer(ObjectBBoxTSDFObservedFlowMatchingCFGTrainer):
    def __init__(self, *args, strict_finetune=False, lineage_step_offset=0, **kwargs):
        self.strict_finetune = bool(strict_finetune)
        self.lineage_step_offset = int(lineage_step_offset)
        # BasicTrainer's GPU lookahead consumes one extra sampler batch before
        # checkpointing. Keep worker prefetch, but disable that GPU lookahead so
        # saved sampler cursors describe the next unconsumed optimizer batch.
        if kwargs.get('prefetch_data', False):
            raise ValueError('Mixed-depth training requires prefetch_data=false for exact sampler resume')
        kwargs['prefetch_data'] = False
        self._mesh_only_drop_mask = None
        super().__init__(*args, **kwargs)
        if not hasattr(self.data_sampler, 'quota'):
            raise ValueError('Mixed-depth trainer requires ObjectBBoxTSDFMixedDepthV6')

    def load_finetune_model_ckpt(self, path, model_name):
        state = super().load_finetune_model_ckpt(path, model_name)
        if self.strict_finetune:
            expected = self.models[model_name].state_dict()
            missing = sorted(set(expected) - set(state))
            unexpected = sorted(set(state) - set(expected))
            mismatched = [key for key in set(state) & set(expected)
                          if state[key].shape != expected[key].shape]
            if missing or unexpected or mismatched:
                raise ValueError('Continuation requires the complete matching observed-SS checkpoint: '
                                 f'missing={missing[:8]}, unexpected={unexpected[:8]}, '
                                 f'shape_mismatch={mismatched[:8]}')
        return state

    def _negative_condition(self, condition):
        negative = super()._negative_condition(condition)
        # A mesh-drop sample must retain image/global/bbox even if the original
        # independent CFG draw selects it. Other samples retain normal joint CFG.
        mask = self._mesh_only_drop_mask
        if mask is not None:
            for key, value in condition.items():
                broadcast = mask.reshape(-1, *([1] * (value.ndim - 1)))
                negative[key] = torch.where(broadcast, value, negative[key])
        return negative

    def training_losses(self, *args, _depth_source=None, _mesh_dropped=None, **kwargs):
        # Consume audit metadata here; it must never reach the model forward.
        self._mesh_only_drop_mask = _mesh_dropped
        try:
            return super().training_losses(*args, **kwargs)
        finally:
            self._mesh_only_drop_mask = None

    def run_step(self, data_list):
        sources = torch.cat([batch['_depth_source'] for batch in data_list])
        drops = torch.cat([batch['_mesh_dropped'] for batch in data_list])
        counts = torch.cat([torch.bincount(sources, minlength=3), drops.sum().reshape(1)])
        if dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        actual = counts.tolist()
        if tuple(actual[:3]) != self.data_sampler.quota:
            raise RuntimeError(f'Global depth mixture violated: {actual[:3]} vs {self.data_sampler.quota}')
        log = super().run_step(data_list)
        log['depth_mixture'] = dict(zip(('vggt', 'arkit', 'gt', 'mesh_dropped'), actual))
        log['training_steps'] = {'phase': self.step + 1,
                                 'cumulative': self.lineage_step_offset + self.step + 1}
        if self.is_master and (self.step < 5 or (self.step + 1) % self.i_print == 0):
            print(f'[depth-mixture] step={self.step + 1} vggt={actual[0]} arkit={actual[1]} '
                  f'gt={actual[2]} mesh_dropped={actual[3]}/{sum(actual[:3])} '
                  f'loss={log["loss"]["loss"]:.6f}', flush=True)
        return log
