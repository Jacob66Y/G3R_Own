"""Sparse flow loss with joint image/global/bbox7/projective-TSDF/observed CFG."""
import numpy as np
import torch
from .sparse_flow_matching import SparseFlowMatchingCFGTrainer
from .mixins.object_bbox_tsdf_conditioned import PrecomputedObjectBBoxTSDFConditionedMixin


class ShapeTSDFObservedTrainer(PrecomputedObjectBBoxTSDFConditionedMixin, SparseFlowMatchingCFGTrainer):
    """Reuse native sparse flow loss, optimizer, EMA, integrity and retention.

    Joint 10% classifier-free dropout zeros all conditions for the same sample;
    sparse coordinates remain fixed. Validation disables dropout and restores
    RNG state, with metrics synchronized for rank-zero best-checkpoint decisions.
    """
    def __init__(self, *args, validation_seed=20260912, **kwargs):
        self.validation_seed = validation_seed
        self._object_bbox_tsdf_validation_mode = False
        super().__init__(*args, **kwargs)

    @staticmethod
    def _negative_condition(condition):
        """Zero sparse feature values without changing their coordinates."""
        return {k: (v.replace(torch.zeros_like(v.feats)) if hasattr(v, 'feats') else torch.zeros_like(v))
                for k, v in condition.items()}

    def _assemble_condition(self, image, cond_3d, bbox_tsdf):
        """Join precomputed stage-specific global features and dense nine channels."""
        if cond_3d.feats.shape[1] != 1024 or bbox_tsdf.shape[1:] != (9, 32, 32, 32):
            raise ValueError('Invalid shape-stage condition contract')
        if image.shape[0] != cond_3d.shape[0] or image.shape[0] != bbox_tsdf.shape[0]:
            raise ValueError('Mismatched condition batch sizes')
        positive = dict(cond_2D=self.encode_image(image), cond_3D=cond_3d, bbox_tsdf=bbox_tsdf)
        return positive, self._negative_condition(positive)

    def load_finetune_model_ckpt(self, path, model_name):
        """Require a complete released shape checkpoint; only the new branch is absent."""
        weights = super().load_finetune_model_ckpt(path, model_name)
        expected = self.models[model_name].state_dict()
        missing = [k for k in expected if k not in weights and not k.startswith(('bbox_tsdf_encoder.', 'bbox_tsdf_projections.'))]
        wrong = [k for k in weights if k not in expected or expected[k].shape != weights[k].shape]
        if missing or wrong:
            raise ValueError(f'Incompatible released shape checkpoint: missing={missing[:8]}, wrong={wrong[:8]}')
        return weights

    def run_val_step(self):
        """Deterministic fully-conditioned validation without perturbing training RNG."""
        state = np.random.get_state()
        self._object_bbox_tsdf_validation_mode = True
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(self.validation_seed)
                torch.cuda.manual_seed_all(self.validation_seed)
                np.random.seed(self.validation_seed)
                log = super().run_val_step()
            if log is not None and torch.distributed.is_initialized():
                for key in ('loss', 'mse'):
                    value = torch.tensor(float(log[key]), device=self.device, dtype=torch.float64)
                    torch.distributed.all_reduce(value)
                    log[key] = value.item()/torch.distributed.get_world_size()
            return log
        finally:
            self._object_bbox_tsdf_validation_mode = False
            np.random.set_state(state)
