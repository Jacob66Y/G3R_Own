"""Flow-matching trainer isolated for proposed-bbox plus TSDF conditioning."""

from __future__ import annotations

import numpy as np
import torch

from .flow_matching import FlowMatchingCFGTrainer
from .mixins.object_bbox_tsdf_conditioned import PrecomputedObjectBBoxTSDFConditionedMixin


class ObjectBBoxTSDFConditionedFlowMatchingCFGTrainer(
    PrecomputedObjectBBoxTSDFConditionedMixin, FlowMatchingCFGTrainer
):
    """Train target-only SS endpoints with image, global, bbox, and TSDF input."""

    def __init__(self, *args, validation_seed: int = 20260912, **kwargs) -> None:
        self.validation_seed = int(validation_seed)
        self._object_bbox_tsdf_validation_mode = False
        super().__init__(*args, **kwargs)

    def run_val_step(self):
        """Run deterministic fully-conditioned validation and DDP-average it."""
        numpy_state = np.random.get_state()
        self._object_bbox_tsdf_validation_mode = True
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(self.validation_seed)
                torch.cuda.manual_seed_all(self.validation_seed)
                np.random.seed(self.validation_seed)
                val_log = super().run_val_step()
            if val_log is not None and torch.distributed.is_initialized():
                for metric_name in ("loss", "mse"):
                    metric = torch.tensor(
                        float(val_log[metric_name]), device=self.device, dtype=torch.float64
                    )
                    torch.distributed.all_reduce(metric, op=torch.distributed.ReduceOp.SUM)
                    val_log[metric_name] = metric.item() / torch.distributed.get_world_size()
            return val_log
        finally:
            self._object_bbox_tsdf_validation_mode = False
            np.random.set_state(numpy_state)
