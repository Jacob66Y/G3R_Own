"""Signed bbox12 plus TSDF/observation; native64 CNN and per-block concat MLPs."""
from .sparse_structure_observed_concat64 import SparseStructureObservedConcat64FlowModel


class SparseStructureBBox12Concat64FlowModel(SparseStructureObservedConcat64FlowModel):
    def __init__(self, *args, spatial_condition_channels=14, **kwargs):
        if spatial_condition_channels not in (12, 14):
            raise ValueError('Requires bbox12 (12 channels) or bbox12 + TSDF + observation (14 channels)')
        # The base DiT is constructed here; the CNN is constructed later by
        # build_single_model.add_projections using the expanded channel count.
        super().__init__(*args, spatial_condition_channels=9, **kwargs)
        self.spatial_condition_channels = spatial_condition_channels
