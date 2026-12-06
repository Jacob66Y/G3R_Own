"""Native 64-cubed observed conditioning with per-block concatenation MLPs."""
from .sparse_structure_observed_concat import SparseStructureObservedConcatFlowModel
from .sparse_structure_centered64_flow import BBoxTSDFConditionEncoder64

class SparseStructureObservedConcat64FlowModel(SparseStructureObservedConcatFlowModel):
    def __init__(self, *args, spatial_condition_input_resolution=64, **kwargs):
        super().__init__(*args, spatial_condition_input_resolution=spatial_condition_input_resolution//2, **kwargs)
        if spatial_condition_input_resolution != 4*self.resolution:
            raise ValueError('Observed64 requires a condition grid four times the latent resolution')
        self.spatial_condition_input_resolution=spatial_condition_input_resolution

    def add_projections(self, *args, **kwargs):
        super().add_projections(*args, **kwargs)
        self.bbox_tsdf_encoder=BBoxTSDFConditionEncoder64(self.spatial_condition_channels,
            self.spatial_condition_base_channels,self.spatial_condition_feature_channels)
