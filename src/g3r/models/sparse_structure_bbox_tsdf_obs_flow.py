"""Isolated nine-channel variant of the full bbox+TSDF3D condition model."""
from .sparse_structure_bbox_tsdf_flow import SparseStructureBBoxTSDF3DConditionFlowModel


class SparseStructureBBoxTSDFObservedFlowModel(SparseStructureBBoxTSDF3DConditionFlowModel):
    """Keep the full-condition architecture; append binary TSDF validity.

    The parent constructs the base DiT in __init__, and constructs its condition
    CNN later in add_projections. Set the expanded input count before that latter
    call. Inherit the exact original forward and per-block injection; only the
    first CNN kernel gains an input channel. Released GenRecon initialization
    still uses zero-initialized spatial output projections.
    """
    def __init__(self, *args, spatial_condition_channels=9, **kwargs):
        if spatial_condition_channels != 9:
            raise ValueError('This isolated experiment requires bbox7+TSDF+observed=9 channels')
        super().__init__(*args, spatial_condition_channels=8, **kwargs)
        self.spatial_condition_channels = 9
