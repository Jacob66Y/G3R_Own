"""64^3 input with one added downsampling convolution; preserve all old keys."""
import torch.nn as nn
import torch.nn.functional as F
from .sparse_structure_bbox_tsdf_obs_flow import SparseStructureBBoxTSDFObservedFlowModel
from .sparse_structure_bbox_tsdf_flow import BBoxTSDFConditionEncoder3D

ADDED_PREFIX = 'bbox_tsdf_encoder.input_downsample.'

class BBoxTSDFConditionEncoder64(BBoxTSDFConditionEncoder3D):
    def __init__(self,in_channels=9,base_channels=64,out_channels=128):
        super().__init__(in_channels,base_channels,out_channels)
        self.input_downsample=nn.Conv3d(base_channels,base_channels,3,stride=2,padding=1)
        nn.init.kaiming_normal_(self.input_downsample.weight,nonlinearity='relu')
        nn.init.zeros_(self.input_downsample.bias)
    def forward(self,condition):
        x=self.stem(condition)                        # 9 x 64^3 -> 64 x 64^3
        x=self.input_downsample(F.silu(x))             # added: -> 64 x 32^3
        x=self.pre_downsample(x)                     # existing residual block
        x=self.downsample(x)                         # existing: -> 128 x 16^3
        x=self.post_downsample(x)
        return F.silu(self.output_norm(x))

class SparseStructureCentered64FlowModel(SparseStructureBBoxTSDFObservedFlowModel):
    def __init__(self,*args,spatial_condition_input_resolution=64,**kwargs):
        if spatial_condition_input_resolution!=64: raise ValueError('Expected native 64^3 conditions')
        super().__init__(*args,spatial_condition_input_resolution=32,**kwargs)
        if self.resolution!=16: raise ValueError('Expected SS latent resolution 16')
        self.spatial_condition_input_resolution=64
    def add_projections(self,*args,**kwargs):
        super().add_projections(*args,**kwargs)
        self.bbox_tsdf_encoder=BBoxTSDFConditionEncoder64(self.spatial_condition_channels,
            self.spatial_condition_base_channels,self.spatial_condition_feature_channels)
