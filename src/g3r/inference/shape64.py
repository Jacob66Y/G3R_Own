"""Shape-stage counterpart of the nine-channel observation-conditioned SS DiT."""
import torch
from torch import nn
from torch.nn import functional as F
from g3r.models.structured_latent_flow import SLatFlowModel
from g3r.models.sparse_structure_bbox_tsdf_flow import BBoxTSDFConditionEncoder3D
from g3r.modules.utils import manual_cast


class ShapeTSDFObservedFlowModel(SLatFlowModel):
    """Generate features only on supplied GT support in the full crop frame.

    Keep the released shape DiT, image cross-attention and shape-specific global
    projections. Encode the same bbox7/D_TSDF/M_obs 32³ field used by SS. Only
    change the CNN's stride from two to one: shape support is 32³, not SS's 16³.
    Gather its 128-D output at active [batch,x,y,z] coordinates and add a separate
    zero-initialized projection before every block. The new branch starts as an
    exact no-op, and never creates or removes active coordinates.
    """
    def __init__(self, *args, spatial_condition_base_channels=64,
                 spatial_condition_feature_channels=128, **kwargs):
        super().__init__(*args, **kwargs)
        self.spatial_base = spatial_condition_base_channels
        self.spatial_features = spatial_condition_feature_channels

    def add_projections(self, *args, **kwargs):
        """Add original checkpoint-compatible projections, then the new CNN."""
        if kwargs.get('bbox_distance_condition', False):
            raise ValueError('Use the joint bbox7 branch, not the historical scalar branch')
        super().add_projections(*args, **kwargs)
        self.bbox_tsdf_encoder = BBoxTSDFConditionEncoder3D(9, self.spatial_base, self.spatial_features)
        self.bbox_tsdf_encoder.downsample.stride = (1, 1, 1)
        self.bbox_tsdf_projections = nn.ModuleList([
            nn.Linear(self.spatial_features, self.model_channels) for _ in self.blocks])
        for layer in self.bbox_tsdf_projections:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, cond, concat_cond=None, **kwargs):
        """Condition sparse tokens with exactly coordinate-aligned dense features."""
        if concat_cond is not None:
            raise ValueError('This GT-support training has no concatenated input latent')
        global_cond = cond['cond_3D']
        spatial = cond['bbox_tsdf']
        if not torch.equal(x.coords, global_cond.coords):
            raise ValueError('Shape/global sparse coordinates differ')
        condition_resolution = getattr(self, "spatial_input_resolution", self.resolution)
        expected = (x.shape[0], 9, condition_resolution, condition_resolution, condition_resolution)
        if tuple(spatial.shape) != expected:
            raise ValueError(f'Spatial condition {spatial.shape} != {expected}')
        if torch.any(x.coords[:, 1:] < 0) or torch.any(x.coords[:, 1:] >= self.resolution):
            raise ValueError('Shape coordinates exceed the declared crop grid')
        dense = self.bbox_tsdf_encoder(spatial.float())
        b, i, j, k = x.coords.long().unbind(1)
        local = manual_cast(dense[b, :, i, j, k], self.dtype)
        h = manual_cast(self.input_layer(x), self.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        image = manual_cast(cond['cond_2D'], self.dtype)
        global_feats = manual_cast(global_cond.feats, self.dtype)
        if self.pe_mode == 'ape':
            h = h + manual_cast(self.pos_embedder(h.coords[:, 1:]), self.dtype)
        for i, block in enumerate(self.blocks):
            update = self.proj_linears[i](global_feats) + self.bbox_tsdf_projections[i](local)
            h = h + h.replace(update)
            h = block(h, t_emb, image)
        h = manual_cast(h, x.dtype)
        return self.out_layer(h.replace(F.layer_norm(h.feats, h.feats.shape[-1:])))


from g3r.inference.pipeline.centered64 import BBoxTSDFConditionEncoder64

class ShapeCentered64FlowModel(ShapeTSDFObservedFlowModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.resolution != 32:
            raise ValueError('Requires 512 geometry / 32-cube sparse latents')
        self.spatial_input_resolution = 64

    def add_projections(self, *args, **kwargs):
        super().add_projections(*args, **kwargs)
        self.bbox_tsdf_encoder = BBoxTSDFConditionEncoder64(9, self.spatial_base, self.spatial_features)
        self.bbox_tsdf_encoder.downsample.stride = (1, 1, 1)
