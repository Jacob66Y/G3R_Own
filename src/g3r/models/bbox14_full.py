"""Full-parameter dense SS and sparse shape flows with bbox14 concatenation."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .sparse_structure_bbox12_concat64 import SparseStructureBBox12Concat64FlowModel
from .sparse_structure_centered64_flow import BBoxTSDFConditionEncoder64
from .structured_latent_flow import SLatFlowModel
from ..modules.utils import manual_cast


def full_precision_parameters(model):
    # Keep AMP compute dtype, but optimize FP32 parameters/moments and FP32 EMA.
    model.float()
    model.requires_grad_(True)
    if any('lora_' in n for n, _ in model.named_parameters()):
        raise ValueError('Full training must not contain LoRA modules')


class FullSSBBox14Concat(SparseStructureBBox12Concat64FlowModel):
    def add_projections(self, *args, **kwargs):
        super().add_projections(*args, **kwargs)
        # The cached global feature is produced by the frozen released aggregator.
        # These unused modules are not part of the trainable flow forward graph.
        del self.aggregator
        del self.projection
        full_precision_parameters(self)


class FullShapeBBox14Concat(SLatFlowModel):
    def __init__(self, *args, spatial_condition_channels=14,
                 spatial_condition_input_resolution=64,
                 spatial_condition_base_channels=64,
                 spatial_condition_feature_channels=128, **kwargs):
        super().__init__(*args, **kwargs)
        if self.resolution != 32 or spatial_condition_channels != 14 or spatial_condition_input_resolution != 64:
            raise ValueError('Shape requires 32-cube sparse support and 14x64-cube conditions')
        self.spatial_base = spatial_condition_base_channels
        self.spatial_features = spatial_condition_feature_channels

    def add_projections(self, *args, **kwargs):
        self.bbox_tsdf_encoder = BBoxTSDFConditionEncoder64(14, self.spatial_base, self.spatial_features)
        self.bbox_tsdf_encoder.downsample.stride = (1, 1, 1)  # 64 -> 32, aligned to shape coordinates.
        del self.proj_linears
        self.condition_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(self.cond_channels+self.spatial_features, self.model_channels),
                          nn.SiLU(), nn.Linear(self.model_channels,self.model_channels),
                          nn.SiLU(), nn.Linear(self.model_channels,self.model_channels))
            for _ in self.blocks])
        for m in self.condition_mlps:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        full_precision_parameters(self)

    def forward(self, x, t, cond, concat_cond=None, **kwargs):
        if concat_cond is not None:
            raise ValueError('Shape training uses GT sparse support')
        glob, spatial = cond['cond_3D'], cond['bbox_tsdf']
        if not torch.equal(x.coords, glob.coords) or glob.feats.shape[1] != self.cond_channels:
            raise ValueError('Sparse global features must align with target support')
        if spatial.shape != (x.shape[0],14,64,64,64):
            raise ValueError('Expected 14x64-cube condition')
        if (x.coords[:,1:] < 0).any() or (x.coords[:,1:] >= 32).any():
            raise ValueError('Shape coordinate outside 32-cube')
        dense = self.bbox_tsdf_encoder(spatial.float())
        b, i, j, k = x.coords.long().unbind(1)
        combined = manual_cast(torch.cat((glob.feats, dense[b,:,i,j,k]), dim=-1), self.dtype)
        h = manual_cast(self.input_layer(x), self.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        image = manual_cast(cond['cond_2D'], self.dtype)
        if self.pe_mode == 'ape':
            h = h + manual_cast(self.pos_embedder(h.coords[:,1:]), self.dtype)
        for mlp, block in zip(self.condition_mlps, self.blocks):
            injection = checkpoint(mlp, combined, use_reentrant=False) if self.training and torch.is_grad_enabled() else mlp(combined)
            h = h + h.replace(injection)
            h = block(h, t_emb, image)
        h = manual_cast(h, x.dtype)
        return self.out_layer(h.replace(F.layer_norm(h.feats, h.feats.shape[-1:])))
