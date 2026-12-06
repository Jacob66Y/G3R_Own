"""Observed-channel SS conditioning with a separate three-layer MLP per block."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from ..modules.utils import manual_cast
from .sparse_structure_bbox_tsdf_obs_flow import SparseStructureBBoxTSDFObservedFlowModel


class SparseStructureObservedConcatFlowModel(SparseStructureBBoxTSDFObservedFlowModel):
    def add_projections(self, *args, **kwargs):
        super().add_projections(*args, **kwargs)
        del self.proj_linears
        del self.bbox_tsdf_projections
        self.condition_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.cond_channels + self.spatial_condition_feature_channels, self.model_channels),
                nn.SiLU(),
                nn.Linear(self.model_channels, self.model_channels),
                nn.SiLU(),
                nn.Linear(self.model_channels, self.model_channels),
            ) for _ in range(self.num_blocks)
        ])
        # Fresh hidden layers; zero final layer makes the new injection initially zero.
        for mlp in self.condition_mlps:
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: dict) -> torch.Tensor:
        """Concatenate raw global and observed CNN features before each block."""
        expected_x = (x.shape[0], self.in_channels, self.resolution, self.resolution, self.resolution)
        if tuple(x.shape) != expected_x:
            raise ValueError(f"input shape {tuple(x.shape)} != {expected_x}")
        if not hasattr(self, "bbox_tsdf_encoder"):
            raise RuntimeError("add_projections must be called before forward")
        cond_2d = cond.get("cond_2D")
        cond_3d = cond.get("cond_3D")
        spatial_input = cond.get("bbox_tsdf")
        if cond_2d is None or cond_3d is None or spatial_input is None:
            raise KeyError("condition requires cond_2D, cond_3D, and bbox_tsdf")
        expected_spatial = (
            x.shape[0],
            self.spatial_condition_channels,
            self.spatial_condition_input_resolution,
            self.spatial_condition_input_resolution,
            self.spatial_condition_input_resolution,
        )
        if tuple(spatial_input.shape) != expected_spatial:
            raise ValueError(f"bbox_tsdf shape {tuple(spatial_input.shape)} != {expected_spatial}")
        if tuple(cond_3d.shape[:2]) != (x.shape[0], self.resolution**3):
            raise ValueError(f"cond_3D must start [B,{self.resolution**3}], got {tuple(cond_3d.shape)}")

        h = self.input_layer(x.view(x.shape[0], x.shape[1], -1).permute(0, 2, 1).contiguous())
        if self.pe_mode == "ape":
            h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        h = manual_cast(h, self.dtype)
        t_emb = manual_cast(t_emb, self.dtype)
        cond_2d = manual_cast(cond_2d, self.dtype)
        cond_3d = manual_cast(cond_3d, self.dtype)

        spatial_input = spatial_input.to(device=x.device, dtype=torch.float32)
        spatial = self.bbox_tsdf_encoder(spatial_input)
        expected_encoded = (
            x.shape[0],
            self.spatial_condition_feature_channels,
            self.resolution,
            self.resolution,
            self.resolution,
        )
        if tuple(spatial.shape) != expected_encoded:
            raise ValueError(f"encoded spatial condition {tuple(spatial.shape)} != {expected_encoded}")
        spatial = spatial.flatten(2).transpose(1, 2).contiguous()
        spatial = manual_cast(spatial, self.dtype)

        combined = torch.cat((cond_3d, spatial), dim=-1)
        for index, block in enumerate(self.blocks):
            # Recompute the larger MLP during backward to bound activation memory.
            if self.training and torch.is_grad_enabled():
                injection = checkpoint(self.condition_mlps[index], combined, use_reentrant=False)
            else:
                injection = self.condition_mlps[index](combined)
            h = h + injection
            h = block(h, t_emb, cond_2d, self.rope_phases)

        h = manual_cast(h, x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)
        return h.permute(0, 2, 1).view(
            h.shape[0], h.shape[2], self.resolution, self.resolution, self.resolution
        ).contiguous()
