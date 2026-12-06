"""Isolated SS DiT with a 3D proposed-bbox plus TSDF condition branch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.utils import manual_cast
from .sparse_structure_flow import SparseStructureFlowModel


class ResidualConditionBlock3D(nn.Module):
    """A compact spatial residual block suitable for tiny training batches."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return x + residual


class BBoxTSDFConditionEncoder3D(nn.Module):
    """Encode an eight-channel 32^3 field into aligned 16^3 features.

    A spatial encoder is used rather than a pointwise MLP so neighboring box
    coordinates, signed distances, memberships, and TSDF samples can form
    local geometric patterns before being injected into the transformer.
    """

    def __init__(self, in_channels: int = 8, base_channels: int = 64, out_channels: int = 128) -> None:
        super().__init__()
        if min(in_channels, base_channels, out_channels) < 1:
            raise ValueError("3D condition encoder channels must be positive")
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.stem = nn.Conv3d(in_channels, base_channels, kernel_size=3, padding=1)
        self.pre_downsample = ResidualConditionBlock3D(base_channels)
        self.downsample = nn.Conv3d(base_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.post_downsample = ResidualConditionBlock3D(out_channels)
        self.output_norm = nn.GroupNorm(groups, out_channels)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use stable Kaiming initialization; zero injection happens later."""
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        if condition.ndim != 5:
            raise ValueError(f"bbox+TSDF condition must be [B,C,R,R,R], got {condition.shape}")
        x = self.stem(condition)
        x = self.pre_downsample(x)
        x = self.downsample(x)
        x = self.post_downsample(x)
        return F.silu(self.output_norm(x))


class SparseStructureBBoxTSDF3DConditionFlowModel(SparseStructureFlowModel):
    """GenRecon SS model with an independent zero-initialized spatial branch.

    The released GenRecon DINO/global-feature path and image cross-attention
    remain unchanged.  The new eight-channel field is encoded by a small 3D
    CNN, then a separate zero-initialized linear projection injects its aligned
    feature before every DiT block.  Therefore the new branch is an exact no-op
    immediately after loading the released checkpoint while still receiving
    gradients through its per-block projections.
    """

    def __init__(
        self,
        *args,
        spatial_condition_channels: int = 8,
        spatial_condition_input_resolution: int = 32,
        spatial_condition_base_channels: int = 64,
        spatial_condition_feature_channels: int = 128,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.spatial_condition_channels = int(spatial_condition_channels)
        self.spatial_condition_input_resolution = int(spatial_condition_input_resolution)
        self.spatial_condition_base_channels = int(spatial_condition_base_channels)
        self.spatial_condition_feature_channels = int(spatial_condition_feature_channels)
        if self.spatial_condition_channels != 8:
            raise ValueError("this experiment requires 7 bbox channels plus D_TSDF")
        if self.spatial_condition_input_resolution != 2 * self.resolution:
            raise ValueError("3D condition input resolution must be twice the SS latent resolution")

    def add_projections(
        self,
        img_size,
        use_camera=False,
        refinement_factor=1,
        use_conv_net=False,
        use_self_attention=False,
        bbox_distance_condition=False,
        freeze_projection_backbone=False,
    ) -> None:
        """Build the original GenRecon path and the isolated spatial adapter."""
        if bbox_distance_condition:
            raise ValueError("set bbox_distance_condition=false for the bbox7+TSDF model")
        super().add_projections(
            img_size,
            use_camera=use_camera,
            refinement_factor=refinement_factor,
            use_conv_net=use_conv_net,
            use_self_attention=use_self_attention,
            bbox_distance_condition=False,
            freeze_projection_backbone=freeze_projection_backbone,
        )
        self.bbox_tsdf_encoder = BBoxTSDFConditionEncoder3D(
            in_channels=self.spatial_condition_channels,
            base_channels=self.spatial_condition_base_channels,
            out_channels=self.spatial_condition_feature_channels,
        )
        self.bbox_tsdf_projections = nn.ModuleList(
            [
                nn.Linear(self.spatial_condition_feature_channels, self.model_channels)
                for _ in range(self.num_blocks)
            ]
        )
        for projection in self.bbox_tsdf_projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: dict) -> torch.Tensor:
        """Inject DINO and independently encoded bbox+TSDF features per block."""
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

        for index, block in enumerate(self.blocks):
            h = h + self.proj_linears[index](cond_3d)
            h = h + self.bbox_tsdf_projections[index](spatial)
            h = block(h, t_emb, cond_2d, self.rope_phases)

        h = manual_cast(h, x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)
        return h.permute(0, 2, 1).view(
            h.shape[0], h.shape[2], self.resolution, self.resolution, self.resolution
        ).contiguous()
