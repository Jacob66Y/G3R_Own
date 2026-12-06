"""Condition assembly for the isolated proposed-bbox plus TSDF experiment."""

from __future__ import annotations

from typing import Union

import torch
from PIL import Image

from ....utils import dist_utils
from .image_conditioned import DinoV3FeatureExtractor


class PrecomputedObjectBBoxTSDFConditionedMixin:
    """Assemble crop DINO, global DINO, and eight-channel spatial conditions.

    Classifier-free training drops all three condition sources together.  The
    non-target bbox channels remain part of the positive spatial condition;
    they are unrelated to the sampler's CFG negative/null dictionary.
    """

    def __init__(self, *args, image_cond_model: dict, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.image_cond_model_config = image_cond_model
        self.image_cond_model = None

    def _init_image_cond_model(self) -> None:
        """Lazily construct one frozen DINOv3 image encoder per rank."""
        with dist_utils.local_master_first():
            name = self.image_cond_model_config["name"]
            if name != "DinoV3FeatureExtractor":
                raise ValueError(f"unsupported image condition model: {name}")
            self.image_cond_model = DinoV3FeatureExtractor(
                **self.image_cond_model_config.get("args", {})
            )
            self.image_cond_model.cuda()

    @torch.no_grad()
    def encode_image(self, image: Union[torch.Tensor, list[Image.Image]]) -> torch.Tensor:
        """Convert the existing 512^2 object crop into DINOv3 tokens."""
        if self.image_cond_model is None:
            self._init_image_cond_model()
        return self.image_cond_model(image)

    @staticmethod
    def _negative_condition(condition: dict) -> dict:
        """Build the joint classifier-free null condition with exact zeros."""
        return {key: torch.zeros_like(value) for key, value in condition.items()}

    def _assemble_condition(
        self,
        image: torch.Tensor,
        cond_3d: torch.Tensor,
        bbox_tsdf: torch.Tensor,
    ) -> tuple[dict, dict]:
        """Validate alignment and build matched positive/null dictionaries."""
        if cond_3d.ndim != 3 or tuple(cond_3d.shape[1:]) != (4096, 1024):
            raise ValueError(f"global condition must be [B,4096,1024], got {tuple(cond_3d.shape)}")
        if bbox_tsdf.ndim != 5 or tuple(bbox_tsdf.shape[1:]) != (8, 32, 32, 32):
            raise ValueError(f"bbox_tsdf must be [B,8,32,32,32], got {tuple(bbox_tsdf.shape)}")
        if image.shape[0] != cond_3d.shape[0] or image.shape[0] != bbox_tsdf.shape[0]:
            raise ValueError("condition batch sizes do not match")
        positive = {
            "cond_2D": self.encode_image(image),
            "cond_3D": cond_3d,
            "bbox_tsdf": bbox_tsdf,
        }
        return positive, self._negative_condition(positive)

    def get_cond(self, denoiser, cond, *, cond_3D, bbox_tsdf, **kwargs):
        """Return fully conditioned validation or joint-CFG training inputs."""
        del denoiser
        positive, negative = self._assemble_condition(cond, cond_3D, bbox_tsdf)
        if getattr(self, "_object_bbox_tsdf_validation_mode", False):
            return positive
        return super().get_cond(positive, neg_cond=negative, **kwargs)

    def get_inference_cond(self, denoiser, cond, *, cond_3D, bbox_tsdf, **kwargs):
        """Return positive and zero-null dictionaries for CFG inference."""
        del denoiser
        positive, negative = self._assemble_condition(cond, cond_3D, bbox_tsdf)
        return super().get_inference_cond(positive, neg_cond=negative, **kwargs)

    def vis_cond(self, cond, **kwargs):
        """Keep the established image-only snapshot visualization contract."""
        return {"image": {"value": cond, "type": "image"}}
