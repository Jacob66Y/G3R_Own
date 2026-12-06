"""Conditioning mixin shared by target-object structure and shape training."""

from __future__ import annotations

from typing import Union

import torch
from PIL import Image

from ....modules import sparse as sp
from ....utils import dist_utils
from .image_conditioned import DinoV3FeatureExtractor


class PrecomputedObjectBBoxConditionedMixin:
    """Combine crop DINO tokens, global 3D features, and detector-box SDF.

    Unlike GenRecon's room-chunk trainer, the 3D feature has already been
    projected and trilinearly interpolated during dataset preparation: onto a
    dense 16^3 grid for sparse structure, or onto the GT-active sparse 32^3
    coordinates for shape SLat.  The 2D branch remains identical: DINOv3 patch
    tokens from the supplied 512x512 RGB crop are used as cross-attention
    context.  Classifier-free dropout zeros all three branches together.
    """

    def __init__(self, *args, image_cond_model: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_cond_model_config = image_cond_model
        self.image_cond_model = None

    def _init_image_cond_model(self) -> None:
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
        if self.image_cond_model is None:
            self._init_image_cond_model()
        return self.image_cond_model(image)

    @staticmethod
    def _negative_condition(condition: dict) -> dict:
        """Create CFG-negative conditions without changing sparse support.

        Dense sparse-structure conditions are ordinary tensors.  Shape-stage
        global and bbox conditions are SparseTensors whose coordinates must be
        preserved, so only their feature rows are zeroed.
        """
        negative = {}
        for key, value in condition.items():
            if isinstance(value, sp.SparseTensor):
                negative[key] = value.replace(torch.zeros_like(value.feats))
            else:
                negative[key] = torch.zeros_like(value)
        return negative

    def _assemble_condition(
        self,
        cond: torch.Tensor,
        cond_3D: Union[torch.Tensor, sp.SparseTensor],
        bbox_distance: Union[torch.Tensor, sp.SparseTensor],
    ) -> tuple[dict, dict]:
        if cond.ndim != 4:
            raise ValueError(f"object crop must be [B,3,H,W], got {tuple(cond.shape)}")
        cond_2d = self.encode_image(cond)
        positive = {
            "cond_2D": cond_2d,
            "cond_3D": cond_3D,
            "bbox_distance": bbox_distance,
        }
        return positive, self._negative_condition(positive)

    def get_cond(
        self,
        denoiser,
        cond,
        *,
        cond_3D,
        bbox_distance,
        **kwargs,
    ):
        positive, negative = self._assemble_condition(cond, cond_3D, bbox_distance)
        if getattr(self, "_object_bbox_validation_mode", False):
            # Best-checkpoint validation measures the fully conditioned model;
            # classifier-free dropout is a training augmentation only.
            return positive
        return super().get_cond(positive, neg_cond=negative, **kwargs)

    def get_inference_cond(
        self,
        denoiser,
        cond,
        *,
        cond_3D,
        bbox_distance,
        **kwargs,
    ):
        positive, negative = self._assemble_condition(cond, cond_3D, bbox_distance)
        return super().get_inference_cond(positive, neg_cond=negative, **kwargs)

    def vis_cond(self, cond, **kwargs):
        return {"image": {"value": cond, "type": "image"}}


class PrecomputedObjectMultiBBoxSoftConditionedMixin:
    """Combine crop DINO, scene-global 3D features, and four soft bbox values.

    The four values at every dense 16^3 cell are target membership, nearest
    non-target membership, target-boundary proximity, and non-target-boundary
    proximity.  Classifier-free dropout zeros image, global, and bbox features
    together so training and guided inference share the same null condition.
    """

    def __init__(self, *args, image_cond_model: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_cond_model_config = image_cond_model
        self.image_cond_model = None

    def _init_image_cond_model(self) -> None:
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
        """Encode the one object crop per batch item into DINO patch tokens."""
        if self.image_cond_model is None:
            self._init_image_cond_model()
        return self.image_cond_model(image)

    @staticmethod
    def _negative_condition(condition: dict) -> dict:
        """Build the joint unconditional branch by zeroing all three sources."""
        return {key: torch.zeros_like(value) for key, value in condition.items()}

    def _assemble_condition(
        self,
        cond: torch.Tensor,
        cond_3D: torch.Tensor,
        bbox_soft: torch.Tensor,
    ) -> tuple[dict, dict]:
        """Validate and assemble dense conditions without spatial resampling."""
        if cond.ndim != 4:
            raise ValueError(f"object crop must be [B,3,H,W], got {tuple(cond.shape)}")
        if cond_3D.ndim != 3 or cond_3D.shape[-1] != 1024:
            raise ValueError(f"global condition must be [B,4096,1024], got {tuple(cond_3D.shape)}")
        if tuple(bbox_soft.shape[:2]) != tuple(cond_3D.shape[:2]) or bbox_soft.shape[-1] != 4:
            raise ValueError(
                f"bbox_soft must align with cond_3D as [B,4096,4], got {tuple(bbox_soft.shape)}"
            )
        positive = {
            "cond_2D": self.encode_image(cond),
            "cond_3D": cond_3D,
            "bbox_soft": bbox_soft,
        }
        return positive, self._negative_condition(positive)

    def get_cond(
        self,
        denoiser,
        cond,
        *,
        cond_3D,
        bbox_soft,
        bbox_distance=None,
        **kwargs,
    ):
        """Provide fully conditioned validation and joint-CFG training inputs."""
        del denoiser, bbox_distance
        positive, negative = self._assemble_condition(cond, cond_3D, bbox_soft)
        if getattr(self, "_object_bbox_validation_mode", False):
            return positive
        return super().get_cond(positive, neg_cond=negative, **kwargs)

    def get_inference_cond(
        self,
        denoiser,
        cond,
        *,
        cond_3D,
        bbox_soft,
        bbox_distance=None,
        **kwargs,
    ):
        """Return matched positive/negative dictionaries for CFG sampling."""
        del denoiser, bbox_distance
        positive, negative = self._assemble_condition(cond, cond_3D, bbox_soft)
        return super().get_inference_cond(positive, neg_cond=negative, **kwargs)

    def vis_cond(self, cond, **kwargs):
        """Retain the existing image-only trainer preview contract."""
        return {"image": {"value": cond, "type": "image"}}
