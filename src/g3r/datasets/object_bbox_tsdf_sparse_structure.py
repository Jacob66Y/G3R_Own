"""Target-only SS latents with proposed bbox and projective-TSDF condition."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ObjectBBoxTSDFConditionedSparseStructureLatent(Dataset):
    """Load the isolated eight-channel 32^3 spatial-condition experiment.

    The clean endpoint is the frozen GT target-object SS latent.  The image and
    global 3D GenRecon conditions are unchanged.  ``bbox_tsdf`` contains seven
    proposed bbox channels and one full-region projective TSDF channel; it does
    not expose any boundary, other-box validity, observation-validity, or
    free-space channel.
    """

    feature_order = (
        "target_relative_x",
        "target_relative_y",
        "target_relative_z",
        "target_perturbed_bbox_sdf_normalized",
        "target_membership",
        "nearest_other_perturbed_bbox_sdf_normalized",
        "nearest_other_membership",
        "projective_tsdf",
    )

    def __init__(
        self,
        roots: str,
        *,
        image_size: int = 512,
        latent_key: str = "ss_latent_scene_masked",
        require_complete: bool = True,
    ) -> None:
        super().__init__()
        self.manifest = Path(roots).expanduser().resolve()
        self.image_size = int(image_size)
        self.latent_key = latent_key
        self.require_complete = bool(require_complete)
        self.value_range = (0.0, 1.0)
        if not self.manifest.is_file():
            raise FileNotFoundError(self.manifest)
        self.rows = [
            json.loads(line) for line in self.manifest.read_text().splitlines() if line.strip()
        ]
        if not self.rows:
            raise ValueError(f"empty manifest: {self.manifest}")
        missing = []
        for row in self.rows:
            if self.require_complete and not bool(row.get("precompute_complete", True)):
                missing.append(f"incomplete:{row['sample_id']}")
            if not Path(row["precomputed"]).is_file():
                missing.append(row["precomputed"])
            if not Path(row["image"]).is_file():
                missing.append(row["image"])
        if missing and self.require_complete:
            raise FileNotFoundError(
                f"{len(missing)} bbox+TSDF inputs missing; first entries:\n" + "\n".join(missing[:10])
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one target latent and its three condition sources."""
        row = self.rows[index]
        # Each archive is about 10 MB because it also retains the frozen global
        # feature. Memory mapping prevents multi-worker loading from creating
        # avoidable host-memory spikes while preserving ordinary tensor access.
        archive = torch.load(
            row["precomputed"], map_location="cpu", weights_only=False, mmap=True
        )
        if int(archive.get("version", -1)) != 4:
            raise ValueError(f"{row['sample_id']}: expected bbox+TSDF archive version 4")
        metadata = archive.get("provenance", {}).get("bbox7_tsdf_condition", {})
        if metadata.get("feature_order") != list(self.feature_order):
            raise ValueError(f"{row['sample_id']}: spatial feature order mismatch")
        x_0 = torch.as_tensor(archive["targets"][self.latent_key], dtype=torch.float32).contiguous()
        cond_3d = torch.as_tensor(
            archive["conditioning"]["global_ss_condition_16_flat"], dtype=torch.float16
        ).contiguous()
        bbox_tsdf = torch.as_tensor(
            archive["conditioning"]["bbox7_tsdf_condition_32"], dtype=torch.float32
        ).contiguous()
        with Image.open(row["image"]) as image:
            image = image.convert("RGB")
            if image.size != (self.image_size, self.image_size):
                image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
            image_array = np.array(image, dtype=np.uint8, copy=True)
        cond = torch.from_numpy(image_array).permute(2, 0, 1).float().div_(255.0)
        expected = {
            "x_0": (8, 16, 16, 16),
            "cond_3D": (4096, 1024),
            "bbox_tsdf": (8, 32, 32, 32),
            "cond": (3, self.image_size, self.image_size),
        }
        values = {"x_0": x_0, "cond": cond, "cond_3D": cond_3d, "bbox_tsdf": bbox_tsdf}
        actual = {key: tuple(value.shape) for key, value in values.items()}
        if actual != expected:
            raise ValueError(f"{row['sample_id']}: shape contract mismatch {actual} != {expected}")
        if not all(torch.isfinite(value).all() for value in values.values()):
            raise ValueError(f"{row['sample_id']}: non-finite training tensor")
        if float(bbox_tsdf[4].min()) < 0 or float(bbox_tsdf[4].max()) > 1:
            raise ValueError(f"{row['sample_id']}: target membership outside [0,1]")
        if float(bbox_tsdf[6].min()) < 0 or float(bbox_tsdf[6].max()) > 1:
            raise ValueError(f"{row['sample_id']}: other membership outside [0,1]")
        if float(bbox_tsdf[7].min()) < -1 or float(bbox_tsdf[7].max()) > 1:
            raise ValueError(f"{row['sample_id']}: D_TSDF outside [-1,1]")
        return values

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  - Split manifest: {self.manifest}\n"
            f"  - Total objects: {len(self.rows)}\n"
            f"  - Target: {self.latent_key}\n"
            "  - Spatial condition: 7 proposed perturbed-box channels + D_TSDF at 32^3\n"
            "  - Excluded: boundary, v-, V_obs, and F_free"
        )
