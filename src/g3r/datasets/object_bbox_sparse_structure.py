"""Target-object sparse-structure data with precomputed GenRecon conditioning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def perturbed_bbox_signed_distance(archive: dict[str, Any]) -> torch.Tensor:
    """Return the detector-OBB signed distance at every 16^3 latent cell.

    Distances are measured in the perturbed oriented detector box frame and
    divided by the side length of the final coverage cube.  Consequently the
    value is scale invariant: it is negative inside the detector box, zero on
    its surface, and positive outside.  Cells for which GenRecon has no valid
    scene/global condition are reset to the no-condition value of zero.

    New archives store this tensor directly.  The fallback keeps already
    completed v2 archives usable without recomputing their expensive latents.
    """
    conditioning = archive["conditioning"]
    stored = conditioning.get("perturbed_bbox_signed_distance_normalized_16")
    if stored is not None:
        distance = torch.as_tensor(stored, dtype=torch.float32).reshape(-1, 1)
    else:
        bbox = archive["provenance"]["bbox"]
        world = torch.as_tensor(
            archive["coordinates"]["world_cell_centers_m_16"], dtype=torch.float32
        ).reshape(-1, 3)
        center = torch.tensor(bbox["perturbed_center_xyz_m"], dtype=torch.float32)
        size = torch.tensor(bbox["perturbed_size_local_xyz_m"], dtype=torch.float32)
        rotation = torch.tensor(
            bbox["perturbed_rotation_matrix_local_to_world"], dtype=torch.float32
        )

        # Row-vector equivalent of R^T (world - center) for a column-vector
        # local-to-world rotation R.
        local_m = (world - center) @ rotation
        q = local_m.abs() - 0.5 * size
        outside = torch.linalg.vector_norm(torch.clamp_min(q, 0.0), dim=-1)
        inside = torch.clamp_max(q.amax(dim=-1), 0.0)
        cube_side_m = float(bbox["cube_side_m"])
        distance = ((outside + inside) / cube_side_m).reshape(-1, 1)

    valid = torch.as_tensor(
        conditioning["condition_valid_mask_16"], dtype=torch.bool
    ).reshape(-1)
    distance = distance.clone()
    distance[~valid] = float(conditioning.get("no_condition_value", 0.0))
    return distance.contiguous()


class ObjectBBoxConditionedSparseStructureLatent(Dataset):
    """Read the target-only SAGE object archives prepared by this repository.

    ``roots`` is a split JSONL file (train/val/test).  Each returned sample has:

    * ``x_0``: the scene-masked target-object SS latent, ``[8,16,16,16]``;
    * ``cond``: one object crop, ``[3,512,512]`` in RGB ``[0,1]``;
    * ``cond_3D``: interpolated GenRecon global feature, ``[4096,1024]``;
    * ``bbox_distance``: perturbed detector-box SDF, ``[4096,1]``.
    """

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
            raise FileNotFoundError(f"split manifest does not exist: {self.manifest}")
        self.rows = [
            json.loads(line)
            for line in self.manifest.read_text().splitlines()
            if line.strip()
        ]
        if not self.rows:
            raise ValueError(f"split manifest is empty: {self.manifest}")

        # The expected layout is <dataset>/splits/<split>.jsonl.
        self.dataset_root = self.manifest.parent.parent
        missing = []
        for row in self.rows:
            feature = self._feature_path(row)
            image = Path(row["image"])
            if not feature.is_file():
                missing.append(str(feature))
            if not image.is_file():
                missing.append(str(image))
        if missing and self.require_complete:
            preview = "\n".join(f"  - {path}" for path in missing[:10])
            raise FileNotFoundError(
                f"{len(missing)} required training files are missing. Finish the v2 "
                f"precompute before training. First missing paths:\n{preview}"
            )

    def _feature_path(self, row: dict[str, Any]) -> Path:
        explicit = row.get("precomputed")
        if explicit:
            return Path(explicit)
        return self.dataset_root / "features" / f"{row['sample_id']}.pt"

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        archive = torch.load(
            self._feature_path(row), map_location="cpu", weights_only=False
        )
        if int(archive.get("version", -1)) != 2:
            raise ValueError(
                f"{row['sample_id']}: expected target-only archive version 2, "
                f"got {archive.get('version')}"
            )

        x_0 = torch.as_tensor(
            archive["targets"][self.latent_key], dtype=torch.float32
        ).contiguous()
        cond_3d = torch.as_tensor(
            archive["conditioning"]["global_ss_condition_16_flat"]
        ).to(torch.float16).contiguous()
        bbox_distance = perturbed_bbox_signed_distance(archive)

        with Image.open(row["image"]) as image:
            image = image.convert("RGB")
            if image.size != (self.image_size, self.image_size):
                image = image.resize(
                    (self.image_size, self.image_size), Image.Resampling.LANCZOS
                )
            image_np = np.array(image, dtype=np.uint8, copy=True)
        cond = torch.from_numpy(image_np).permute(2, 0, 1).float().div_(255.0)

        expected_latent = (8, 16, 16, 16)
        if tuple(x_0.shape) != expected_latent:
            raise ValueError(
                f"{row['sample_id']}: latent shape {tuple(x_0.shape)} != {expected_latent}"
            )
        if tuple(cond_3d.shape) != (4096, 1024):
            raise ValueError(
                f"{row['sample_id']}: global condition shape {tuple(cond_3d.shape)} "
                "!= (4096, 1024)"
            )

        return {
            "x_0": x_0,
            "cond": cond,
            "cond_3D": cond_3d,
            "bbox_distance": bbox_distance,
        }

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  - Split manifest: {self.manifest}\n"
            f"  - Total objects: {len(self.rows)}\n"
            f"  - Target: {self.latent_key}\n"
            "  - BBox condition: perturbed OBB signed distance / final cube side"
        )
