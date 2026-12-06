"""Target-object shape SLat data in the complete object-crop coordinate frame.

The spatial frame is always the final coverage-checked crop cube mapped to
``[-0.5, 0.5]^3``.  Only coordinates produced by encoding the aligned GT
target-object mesh are active.  Floor, walls, neighboring objects, and other
TSDF geometry in the same crop are deliberately absent from the shape target.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..modules.sparse import SparseTensor
from ..utils.data_utils import load_balanced_group_indices


class ObjectBBoxConditionedSLatShape(Dataset):
    """Load object-only shape latents and coordinate-aligned conditions.

    ``roots`` points to one of the prepared ``splits/*.jsonl`` manifests.  A
    sample contains variable-length GT target SLat coordinates and features,
    a shape-stage GenRecon global feature and perturbed-box signed distance at
    every active coordinate, plus the existing object-centric RGB crop.

    Shape features are normalized with the released TRELLIS/GenRecon mean and
    standard deviation before becoming flow-matching target ``x_0``.  The
    custom collator constructs three SparseTensors with exactly identical
    coordinates: target features, global condition, and bbox distance.
    """

    def __init__(
        self,
        roots: str,
        *,
        image_size: int = 512,
        resolution: int = 512,
        normalization: dict[str, list[float]],
        require_complete: bool = True,
    ) -> None:
        super().__init__()
        self.manifest = Path(roots).expanduser().resolve()
        self.image_size = int(image_size)
        self.resolution = int(resolution)
        self.slat_resolution = self.resolution // 16
        self.require_complete = bool(require_complete)
        self.value_range = (0.0, 1.0)

        if self.resolution not in (512, 1024):
            raise ValueError(f"unsupported shape output resolution: {self.resolution}")
        if not self.manifest.is_file():
            raise FileNotFoundError(f"split manifest does not exist: {self.manifest}")
        self.rows = [
            json.loads(line)
            for line in self.manifest.read_text().splitlines()
            if line.strip()
        ]
        if not self.rows:
            raise ValueError(f"split manifest is empty: {self.manifest}")

        self.dataset_root = self.manifest.parent.parent
        self.mean = torch.tensor(normalization["mean"], dtype=torch.float32).reshape(1, -1)
        self.std = torch.tensor(normalization["std"], dtype=torch.float32).reshape(1, -1)
        if tuple(self.mean.shape) != (1, 32) or tuple(self.std.shape) != (1, 32):
            raise ValueError("shape SLat normalization must contain 32 means and 32 standard deviations")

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
                f"{len(missing)} required shape-training files are missing. "
                f"Finish preprocessing first. First missing paths:\n{preview}"
            )

        # Used by SparseFlowMatchingTrainer's load-balanced sampler/collator.
        self.loads = [int(row.get("shape_slat_tokens", 0)) for row in self.rows]

    def _feature_path(self, row: dict[str, Any]) -> Path:
        explicit = row.get("precomputed")
        if explicit:
            return Path(explicit)
        return self.dataset_root / "features" / f"{row['sample_id']}.pt"

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        archive = torch.load(self._feature_path(row), map_location="cpu", weights_only=False)
        if int(archive.get("version", -1)) != 1:
            raise ValueError(
                f"{row['sample_id']}: expected shape archive version 1, got {archive.get('version')}"
            )

        coords = torch.as_tensor(
            archive["target"]["shape_slat_coords_32"], dtype=torch.int32
        ).contiguous()
        raw_feats = torch.as_tensor(
            archive["target"]["shape_slat_feats_32x32"], dtype=torch.float32
        ).contiguous()
        feats = ((raw_feats - self.mean) / self.std).contiguous()
        cond_3d = torch.as_tensor(
            archive["conditioning"]["global_shape_condition_at_active_coords"],
            dtype=torch.float16,
        ).contiguous()
        bbox_distance = torch.as_tensor(
            archive["conditioning"]["perturbed_bbox_signed_distance_at_active_coords"],
            dtype=torch.float32,
        ).reshape(-1, 1).contiguous()

        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"{row['sample_id']}: coords must be [N,3], got {tuple(coords.shape)}")
        n_tokens = coords.shape[0]
        if n_tokens == 0:
            raise ValueError(f"{row['sample_id']}: GT object produced no active shape tokens")
        if tuple(raw_feats.shape) != (n_tokens, 32):
            raise ValueError(f"{row['sample_id']}: shape features must be [N,32]")
        if tuple(cond_3d.shape) != (n_tokens, 1024):
            raise ValueError(f"{row['sample_id']}: global condition must be [N,1024]")
        if tuple(bbox_distance.shape) != (n_tokens, 1):
            raise ValueError(f"{row['sample_id']}: bbox distance must be [N,1]")
        if int(coords.min()) < 0 or int(coords.max()) >= self.slat_resolution:
            raise ValueError(
                f"{row['sample_id']}: active coordinates exceed [0,{self.slat_resolution - 1}]"
            )

        with Image.open(row["image"]) as image:
            image = image.convert("RGB")
            if image.size != (self.image_size, self.image_size):
                image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
            image_np = np.array(image, dtype=np.uint8, copy=True)
        cond = torch.from_numpy(image_np).permute(2, 0, 1).float().div_(255.0)

        return {
            "coords": coords,
            "feats": feats,
            "cond_3D_feats": cond_3d,
            "bbox_distance_feats": bbox_distance,
            "cond": cond,
        }

    @staticmethod
    def collate_fn(batch: list[dict[str, torch.Tensor]], split_size: int | None = None):
        """Pack variable-token objects while preserving exact row alignment."""
        if split_size is None:
            groups = [list(range(len(batch)))]
        else:
            groups = load_balanced_group_indices(
                [item["coords"].shape[0] for item in batch], split_size
            )

        packs = []
        for group in groups:
            selected = [batch[index] for index in group]
            batched_coords = []
            layouts = []
            start = 0
            for batch_index, item in enumerate(selected):
                n_tokens = item["coords"].shape[0]
                batch_column = torch.full((n_tokens, 1), batch_index, dtype=torch.int32)
                batched_coords.append(torch.cat([batch_column, item["coords"]], dim=1))
                layouts.append(slice(start, start + n_tokens))
                start += n_tokens
            coords = torch.cat(batched_coords, dim=0)

            def make_sparse(feature_key: str) -> SparseTensor:
                values = torch.cat([item[feature_key] for item in selected], dim=0)
                result = SparseTensor(feats=values, coords=coords)
                result._shape = torch.Size([len(selected), values.shape[-1]])
                result.register_spatial_cache("layout", layouts)
                return result

            x_0 = make_sparse("feats")
            cond_3d = make_sparse("cond_3D_feats")
            bbox_distance = make_sparse("bbox_distance_feats")
            if not torch.equal(x_0.coords, cond_3d.coords) or not torch.equal(x_0.coords, bbox_distance.coords):
                raise RuntimeError("collation changed condition coordinate alignment")
            packs.append(
                {
                    "x_0": x_0,
                    "cond": torch.stack([item["cond"] for item in selected]),
                    "cond_3D": cond_3d,
                    "bbox_distance": bbox_distance,
                }
            )
        return packs[0] if split_size is None else packs

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  - Split manifest: {self.manifest}\n"
            f"  - Total objects: {len(self.rows)}\n"
            f"  - Full crop frame: [-0.5,0.5]^3 at output resolution {self.resolution}\n"
            "  - Active support: aligned GT target object only\n"
            "  - Conditions: crop DINO + shape-stage global feature + perturbed OBB distance"
        )
