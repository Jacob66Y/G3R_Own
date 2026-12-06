"""Standalone extracted preparation helpers; historical CLI deliberately omitted."""
from __future__ import annotations
import torch


def global_grid_layout(relative_translations: list[torch.Tensor], resolution: int):
    """Mirror the pipeline's exact global lattice layout without approximation."""
    rel = torch.stack([translation.float() for translation in relative_translations])
    mins = rel.min(dim=0).values
    maxs = rel.max(dim=0).values
    offsets = ((rel - mins) * resolution).round().long()
    dims = tuple((((maxs - mins) * resolution).round().long() + resolution).tolist())
    return offsets, dims, mins
