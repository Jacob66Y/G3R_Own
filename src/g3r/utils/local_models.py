from __future__ import annotations

import os
from pathlib import Path


DEFAULT_LOCAL_MODEL_ROOT = Path(os.environ.get("GENRECON_LOCAL_MODEL_ROOT", "/mnt/afs/yangjiarui/models"))


def _candidate_prefixes(model_ref: str, local_root: Path) -> list[Path]:
    ref = model_ref.rstrip("/")
    name = ref.split("/")[-1]
    candidates = [
        local_root / "genrecon" / ref,
    ]
    if "/ckpts/" in ref:
        repo, ckpt = ref.split("/ckpts/", 1)
        candidates.append(local_root / "genrecon" / repo / "ckpts" / ckpt)
        candidates.append(local_root / "trellis" / ckpt / "ckpts" / ckpt)
    candidates.append(local_root / "genrecon" / name)
    candidates.append(local_root / "trellis" / name / "ckpts" / name)
    return candidates


def resolve_local_model_ref(model_ref: str, *, local_root: str | os.PathLike | None = None) -> str:
    """Map known remote model ids to local files/folders when available."""
    if not model_ref:
        return model_ref
    ref_path = Path(model_ref)
    if ref_path.exists() or Path(f"{model_ref}.json").exists() or Path(f"{model_ref}.safetensors").exists():
        return model_ref

    root = Path(local_root) if local_root is not None else DEFAULT_LOCAL_MODEL_ROOT
    for candidate in _candidate_prefixes(model_ref, root):
        if candidate.exists() or Path(f"{candidate}.json").exists() or Path(f"{candidate}.safetensors").exists():
            return str(candidate)
    return model_ref


def resolve_local_model_file(
    model_ref: str,
    suffix: str = ".safetensors",
    *,
    local_root: str | os.PathLike | None = None,
) -> str:
    resolved = resolve_local_model_ref(model_ref, local_root=local_root)
    path = Path(resolved)
    if path.is_file():
        return str(path)
    suffixed = Path(f"{resolved}{suffix}")
    if suffixed.is_file():
        return str(suffixed)
    return resolved


def resolve_transformers_model_dir(model_name: str, *, local_root: str | os.PathLike | None = None) -> str:
    return resolve_local_model_ref(model_name, local_root=local_root)
