from __future__ import annotations

from pathlib import Path

import numpy as np


def stem_sort_key(stem: str) -> tuple[int, int | str]:
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


def find_intrinsics_path(scene_path: str | Path) -> Path:
    scene_path = Path(scene_path)
    candidates = (
        scene_path / "intrinsic" / "intrinsic_color.txt",
        scene_path / "intrinsic_color.txt",
        scene_path / "intrinsic" / "intrinsics_color.txt",
        scene_path / "intrinsics_color.txt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find ScanNet color intrinsics under {scene_path}")


def load_intrinsics(path: str | Path) -> np.ndarray:
    matrix = np.loadtxt(path).astype(np.float32)
    if matrix.shape == (4, 4):
        return matrix[:3, :3]
    if matrix.shape == (3, 3):
        return matrix
    raise ValueError(f"Unsupported intrinsics shape at {path}: {matrix.shape}")


def find_mesh_path(scene_path: str | Path) -> Path:
    scene_path = Path(scene_path)
    scene_id = scene_path.name
    candidates = (
        scene_path / f"{scene_id}_vh_clean_2.ply",
        scene_path / f"{scene_id}_vh_clean.ply",
        scene_path / f"{scene_id}_vh_clean_2.labels.ply",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find ScanNet mesh under {scene_path}")


def metadata_path(scene_path: str | Path) -> Path | None:
    scene_path = Path(scene_path)
    candidate = scene_path / f"{scene_path.name}.txt"
    return candidate if candidate.is_file() else None


def load_axis_alignment(scene_path: str | Path) -> np.ndarray:
    path = metadata_path(scene_path)
    if path is None:
        return np.eye(4, dtype=np.float32)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("axisAlignment"):
                continue
            _, values = line.split("=", 1)
            parts = values.strip().split()
            if len(parts) != 16:
                raise ValueError(f"Expected 16 axisAlignment values in {path}, found {len(parts)}")
            return np.asarray([float(part) for part in parts], dtype=np.float32).reshape(4, 4)

    return np.eye(4, dtype=np.float32)


def iter_color_pose_frames(scene_path: str | Path) -> list[tuple[str, Path, Path]]:
    scene_path = Path(scene_path)
    color_dir = scene_path / "color"
    pose_dir = scene_path / "pose"
    if not color_dir.is_dir():
        raise FileNotFoundError(f"ScanNet color directory not found: {color_dir}")
    if not pose_dir.is_dir():
        raise FileNotFoundError(f"ScanNet pose directory not found: {pose_dir}")

    color_by_stem: dict[str, Path] = {}
    for path in color_dir.iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            color_by_stem[path.stem] = path

    frames: list[tuple[str, Path, Path]] = []
    for stem in sorted(color_by_stem, key=stem_sort_key):
        pose_path = pose_dir / f"{stem}.txt"
        if pose_path.is_file():
            frames.append((stem, color_by_stem[stem], pose_path))

    if not frames:
        raise FileNotFoundError(f"No matching ScanNet color/pose frames found under {scene_path}")
    return frames
