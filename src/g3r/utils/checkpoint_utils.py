"""Committed checkpoint bundles with integrity verification and safe retention."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable


MANIFEST_PATTERN = re.compile(r"^checkpoint_step(\d{7})\.json$")


def sha256_file(path: Path, chunk_size: int = 16 << 20) -> str:
    """Compute a streaming SHA-256 without loading a checkpoint into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def manifest_path(checkpoint_dir: Path, step: int) -> Path:
    return checkpoint_dir / f"checkpoint_step{step:07d}.json"


def write_integrity_manifest(
    checkpoint_dir: Path,
    step: int,
    filenames: Iterable[str],
) -> Path:
    """Hash a complete bundle and atomically publish its commit manifest."""
    checkpoint_dir = checkpoint_dir.resolve()
    records = {}
    for filename in filenames:
        if Path(filename).name != filename:
            raise ValueError(f"checkpoint filename must be a basename: {filename}")
        path = checkpoint_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint bundle member is missing: {path}")
        records[filename] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    payload = {
        "format_version": 1,
        "step": int(step),
        "files": records,
    }
    destination = manifest_path(checkpoint_dir, step)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    return destination


def verify_integrity_manifest(
    checkpoint_dir: Path,
    step: int,
    required_filenames: Iterable[str],
) -> tuple[bool, str]:
    """Verify manifest structure, required members, sizes, and SHA-256 hashes."""
    checkpoint_dir = checkpoint_dir.resolve()
    path = manifest_path(checkpoint_dir, step)
    if not path.is_file():
        return False, f"missing integrity manifest {path.name}"
    try:
        payload = json.loads(path.read_text())
    except Exception as error:
        return False, f"cannot read {path.name}: {error!r}"
    if payload.get("format_version") != 1:
        return False, f"unsupported manifest format in {path.name}"
    if payload.get("step") != int(step):
        return False, f"step mismatch in {path.name}"
    records = payload.get("files")
    if not isinstance(records, dict):
        return False, f"invalid files table in {path.name}"

    for filename in required_filenames:
        if Path(filename).name != filename:
            return False, f"unsafe required filename: {filename}"
        record = records.get(filename)
        if not isinstance(record, dict):
            return False, f"{filename} absent from {path.name}"
        member = checkpoint_dir / filename
        if not member.is_file():
            return False, f"missing bundle member {filename}"
        actual_size = member.stat().st_size
        if actual_size != record.get("size_bytes"):
            return False, f"size mismatch for {filename}"
        if sha256_file(member) != record.get("sha256"):
            return False, f"SHA-256 mismatch for {filename}"
    return True, "ok"


def committed_steps(checkpoint_dir: Path) -> list[int]:
    """List steps with published integrity manifests."""
    if not checkpoint_dir.is_dir():
        return []
    steps = []
    for path in checkpoint_dir.iterdir():
        match = MANIFEST_PATTERN.match(path.name)
        if match:
            steps.append(int(match.group(1)))
    return sorted(steps)


def prune_checkpoint_bundles(
    checkpoint_dir: Path,
    *,
    keep_last: int,
    keep_every_steps: int,
) -> list[int]:
    """Delete old committed bundles while preserving recent and milestone steps.

    A bundle manifest is deleted last, so an interruption can never leave a
    partially deleted bundle looking committed to auto-resume.
    """
    if keep_last < 1:
        raise ValueError("keep_last must be at least 1")
    if keep_every_steps < 1:
        raise ValueError("keep_every_steps must be at least 1")
    checkpoint_dir = checkpoint_dir.resolve()
    steps = committed_steps(checkpoint_dir)
    keep = set(steps[-keep_last:])
    keep.update(step for step in steps if step % keep_every_steps == 0)
    removed = []
    for step in steps:
        if step in keep:
            continue
        manifest = manifest_path(checkpoint_dir, step)
        try:
            payload = json.loads(manifest.read_text())
            filenames = list(payload["files"])
        except Exception:
            # A malformed manifest is not safe to use as a deletion recipe.
            continue
        if any(Path(name).name != name for name in filenames):
            continue
        for filename in filenames:
            member = checkpoint_dir / filename
            if member.exists():
                member.unlink()
        manifest.unlink()
        removed.append(step)
    return removed
