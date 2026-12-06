"""Map the release weights into the absolute paths used by the frozen runtime."""
from pathlib import Path

root = Path("/g3r/weights")
if not (root / "mnt").is_dir():
    raise RuntimeError(f"Mount the GenRecon release weights at {root}")
files = [
    source for source in (root / "mnt").rglob("*")
    if not source.is_dir() and ".cache" not in source.parts
]
if not files:
    raise RuntimeError(f"No GenRecon weights in {root}")
for source in files:
    if not source.is_file():
        raise RuntimeError(f"Release weight is unreadable: {source}")
    target = Path("/") / source.relative_to(root)
    if target.is_symlink() and target.readlink() == source:
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    target.symlink_to(source)
