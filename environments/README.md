# Environments

The CLI and JSON configuration inspection require only Python 3.10+. Install with `python -m pip install -e .`; add `[config]` for YAML. Model execution uses the original CUDA environment, rather than allowing pip to replace CUDA libraries.

The backbone requires PyTorch, NumPy, SciPy, Pillow, safetensors, easydict, einops, transformers, trimesh, plyfile and tqdm. Geometry/decoding additionally require the compatible compiled spconv, flash-attn, nvdiffrast, diff-gaussian-rasterization and o-voxel dependencies used by the source runtime. Inspect the branch environment manifests before preparing a CUDA environment; compatibility depends on the PyTorch/CUDA build.

Full training recipes require eight visible CUDA GPUs with the original memory capacity. Smoke mode still constructs the full model and global batch64; it is not a small CPU substitute. Extraction of VGGT-Omega uses a separately configured interpreter (`omega_python`) and the pinned vendored source tree, while aggregation/training runs in the GenRecon environment. No model weights or runtime environments are bundled.

Use `g3r doctor` without CUDA loading, or `g3r doctor --hardware` to probe the installed PyTorch CUDA backend explicitly. Existing deployed environments and run contracts are not modified.

`validation-runtime.json` records the existing environment used for fresh verification; it is an observation, not a portable lockfile. Reuse compatible compiled dependencies rather than installing that list blindly.
