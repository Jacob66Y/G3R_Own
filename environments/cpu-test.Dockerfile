# CPU regression / packaging environment for all G3R models.
#
# Base: local g3x:workspace (Python 3.12, PyTorch 2.13.0+cu129, NumPy, SciPy,
# Pillow, safetensors, trimesh, einops, tqdm, PyYAML, pytest, setuptools).
# The source tree is NOT baked in; mount the checkout read-only at /src.
#
#   docker build -t g3r-cpu-test:2026-12-06 -f environments/cpu-test.Dockerfile environments
#   docker run --rm --network none -v "$PWD":/src:ro g3r-cpu-test:2026-12-06
#
# GPU kernels (spconv, flash-attn, flex-gemm, o-voxel) are intentionally absent;
# tests run with ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa as documented in
# docs/models/*/VALIDATION.md.
FROM g3x:workspace@sha256:4eb4850f90c0a6deb2a3ba161270b28763459b36facd7004e39dbdd9ab9a8706

RUN python -m pip install --no-cache-dir \
        easydict==1.13 \
        plyfile==1.1.4 \
        transformers==4.57.3 \
        open3d==0.19.0 \
        build==1.3.0

RUN python -m pip install --no-cache-dir \
        TinyExp==0.1.4

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/src/src \
    ATTN_BACKEND=sdpa \
    SPARSE_ATTN_BACKEND=sdpa \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /src
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]
