# Omega extraction environment

Use two interpreters. The main GenRecon interpreter runs planning, DINO extraction, target encoding and training. Its fresh validation versions are in `validation-runtime.json`. DINO extraction uses the source Transformers DINOv3 implementation and local ViT-L/16 weights; it never downloads weights.

Set `paths.omega_python` to the existing Omega interpreter, preserving the interpreter path rather than resolving a virtualenv symlink. That interpreter needs a compatible PyTorch/CUDA build with BF16 GPU support, torchvision, NumPy, Pillow, einops and the dependencies imported by the pinned vendor tree. The consolidated parent supplies the G3R source and vendor directory through `PYTHONPATH`; there is no fallback to an old project checkout. This is a runtime contract, not a newly verified environment lockfile.

The pinned Omega-1B-512 checkpoint SHA256 is `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934`. Extraction replays the original joint frame group, image preprocessing, camera decoding and seed from the supplied ICP sidecar. Source hashes, RGB identities and raw camera reproduction must match. A different model or source cannot silently replace it.

The parent preparation worker creates private per-worker temporary and runtime cache directories under the new configured write root. Use `CUDA_CACHE_DISABLE=1` as in the accepted runtime. The source recipe uses two preparation nodes with up to eight worker processes each; actual node workers are launched only by an explicit `run` command. Extraction itself has not been rerun in this consolidation because the production scene/sidecar paths and matching Omega environment are not configured here.

Training uses the GenRecon environment and exactly eight GPUs, independent of the extraction interpreter. The accepted SSD backing and immutable staging rules are documented in `docs/MODEL.md`. AOSS remains blocked in both interpreters because importing G3R installs the cancellation guard.
