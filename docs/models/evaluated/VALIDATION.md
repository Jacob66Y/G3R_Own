# Validation

33 CPU regressions passed, including physical box/crop transforms, exact triangle/envelope crops, input visibility, scene rigid ICP, metric thresholds, missing/empty results, SS support reduction and generated-condition fields. The evaluated SS, shape and texture model skeletons match every checkpoint key and tensor shape (1095/1094/1092 respectively). Fresh SHA256 scans of all three original checkpoint files match the registered identities.

Reduced-width SS and shape forward smoke checks passed on the available H100 with native64 spatial fields, finite outputs and unchanged sparse support. These use dense SDPA and the production sparse FlashAttention backend under BF16 autocast; sparse SDPA is not supported by this evaluated source snapshot. Full scene decoding, full-width sampling, real preparation assets and browser interaction were not exercised. The eight-GPU training check is blocked by one visible GPU.

Editable installation, wheel installation, lightweight help/configuration resolution and wheel/sdist exclusion checks passed. Detailed results are in validation.json. Existing deployed runs were not modified; AOSS access remained stopped.

The demo server imports19 routes without importing PyTorch. Mocked depth/detector/GenRecon worker dispatch confirms the configured interpreter and its own environment library prefix; no image worker was started. Shared prepared-field attachment is covered by a new immutable-file identity test.

Build from a clean checkout/build directory when switching model branches. Run `python tools/check_tree.py` and `python tools/check_distribution.py /path/to/release.whl` (also accepts the source archive) before distributing. The wheel check compares every packaged source/asset against the current branch to detect stale setuptools build files.

Reproduce the CPU suite in the compatible runtime: `ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa python -m pytest -q`.
