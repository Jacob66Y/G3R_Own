# Validation status

Fresh CPU checks: **45 tests passed, plus 8 parameterized subtests**, in the final complete suite. Coverage includes r3 preparation, exact feature layout and projection/interpolation parity, pixel maps, camera/ICP replay checks, QC masks, shape target reuse, paired stage readers, preparation receipts/resume/finalization, SSD staging, sampler quotas, released initializer merge, trainable aggregation and transformer/CNN gradients, and complete checkpoint/RNG resume contracts.

Both production-width models construct on the meta device with all parameters trainable, aggregator width9216 and injection width9344. The actual released SS/shape initializer keys, LoRA pairs and DINO aggregator expansion pass shape validation on that device; numerical merge is tested with CPU fixtures. Fresh initializer hashes are registered by `g3r checkpoint list`.

Both stages also passed a reduced GPU condition/transformer forward/backward and optimizer update with native64 bbox12, finite gradients through both aggregator MLPs, the CNN and transformer, and zero unconditional conditioning. This uses compact feature/backbone fixtures, not the production model width. `validation.json` records exact scope.

All supported CLI/backend help, configuration resolution, installed wheel entrypoints, source integrity and distribution exclusions are checked in the delivery report. The production extraction/scene replay, full-width GPU forward and eight-rank DDP run remain untested here: only one GPU is visible and matching extraction assets/environment are not configured. There is no inference/evaluation/demo implementation on this branch. No deployed run or AOSS operation was started.

Build from a clean checkout/build directory when switching model branches. Run `python tools/check_tree.py` and `python tools/check_distribution.py /path/to/release.whl` (also accepts the source archive) before distributing. The wheel check compares every packaged source/asset against the current branch to detect stale setuptools build files.

Reproduce the CPU suite in the compatible runtime: `ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa python -m pytest -q`.
