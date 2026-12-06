# Validation status

Fresh validation: **27 tests passed**. These cover native64 bbox geometry and crop invariance, TSDF/observation channel contracts, a temporary sample through preparation/resume/finalization and all three depth readers, explicit frozen shape preparation plans, the accepted global64 recipe, three-source and object/chunk quotas across eight simulated ranks, sampler resume, SS/shape forward/backward, initializer merge validation, and optimizer/scheduler/EMA resume. The forward/backward tests use reduced widths; both production-width models were separately constructed on the PyTorch meta device with all parameters trainable and concat input width1152.

CLI help, configuration resolution, integrity, wheel/source archive contents and installed-wheel entrypoints are checked separately in the delivery report. `validation.json` records scope and limitations. Runtime versions are recorded in `environments/validation-runtime.json`.

Both original released initializer SHA256 identities were freshly verified; their full-width backbone tensor shapes and150 LoRA pairs per stage pass strict merge validation on the meta device. Numerical merge and resume are covered by CPU fixtures. Dataset preparation, full-width GPU execution and eight-GPU training were not run. One CUDA device is visible; the accepted training recipe requires eight. Tests of checkpoint keys and resume use representative fixtures; they do not establish equivalence of a newly trained checkpoint. Inference, evaluation and demo are explicitly unavailable. No production run or AOSS operation was started.

Reduced SS and shape models also passed two GPU optimizer updates with native14x64^3 conditions, finite outputs/gradients for all parameters and preserved sparse support. These are single-GPU smoke fixtures, not a production-width/global64 training run.

Reproduce the CPU suite in the compatible runtime: `ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa python -m pytest -q`.

Build from a clean checkout/build directory when switching model branches. Run `python tools/check_tree.py` and `python tools/check_distribution.py /path/to/release.whl` (also accepts the source archive) before distributing. The wheel check compares every packaged source/asset against the current branch to detect stale setuptools build files.
