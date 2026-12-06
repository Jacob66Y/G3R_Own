# Project status

Personal repository: Jacob66Y/G3R_Own. Shared SG3X/G3R is fetch-only upstream.
Imported source: SG3X/G3R dev 1372041560bea29ecf5b5f5a8f722381e4eeda05.
Per-file import hashes and omitted large media are in upstream_import.json.

| Model | Maintained managed operations | Qualification |
| --- | --- | --- |
| evaluated observed9 | preparation, ordinary inference, result3/result4 chunk-first geometry, explicit evaluation | Exact historical checkpoint hashes retained; new adapter requires actual configured runtime/assets for fresh end-to-end qualification |
| Full14 concat | bbox/shape preparation and accepted SS/shape training launcher | Reference recipe/contract preserved; no new eight-GPU training result |
| Omega features | feature preparation, SSD staging, accepted SS/shape training launcher | Separate extraction/training environments; no new extraction/eight-GPU training result |

Full14/Omega inference and evaluation are unavailable. Evaluated historical training
recipes are archived reference material because exact training provenance is incomplete.

Management includes experiment manifests, typed TinyExp adapters, per-run committed source snapshots, source/input/run
records, failure/resume handling, comparison/promotion evidence, GitHub templates,
project-local hooks and CI. GPU/data jobs are not launched by ordinary CI. AOSS remains
stopped. The existing G3R and G3R-dev checkouts are not development targets for this setup.

Fresh validation results are recorded in docs/SETUP_VALIDATION.json when setup checks
finish. Imported docs/models/*/validation.json describe earlier validation and must
not be interpreted as reruns of the new pipeline.

Next scientific step: configure approved local/AFS paths, prepare one fixed development
scene with the evaluated checkpoint identities, run fresh inference and evaluation,
then record real evidence in exp0001_evaluated_baseline. Do not claim new model metrics
from help, planning, packaging or unit tests.

Fresh setup validation: 48 management/TinyExp tests and 16 selected scientific
contract tests passed. A real TinyExp-managed legacy 3D CPU evaluation completed
on a synthetic box fixture (cpu-evaluation-integration-r2); the first failed
launch is retained. This validates orchestration, not evaluated-checkpoint
inference or benchmark performance. One structural-mask test needs Open3D.

CI follow-up: the first hosted Research contracts run on 9411526 failed at
`python -m build --no-isolation` because wheel was absent from the job interpreter.
The CI fix explicitly installs build, setuptools>=68 and wheel together with the
management/test extras. In an isolated Python 3.10 environment, the original
missing-wheel failure was reproduced; after the fix all 41 Research contracts
tests, governance/checksum checks, both builds and both archive checks passed.
Hosted status is available in Actions; a source-branch fix is not merged into
main/dev automatically.
