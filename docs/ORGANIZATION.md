# Personal project organization

- src/g3r: reusable model/data/preparation/training/inference/evaluation components.
- src/g3r/research: dependency-light planning, provenance, execution, resume and promotion.
- src/g3r/experiments and tinyexp/: typed TinyExp entries; algorithms stay in existing backends.
- experiments/: committed questions, hypotheses, recipes, run references and conclusions.
- configs/research/: portable asset and backend-config templates; private copies are ignored.
- docs/WORKFLOW.md: daily process and scientific promotion rules.
- docs/PROJECT_STATUS.md and SETUP_VALIDATION.json: supported operations and fresh validation.
- docs/models/: inherited per-model contracts and historical validation.
- .github/: issue/PR templates, automatic CPU management checks and manual archive build.
- .githooks/: project-local push destination guard, installed with tools/bootstrap_research.py.
- local_only/: ignored private paths, raw management records and scratch outputs.

Import identities are recorded in docs/upstream_import.json. The shared history
ancestor is retained. Large shared page/demo media and ignored historical archives
were not copied. Existing shared and original checkouts preserve their content.
AOSS operations remain stopped. Read AGENTS.md before project work.
