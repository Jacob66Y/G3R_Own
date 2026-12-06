# G3R Own

Jacob's research workspace for G3R. Explore and validate ideas here; publish only
reviewed changes to the shared [SG3X/G3R](https://github.com/SG3X/G3R) project.

Start with [AGENTS.md](AGENTS.md), [the workflow](docs/WORKFLOW.md) and
[current support/validation](docs/PROJECT_STATUS.md). The original shared checkout
and its active work remain separate. Existing shared model branches are preserved.

## Setup

```bash
python -m pip install -e '.[config,test]'
python -m pip install -r environments/research.txt
python tools/bootstrap_research.py
python -m g3r research --help
```

Use a compatible separate model/CUDA runtime for execution; the setup above does
not replace compiled model dependencies. Copy configs/research/paths.example.yaml
to ignored local_only/paths.local.yaml and configure approved local/AFS/SSD assets.
The evaluated checkpoints, source data and render dependencies are not bundled.

## Reference experiments

| Experiment | Pipeline | Scope |
| --- | --- | --- |
| [exp0001](experiments/exp0001_evaluated_baseline) | Evaluated observed9: SS-U06 100k, SH-U105 800k, compatible texture | Preparation, ordinary inference, result3/result4 geometry, explicit evaluation |
| [exp0002](experiments/exp0002_full14_reference) | Full14 concat full fine-tuning | Existing bbox/shape preparation and accepted SS/shape training |
| [exp0003](experiments/exp0003_omega_reference) | DINO + VGGT-Omega features | Existing feature preparation, SSD staging and accepted SS/shape training |

Observed9 means nine total channels including TSDF/observation. Full14/Omega
inference/evaluation are explicitly unsupported. Historical checkpoint validation
does not imply a new full GPU pipeline run. See PROJECT_STATUS.md for exact limits.

## Plan, run and inspect

```bash
g3r research plan --recipe experiments/exp0001_evaluated_baseline/prepare.recipe.json --paths local_only/paths.local.yaml
# After checking the plan and committing execution code:
g3r research run --recipe experiments/exp0001_evaluated_baseline/prepare.recipe.json --paths local_only/paths.local.yaml
g3r research show local_only/runs/<run-id>
```

Planning requires only lightweight dependencies; it reads explicit input manifests,
not model weights. Running invokes a typed TinyExp experiment. Each managed stage
records code/config/input identities, logs and completion/failure status in a fresh
ignored run directory. Its algorithm runs in an isolated child process.

Native TinyExp config inspection:

```bash
python -m g3r.experiments.evaluated_infer_exp mode=help
python -m g3r.experiments.bbox14_train_exp mode=help
python -m g3r.experiments.omega_train_exp mode=help
```

Modes are help, plan and execute. Outer launcher=mp is single-process; accepted
training backends own their eight-rank DDP launch. The prior incomplete native
replacement training loops are retired. Data preparation, model mathematics and
backend checkpoint formats remain in their existing implementations.

## A new idea

```bash
g3r research new exp0042_hires --title "Higher-resolution features" --question "Do thin structures improve?" --hypothesis "Current feature resolution loses thin structures"
git switch -c exp/0042-hires
```

Keep the question, controlled comparison, recipes, run IDs and conclusion together.
Use reusable src/g3r components and small experiment-specific differences. Commit
negative/inconclusive findings. Keep datasets, caches, checkpoints, private paths
and raw outputs outside Git. A run/seed/configuration is distinct from a Git branch.

## Checks and publication

```bash
python tools/check_research.py
python tools/update_manifests.py --refresh-sums
python -m pytest -q tests/test_cli.py tests/test_research.py tests/test_package_and_tinyexp.py
```

origin is [Jacob66Y/G3R_Own](https://github.com/Jacob66Y/G3R_Own); upstream is fetch-only.
Project-local hooks block accidental pushes elsewhere. CI tests management contracts,
TinyExp help/planning and distribution contents. Scientific promotion additionally
requires comparable completed real evaluations and a reviewed evidence packet;
`g3r research promote` prepares that packet and never pushes to the shared repository.

Future chats should start here and read AGENTS.md. Parent workspace routing is scoped
to G3R; other projects keep their instructions. New clones must install hooks. GitHub
rulesets/Project administration and already active chats require separate setup or
an explicit reminder; local files alone cannot force every independent client.

AOSS operations remain stopped. No `/mnt/aoss` or `/oss_jiarui` access or automatic
bucket work is part of this setup.

Upstream code, licenses and notices are retained. The hashed source import is in
[upstream_import.json](docs/upstream_import.json); earlier project documentation is
in [UPSTREAM_README.md](docs/UPSTREAM_README.md).
