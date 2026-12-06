# Personal G3R research workflow

This repository is the development home for Jacob's G3R research. Shared SG3X/G3R
remains upstream. The personal origin accepts exploratory branches; publishing
back to the shared project is a separate reviewed operation. Other projects
under the workspace keep their own workflows.

## Daily use

1. Read AGENTS.md and PROJECT_STATUS.md. Identify an existing experiment or create
   one with `g3r research new exp0042_hires --title "..." --question "..." --hypothesis "..."`.
2. Use an isolated branch such as `exp/0042-hires`. A hyperparameter/seed execution
   is a run, not automatically a new branch. Each managed run archives committed source into its own run directory and executes that snapshot; later working-tree edits do not alter the job. Resume verifies the snapshot hashes.
3. Commit reusable code under src/g3r and specific recipes/logic under experiments/.
   A recipe is a JSON snapshot of typed run_cfg/workflow_cfg/data_cfg/assets_cfg.
4. Plan with `g3r research plan --recipe <recipe> --paths local_only/paths.local.yaml`.
   Planning validates model support and supplied input identities without weights/CUDA.
5. Commit source/config changes. Launch with `g3r research run --recipe <recipe>
   --paths local_only/paths.local.yaml`. This invokes the real TinyExp experiment,
   then launches the established algorithm in a fresh process. No shell expansion.
6. Inspect `g3r research show <run-directory>` and stdout.log. The scheduler/job
   identifier is recorded when supplied by the environment. The pipeline does not
   allocate a cluster or silently submit jobs.
7. Compare against the frozen baseline using the same split, protocol settings,
   cameras, crop/alignment and missing/empty handling. Record cost and failures.
8. Update the experiment README with run IDs, metrics and interpretation. Conclude
   with supported/unsupported/inconclusive/implementation_failed. Negative outcomes
   are retained. Keep a durable source tag for important abandoned implementations.

## Data and stage dependencies

Raw source data and completed preparation are immutable. Preparation, features,
training, inference and evaluation have distinct run IDs/output locations. Supply
parent run directories in run_cfg.parent_runs; they must be completed. Inputs and
their control manifests are hashed before launch. Prepared scenes carry the existing
data_contract/resolved_config/manifest identities. Evaluation additionally requires
an explicit dataset manifest and split manifest, not just informal names.

Large per-sample caches and checkpoints remain on approved AFS/SSD storage. Existing
receipt and checksum formats remain authoritative. The manager does not copy an
entire dataset or repeatedly hash every sample; stage readers retain their checks.
Change preprocessing into a new artifact/version instead of overwriting old data.

Private configuration and raw run records belong in ignored local_only/ or external
storage. The run record includes code commit/fingerprint, resolved configuration,
input hashes, parent runs, interpreter/package metadata, command, status, timestamps
and log. Do not publish its private paths verbatim. Commit sanitized summaries.

## Evaluated reference pipeline

The baseline is **observed9**, nine total channels: XYZ (3), positive-box
distance/membership (2), negative-box distance/membership (2), TSDF (1), observation
(1). It is not a new eleven-channel model. Registered checkpoint hashes identify
SS-U06 100k, SH-U105 800k and compatible texture EMA100k. The manager verifies these
hashes on real preparation/inference, without changing tensor keys or algorithms.

Copy configs/research/paths.example.yaml to local_only/paths.local.yaml and configure
existing local/AFS assets. Author a scene config from configs/research/scene.example.json.
Model environments remain separate from the lightweight management environment.

```
g3r research plan --recipe experiments/exp0001_evaluated_baseline/prepare.recipe.json --paths local_only/paths.local.yaml
g3r research run --recipe experiments/exp0001_evaluated_baseline/prepare.recipe.json --paths local_only/paths.local.yaml
```

After successful preparation, point paths.prepared to that run's artifacts directory
and run result3.recipe.json, result4.recipe.json or ordinary.recipe.json. Each gets a
fresh output. Chunk-first uses the established dependency order and geometry-only
entry; ordinary inference retains its texture capability. A scene is isolated in its
own process to avoid import-time state leaking between scenes.

For evaluation, create an explicit actual prediction/GT mapping and held-out split.
The existing input_visible_scene_rigid_v3 protocol is the baseline default. Configure
paths.evaluation_config, dataset_manifest and split_manifest, then use evaluate.recipe.json.
The manager records the protocol/config identities and hashes real output reports.
It does not invent predictions, ground truth, successful metrics or a GPU result.

The original evaluated training history is incomplete. Historical recipes remain
reference material; the managed pipeline does not promise a replay of SS-U06/SH-U105.

## Full14 and Omega

Each has its own reference experiment and separate preparation/training recipes.
Full14 routes to g3r.training.bbox14.launch and the retained FullSS/FullShape models,
dataset readers, balanced sampler and trainer. Omega routes to the retained feature
preparer, SSD staging and g3r.training.omega.launch/train. The incomplete upstream
native replacement loops were retired, rather than advertised as model validation.

The outer TinyExp must use a single `launcher=mp` process. Accepted trainers own
eight-GPU DDP launch; Ray/torchrun around the outer experiment would duplicate jobs.
Global64, the five-update 40:60 schedule, depth-source quotas, SS/shape LR, dropout,
EMA and backend checkpoint formats remain owned by the retained recipe. See the
per-model MODEL.md and environments/omega-extraction.md for the full contracts.

Typed training_cfg.learning_rate (0 selects the accepted stage-specific default),
max_steps, save_every and smoke expose bounded recipe variations. Set them in a
new committed recipe or a TinyExp override. smoke still runs the real full model
and global64 for two updates; it is not a CPU toy. Other supported backend options,
such as Omega camera probability, are explicit data_cfg.arguments. New algorithms
belong in experiment-specific code, with their own validation.

Configure assets_cfg.python for the training runtime. Omega's --omega-python is
the separate extraction runtime, not the training interpreter. Pass explicit cache,
output, control and sidecar locations in preparation recipes. Multi-step preparation
shares its explicitly named control/output contract; each management invocation
still gets its own record. Those preparation artifact locations are external inputs
and must not collide with another experiment.

Full14/Omega inference/evaluation remain unsupported. The manager and CI reject
cross-model fallback. A future implementation needs its own tests, qualified
checkpoint, evaluation evidence and capability-registry change.

## Failure, interruption and resume

Failed and interrupted runs retain logs and terminal status. Cooperative SIGINT/
SIGTERM terminates the managed child process group. A hard machine/process kill
may leave status=running; inspect the scheduler/process before manually correcting
that record. There is no automatic retry or bucket heartbeat loop.

For a failed/interrupted training run, use `g3r research resume <run-directory>`.
The same committed execution fingerprint and unchanged input manifests are required.
Resume reuses the same backend output and its accepted complete checkpoint loader;
it does not reset EMA/sampler state into a new generic TinyExp checkpoint. A new
attempt is recorded. Changing configuration or algorithms requires a fresh run.

Resume qualification limit: the retained Full14 loader restores model, EMA,
optimizer, scheduler, clipper and sampler; its historical format does not capture
per-rank RNG. Omega's native bundle does capture per-rank RNG. Exact stochastic
Full14 replay is therefore not claimed by this management setup.

## Review and promotion

Use focused PRs into personal dev. main represents a documented management baseline;
model qualification is explicitly separate in PROJECT_STATUS.md. Suggested GitHub
Project columns: Ideas, Ready, In progress, Running, Analysis, Concluded. Templates
are in .github/ISSUE_TEMPLATE; the committed experiment registry works without a
GitHub Project or service. GitHub board/ruleset administration requires GitHub UI or
an API credential; SSH Git access alone cannot configure those settings.

To prepare a scientific promotion packet:

```
g3r research promote --experiment experiments/<id>/experiment.json --baseline-run <baseline-evaluation-run> --candidate-run <candidate-evaluation-run> --output local_only/promotion.json
```

The gate requires a concluded supported experiment, distinct completed real evaluation
runs, matching dataset/split manifests and evaluation settings, intact result/artifact
hashes, and the candidate's current committed execution fingerprint. It creates a
local ready-for-review packet. Review metrics, coverage and claims; the packet cannot
prove scientific correctness. Infrastructure-only fixes can use a focused engineering
PR with appropriate contract tests and no claim of improved reconstruction.

No command auto-pushes to SG3X/G3R. The local hook blocks shared/direct remote pushes.
For a later explicitly authorized publication, use an isolated shared-repository
checkout, port only reviewed changes onto current upstream/dev and open its PR.
G3R_Own is an independent repository: cross-repository PR availability depends on
GitHub fork-network membership. Shared ancestry alone does not create that membership.

## Other chats and enforcement

Start a G3R chat in this repository, or tell it to read this AGENTS.md. The parent
workspace AGENTS.md routes G3R tasks here while leaving unrelated projects alone.
Install hooks per clone with python tools/bootstrap_research.py. CI runs governance,
packaging and contract checks on pushes/PRs; TinyExp help/planning is tested separately.
Recommend requiring Research contracts and TinyExp entrypoints on main/dev in GitHub
rulesets, and restricting bypass. Local hooks are bypassable and do not transfer
automatically to fresh clones. Already running chats may need an explicit reminder
to reload instructions. No local markdown can force all independent tools to comply.

Before a handoff, update PROJECT_STATUS.md and the experiment README with branch/
commit, actual checks, run IDs, blockers and next action. Keep historical validation
distinct from new checks. Never resume the stopped AOSS operations implicitly.
