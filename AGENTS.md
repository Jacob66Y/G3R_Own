# G3R personal research workspace

These instructions apply only to this repository and its descendants. They do
not change workflows for other projects. Read README.md, docs/WORKFLOW.md and
docs/PROJECT_STATUS.md before substantive work here.

## Repository boundary
- Personal research happens in Jacob66Y/G3R_Own. origin is the personal SSH
  remote. SG3X/G3R is a fetch-only upstream. Do not push to the shared repository
  or rewrite published history without a separate explicit user instruction.
- Never checkout, stash, reset or edit another active G3R checkout to do work
  here. Use an isolated branch/worktree for concurrent work; keep running jobs'
  source snapshots fixed. Commit as the configured human author, Jacob66Y.
- Do not create GitHub issues/comments or message collaborators unless asked.
  Templates and local research records can be prepared without sending them.

## Research process
- Locate the relevant experiment record under experiments/. For a new research
  idea, create an experiment record with question, hypothesis, baseline, model,
  protocol and owner. Do not require an issue number for a quick local pilot.
- Put reusable code in src/g3r; keep experiment-specific logic/recipes with the
  experiment. Record negative and inconclusive findings as well as successes.
- Use g3r research plan/run and committed recipes for preparation, training,
  inference and evaluation. Record exact code/config/data/checkpoint identities.
- Commit execution source before managed runs. Never edit a running job's
  source or overwrite raw data, immutable preparation or another run's outputs.
- Resume with g3r research resume only when code/config and input identities
  match. Preserve the backend's EMA, optimizer, sampler and RNG checkpoint state.
- Keep private paths, credentials, datasets, features, weights and raw outputs
  outside Git. Sanitized summaries/recipes belong in Git; run records may contain
  private paths and must remain ignored.

## Scientific contracts
- Reference model: evaluated observed9 (nine TOTAL channels, including TSDF and
  observation), SS-U06 100k, SH-U105 800k, compatible texture EMA100k. Preserve
  registered hashes, model keys, crop/grid transforms, inversion and evaluation.
- Full14 and Omega support preparation/training only. Never route their inference
  or evaluation to evaluated-model weights. Preserve global64, 40% chunks / 60% objects
  semantics, stage-specific LR and their accepted initialization/resume recipes.
- Historic validation is evidence from its recorded date, not a fresh pass.
  CPU/helper tests do not establish full GPU/model/data execution or convergence.
- Promotion requires a supported conclusion and comparable real evaluation
  evidence. g3r research promote only prepares a review packet; human scientific
  review and explicit shared-repository publication remain separate.

## Checks and handoff
- Install project hooks with python tools/bootstrap_research.py in each new
  clone/worktree. Run python tools/check_research.py and the relevant tests;
  refresh source manifests with python tools/update_manifests.py --refresh-sums
  after changing imported checksum-covered code.
- Update docs/PROJECT_STATUS.md when supported behavior/validation changes.
  End a task with the branch/commit, changed capability, actual checks, blockers
  and next step. Keep experiment conclusions and handoff notes concise.
- GPU work is not a default CI action. Do not launch long/full jobs merely to
  organize code; use explicit user task scope and available assets/resources.

## AOSS stop
The user's /mnt/afs/yangjiarui/reports/aoss_stop_20261124/STOP_AOSS marker remains
in force. No access to /mnt/aoss, /oss_jiarui or equivalent bucket aliases; no
bucket jobs, retries, publishers or queue loops. Do not resume them unless the
user explicitly authorizes it. Preserve stored data.
