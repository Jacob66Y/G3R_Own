# Managed TinyExp entrypoints

The root scripts delegate to importable g3r.experiments modules. They expose help,
plan and execute modes with typed run_cfg, workflow_cfg, data_cfg and assets_cfg.
See the project README and docs/WORKFLOW.md for recipe-based use.

The outer process uses launcher=mp. Retained Full14/Omega backends own DDP/model
construction, accepted numerical recipes and native resume bundles. Ray and
external torchrun around this outer entry are unsupported. Model algorithms
remain in g3r; the management layer records and isolates their execution.

The prior toy smoke_cpu paths and incomplete replacement training loops have been
retired. Help/planning tests do not claim real G3R model execution. Full14/Omega
inference remains explicitly unavailable.
