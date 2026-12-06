"""Managed model experiment; established backend owns scientific computation."""
from dataclasses import dataclass, field
from tinyexp import store_and_run_exp
from .managed_pipeline import Exp as ManagedExp
from g3r.research.planning import RunCfg, WorkflowCfg


@dataclass(repr=False)
class Exp(ManagedExp):
    run_cfg: RunCfg = field(default_factory=lambda: RunCfg(
        experiment="experiments/exp0003_omega_reference/experiment.json"))
    workflow_cfg: WorkflowCfg = field(default_factory=lambda: WorkflowCfg(
        model="omega-features-fullft", stage="train", workflow="ss"))


if __name__ == "__main__":
    store_and_run_exp(Exp)
