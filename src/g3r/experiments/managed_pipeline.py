"""TinyExp entry for managed preparation, training, inference and evaluation.

Use ``g3r research run --recipe ... --paths ...`` to load a saved recipe, or
override typed sections directly. ``mode=help`` never loads models;
``mode=plan`` resolves inputs; ``mode=execute`` records and runs one stage.
Outer launch is single-process: retained workers own GPU/DDP process creation.
"""
from dataclasses import asdict, dataclass, field
import json
import os

from tinyexp import LoggerCfgMixin, TinyExp, store_and_run_exp
from omegaconf import OmegaConf
from g3r.cli.main import resolve
from g3r.research.planning import AssetsCfg, DataCfg, RunCfg, WorkflowCfg, TrainingCfg, build_plan
from g3r.research.records import read
from g3r.storage.safety import install_guard


@dataclass(repr=False)
class Exp(TinyExp, LoggerCfgMixin):
    mode: str = "plan"
    launcher: str = "mp"
    output_root: str = "local_only/tinyexp"
    paths_file: str = ""
    run_cfg: RunCfg = field(default_factory=RunCfg)
    workflow_cfg: WorkflowCfg = field(default_factory=WorkflowCfg)
    data_cfg: DataCfg = field(default_factory=DataCfg)
    assets_cfg: AssetsCfg = field(default_factory=AssetsCfg)
    training_cfg: TrainingCfg = field(default_factory=TrainingCfg)

    def run(self):
        install_guard()
        if self.launcher != "mp" or int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("Managed pipeline launch must be one mp process; backends own distributed launch")
        if self.mode not in ("plan", "execute"):
            raise ValueError("Supported modes: help, plan, execute")
        paths = read(self.paths_file).get("paths", {}) if self.paths_file else {}
        config = {key: OmegaConf.to_container(OmegaConf.structured(getattr(self, key)), resolve=True)
                  for key in ("run_cfg", "workflow_cfg", "data_cfg", "assets_cfg", "training_cfg")}
        for key in config["assets_cfg"]:
            if not config["assets_cfg"][key] and key in paths:
                config["assets_cfg"][key] = paths[key]
        plan = build_plan(resolve(config, paths), paths)
        if self.mode == "plan":
            print(json.dumps(plan, indent=2))
            return
        from g3r.research.execution import execute
        print(execute(plan))


if __name__ == "__main__":
    store_and_run_exp(Exp)
