"""Dependency-light planning shared by the CLI and the TinyExp experiment."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import uuid

from g3r.cli.main import models, resolve
from .records import PROJECT, checked, read, sha256, validate_experiment, git_command


@dataclass
class RunCfg:
    experiment: str = "experiments/exp0001_evaluated_baseline/experiment.json"
    run_root: str = "local_only/runs"
    run_id: str = ""
    parent_runs: list[str] = field(default_factory=list)


@dataclass
class WorkflowCfg:
    model: str = "evaluated"
    stage: str = "infer"
    workflow: str = "chunk-first"
    variant: str = "result4"
    through: str = "shape"


@dataclass
class DataCfg:
    config_file: str = ""
    prepared_dir: str = ""
    protocol: str = "input_visible_scene_rigid_v3"
    dataset_id: str = ""
    split_id: str = ""
    dataset_manifest: str = ""
    split_manifest: str = ""
    # Accepted existing preparation/training CLI arguments; no shell evaluation.
    arguments: list[str] = field(default_factory=list)


@dataclass
class AssetsCfg:
    ss_checkpoint: str = ""
    shape_checkpoint: str = ""
    texture_checkpoint: str = ""
    models_root: str = ""
    dino: str = ""
    # Stage-specific training interpreter; Omega extraction is a separate environment.
    python: str = ""


@dataclass
class TrainingCfg:
    learning_rate: float = 0.0  # zero selects accepted SS=5e-5 / shape=3e-5
    max_steps: int = 1_000_000
    save_every: int = 20_000
    smoke: bool = False  # retained full-model/global64 two-update smoke

    def build_arguments(self, stage):
        import math
        lr = self.learning_rate or (5e-5 if stage == "ss" else 3e-5)
        if not math.isfinite(lr) or lr <= 0 or self.max_steps < 1 or self.save_every < 1:
            raise ValueError("Invalid training learning rate/step/save settings")
        return ["--learning-rate", str(lr), "--max-steps", str(self.max_steps),
                "--save-every", str(self.save_every)] + (["--smoke"] if self.smoke else [])


def defaults():
    return dict(run_cfg=asdict(RunCfg()), workflow_cfg=asdict(WorkflowCfg()),
                data_cfg=asdict(DataCfg()), assets_cfg=asdict(AssetsCfg()), training_cfg=asdict(TrainingCfg()))


def configuration(recipe=None, paths_file=None):
    cfg = defaults()
    if recipe:
        supplied = read(recipe)
        if set(supplied) - set(cfg):
            raise ValueError("Unknown recipe sections: " + str(set(supplied) - set(cfg)))
        for section, values in supplied.items():
            if not isinstance(values, dict) or set(values) - set(cfg[section]):
                raise ValueError("Unknown fields in " + section)
            for key, value in values.items():
                expected = cfg[section][key]
                if isinstance(expected, float):
                    valid = isinstance(value, (float, int)) and not isinstance(value, bool)
                else:
                    valid = isinstance(value, type(expected))
                if not valid or (isinstance(expected, list) and any(not isinstance(x, str) for x in value)):
                    raise ValueError("Invalid recipe type for " + section + "." + key)
            cfg[section].update(values)
    paths = read(paths_file).get("paths", {}) if paths_file else {}
    return resolve(cfg, paths), paths


def build_plan(config, paths=None, root=PROJECT):
    cfg = deepcopy(config)
    paths = paths or {}
    w, data, run, assets = (cfg[k] for k in ("workflow_cfg", "data_cfg", "run_cfg", "assets_cfg"))
    if w["model"] not in models():
        raise ValueError("Unknown model " + w["model"])
    if w["stage"] not in ("prepare", "train", "infer", "evaluate"):
        raise ValueError("Unknown pipeline stage")
    descriptor = models()[w["model"]]
    if w["workflow"] not in descriptor["commands"].get(w["stage"], {}):
        raise ValueError(f"Unsupported {w['model']} {w['stage']} {w['workflow']}; no fallback")
    if w["model"] == "evaluated" and w["stage"] == "train":
        raise ValueError("Evaluated checkpoints have incomplete training provenance; historical recipes are reference-only")
    if w["variant"] not in ("result3", "result4") or w["through"] not in ("ss", "shape"):
        raise ValueError("Invalid chunk-first variant/through")
    experiment_path = checked(root / run["experiment"])
    experiment = validate_experiment(read(experiment_path))
    if experiment["model"] != w["model"]:
        raise ValueError("Experiment/model mismatch")
    inputs = {"experiment": dict(path=str(experiment_path), sha256=sha256(experiment_path))}
    for key in ("config_file", "dataset_manifest", "split_manifest"):
        if data[key]:
            path = checked(root / data[key])
            payload = resolve(read(path), paths)
            inputs[key] = dict(path=str(path), sha256=sha256(path), resolved=payload)
            data[key] = str(path)
    for value in [*paths.values(), *assets.values(), data["prepared_dir"], *data["arguments"]]:
        if isinstance(value, str) and value.startswith("/"):
            checked(value)
    for parent in run["parent_runs"]:
        parent_path = checked(root / parent)
        parent_record = read(parent_path / "record.json")
        if parent_record["status"] != "completed":
            raise ValueError("Parent run is not completed: " + str(parent_path))
        inputs["parent:" + str(parent_path)] = dict(path=str(parent_path / "record.json"),
                                                   sha256=sha256(parent_path / "record.json"))
    if data["prepared_dir"]:
        prepared = checked(root / data["prepared_dir"])
        receipt = prepared / "prepare_complete.json"
        if read(receipt).get("complete") is not True:
            raise ValueError("Preparation is incomplete")
        inputs["prepared"] = dict(path=str(prepared), sha256=sha256(receipt))
        for name in ("resolved_config.json", "data_contract.json", "manifest.json"):
            if (prepared / name).is_file():
                inputs["prepared"][name] = sha256(prepared / name)
        data["prepared_dir"] = str(prepared)
    identifier = run["run_id"] or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + experiment["id"] + "-" + uuid.uuid4().hex[:8])
    run_root = checked(root / run["run_root"])
    # Runtime records contain private paths; managed runs must remain Git-ignored.
    if run_root.is_relative_to(root):
        import subprocess
        probe = subprocess.run([*git_command(root), "check-ignore", "--quiet", str(run_root / "probe")])
        if probe.returncode != 0:
            raise ValueError("Run root inside the repository must be Git-ignored")
    output = run_root / identifier / "artifacts"
    if data["prepared_dir"] and (output == Path(data["prepared_dir"]) or output.is_relative_to(data["prepared_dir"])):
        raise ValueError("Inference output must be outside immutable preparation")
    if w["model"] == "evaluated":
        if w["stage"] == "prepare" and not data["config_file"]:
            raise ValueError("Preparation requires data_cfg.config_file")
        if w["stage"] == "infer" and not data["prepared_dir"]:
            raise ValueError("Inference requires data_cfg.prepared_dir")
        if w["stage"] == "evaluate" and any(not data[key] for key in (
            "config_file", "dataset_id", "split_id", "dataset_manifest", "split_manifest")):
            raise ValueError("Evaluation requires config_file, dataset_id, split_id and their manifests")
        if w["stage"] == "evaluate" and (
            data["protocol"] not in ("input_visible_scene_rigid_v3", "appendix_b_object_modes_v2")
            or data["protocol"] != experiment["protocol"]
        ):
            raise ValueError("Choose a supported evaluation protocol matching the experiment")
    elif not data["arguments"]:
        raise ValueError("Supply explicit accepted backend arguments; see the model's managed recipes")
    if w["stage"] == "train" and w["model"] != "evaluated":
        TrainingCfg(**cfg["training_cfg"]).build_arguments(w["workflow"])
        if w["workflow"] not in ("ss", "shape"):
            raise ValueError("Training workflow must select ss or shape")
        if any(x.startswith("--output=") or x == "--output" for x in data["arguments"]):
            raise ValueError("Managed training owns --output")
        for flag in ("--learning-rate", "--max-steps", "--save-every", "--smoke"):
            if any(x == flag or x.startswith(flag + "=") for x in data["arguments"]):
                raise ValueError("Use training_cfg for " + flag)
    python = str(checked(assets["python"])) if assets["python"] else sys.executable
    return dict(schema_version=1, experiment=experiment, model=w["model"], stage=w["stage"],
                workflow=w["workflow"], backend=descriptor["commands"][w["stage"]][w["workflow"]],
                run_id=identifier, run_root=str(run_root), output=str(output), parent_runs=run["parent_runs"],
                config=cfg, paths=paths, inputs=inputs,
                command=[python, "-m", "g3r.research.worker", str(run_root / identifier / "plan.json")])
