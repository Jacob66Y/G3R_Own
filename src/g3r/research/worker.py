"""Isolated adapter to established G3R algorithms; no cross-model fallback."""
import json
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

from g3r.cli.main import models
from g3r.storage.safety import install_guard
from .execution import verify_inputs
from .records import PROJECT, checked, read, sha256, write
from .planning import TrainingCfg


def call(module, arguments):
    subprocess.run([sys.executable, "-m", module, *map(str, arguments)], check=True)


def verify_checkpoints(assets, stages):
    identities = {"ss": "SS-U06", "shape": "SH-U105", "texture": "texture-100k"}
    registered = models()["evaluated"]["checkpoints"]
    records = {}
    for stage in stages:
        path = assets[stage + "_checkpoint"]
        if not path:
            raise ValueError("Set assets_cfg." + stage + "_checkpoint")
        digest = sha256(path)
        if digest != registered[identities[stage]]["sha256"]:
            raise ValueError("Evaluated baseline checkpoint mismatch: " + stage)
        records[stage] = dict(identity=identities[stage], sha256=digest)
    return records


def evaluated(plan):
    cfg = plan["config"]
    w, data, assets = (cfg[k] for k in ("workflow_cfg", "data_cfg", "assets_cfg"))
    folder = Path(plan["output"]).parent
    output = Path(plan["output"])
    if plan["stage"] == "evaluate":
        evaluation = dict(plan["inputs"]["config_file"]["resolved"])
        if evaluation.get("protocol") != data["protocol"]:
            raise ValueError("Evaluation protocol disagrees with the declared protocol")
        # Resolve relative meshes/masks/cameras at the original config location first.
        from g3r.evaluation.protocol.observed_runner import resolve as resolve_visible
        from g3r.evaluation.protocol.runner import resolve as resolve_legacy
        source = data["config_file"]
        evaluation = (resolve_visible(source) if data["protocol"] == "input_visible_scene_rigid_v3"
                      else resolve_legacy(source))
        evaluation["output"] = str(output)
        path = folder / "backend-evaluation.json"
        write(path, evaluation)
        call(plan["backend"], ["run-visible" if data["protocol"] == "input_visible_scene_rigid_v3" else "run", path])
        return {}
    if plan["stage"] == "prepare":
        scene = dict(plan["inputs"]["config_file"]["resolved"])
    else:
        scene = read(Path(data["prepared_dir"]) / "resolved_config.json")
    if scene.get("resolution", 64) != 64 or scene.get("ss_condition_schema", "observed9") != "observed9":
        raise ValueError("The reference pipeline requires native64 observed9 conditions")
    scene.update(resolution=64, ss_condition_schema="observed9", output=str(output))
    stages = ["ss", "shape"]
    if scene.get("stages", "ss_shape_texture") == "ss_shape_texture":
        stages.append("texture")
    identities = verify_checkpoints(assets, stages)
    for stage in stages:
        previous = scene.get(stage + "_checkpoint")
        # Prepared global fields and inference checkpoints must describe the same baseline.
        if plan["stage"] == "infer" and previous and sha256(previous) != identities[stage]["sha256"]:
            raise ValueError("Preparation/checkpoint mismatch: " + stage)
        scene[stage + "_checkpoint"] = str(checked(assets[stage + "_checkpoint"]))
    for key in ("models_root", "dino"):
        if not assets[key]:
            raise ValueError("Set assets_cfg." + key)
    paths = dict(plan["paths"], models_root=assets["models_root"], dino=assets["dino"],
                 ss_checkpoint=assets["ss_checkpoint"], shape_checkpoint=assets["shape_checkpoint"],
                 texture_checkpoint=assets["texture_checkpoint"])
    os.environ["G3R_PATHS_JSON"] = json.dumps(paths)
    if plan["stage"] == "prepare":
        path = folder / "backend-scene.json"
        write(path, scene)
        call("g3r.inference.pipeline.cli", ["prepare", path])
    elif w["workflow"] == "chunk-first":
        # One fresh child per scene prevents import-time globals leaking between scenes.
        call("g3r.inference.chunk_first.entry", ["--prepared", data["prepared_dir"], "--output", output,
                                                "--variant", w["variant"], "--through", w["through"]])
    else:
        call("g3r.inference.pipeline.cli", ["fork", data["prepared_dir"], output])
        path = output / "config.json"
        forked = read(path)
        forked.update({k: scene[k] for k in scene if k.endswith("_checkpoint")})
        write(path, forked)
        call("g3r.inference.pipeline.cli", ["infer", path])
    return identities


def experimental(plan):
    w, data = (plan["config"][k] for k in ("workflow_cfg", "data_cfg"))
    args = list(data["arguments"])
    if plan["stage"] == "train":
        # The retained launcher owns DDP, the accepted recipe, EMA and resume format.
        # Running this outer experiment under Ray/torchrun would duplicate launches.
        if args and args[0] in ("ss", "shape"):
            raise ValueError("Stage comes from workflow_cfg.workflow, not data_cfg.arguments")
        args = [w["workflow"], *args, *TrainingCfg(**plan["config"]["training_cfg"]).build_arguments(w["workflow"]),
                "--output", plan["output"]]
    else:
        # Existing multi-step preparation has its own immutable control/output contracts.
        # The exact explicit argument vector is captured; no default output is accepted.
        required = "--ssd" if w["workflow"] == "stage" else "--output"
        if required not in args:
            raise ValueError("Preparation requires an explicit " + required)
    identities = {}
    if plan["stage"] == "train":
        if "--checkpoint" not in args:
            raise ValueError("Training requires an explicit --checkpoint")
        checkpoint = args[args.index("--checkpoint") + 1]
        identities["initializer"] = dict(sha256=sha256(checkpoint))
    call(plan["backend"], args)
    return identities


def main(argv=None):
    install_guard()
    plan_path = checked((argv or sys.argv[1:])[0])
    plan = read(plan_path)
    write(plan_path.parent / "backend-environment.json", dict(
        executable=sys.executable, python=sys.version,
        packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}))
    expected = models()[plan["model"]]["commands"].get(plan["stage"], {}).get(plan["workflow"])
    if expected is None or plan["backend"] != expected:
        raise ValueError("Plan backend is not registered for this model/stage")
    verify_inputs(plan)
    identities = evaluated(plan) if plan["model"] == "evaluated" else experimental(plan)
    artifacts = Path(plan["output"])
    summaries = {str(p.relative_to(artifacts)): sha256(p) for p in sorted(artifacts.glob("*.json"))}
    evaluation_contract = {}
    if plan["stage"] == "evaluate":
        source = plan["inputs"]["config_file"]["resolved"]
        evaluation_contract = {k: v for k, v in source.items() if k not in ("methods", "output")}
        evaluation_contract["method_protocols"] = [
            {k: v for k, v in method.items() if k in ("input_cameras", "post_icp")}
            for method in source.get("methods", [])]
    write(plan_path.parent / "result.json", dict(
        complete=True, model=plan["model"], stage=plan["stage"], checkpoints=identities,
        dataset_id=plan["config"]["data_cfg"]["dataset_id"],
        split_id=plan["config"]["data_cfg"]["split_id"],
        protocol=plan["config"]["data_cfg"]["protocol"], artifacts=summaries,
        dataset_sha256=plan["inputs"].get("dataset_manifest", {}).get("sha256", ""),
        split_sha256=plan["inputs"].get("split_manifest", {}).get("sha256", ""),
        evaluation_contract_sha256=hashlib.sha256(json.dumps(evaluation_contract, sort_keys=True).encode()).hexdigest(),
        validation="real_backend_completed"))


if __name__ == "__main__":
    main()
