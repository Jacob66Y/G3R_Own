"""Management contracts with synthetic files; no model/GPU execution claims."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from g3r.research import execution, promotion
from g3r.research.planning import build_plan, configuration, defaults
from g3r.research.records import PROJECT, RunRecord, read, sha256, source_identity, validate_experiment, write


@pytest.fixture
def config(tmp_path):
    scene = tmp_path / "scene.json"
    write(scene, dict(dataset="sage10k", scene="synthetic-contract-fixture"))
    cfg = defaults()
    cfg["run_cfg"].update(run_root=str(tmp_path / "runs"), run_id="unit-run")
    cfg["workflow_cfg"].update(stage="prepare", workflow="default")
    cfg["data_cfg"]["config_file"] = str(scene)
    return cfg


def test_plan_without_tensors_or_cuda(config):
    plan = build_plan(config)
    assert plan["backend"] == "g3r.inference.pipeline.cli"
    assert plan["inputs"]["config_file"]["sha256"] == sha256(config["data_cfg"]["config_file"])
    assert not Path(plan["output"]).exists()


@pytest.mark.parametrize("model", ["bbox14-concat-fullft", "omega-features-fullft"])
@pytest.mark.parametrize("stage", ["infer", "evaluate"])
def test_unsupported_model_never_falls_back(config, model, stage):
    config["workflow_cfg"].update(model=model, stage=stage)
    with pytest.raises(ValueError, match="Unsupported"):
        build_plan(config)


def test_historical_training_is_not_a_replay(config):
    config["workflow_cfg"].update(stage="train", workflow="historical")
    with pytest.raises(ValueError, match="incomplete training provenance"):
        build_plan(config)


@pytest.mark.parametrize("field", ["config_file", "prepared_dir"])
def test_bucket_path_rejected_before_read(config, field):
    config["data_cfg"][field] = "/mnt/aoss/do-not-touch"
    with pytest.raises(PermissionError, match="AOSS"):
        build_plan(config)


def test_changed_manifest_detected(config):
    plan = build_plan(config)
    write(config["data_cfg"]["config_file"], dict(changed=True))
    with pytest.raises(ValueError, match="Input changed"):
        execution.verify_inputs(plan)


def test_prepared_scene_and_parent_must_be_complete(config, tmp_path):
    prepared = tmp_path / "prepared"
    write(prepared / "prepare_complete.json", dict(complete=False))
    config["data_cfg"]["prepared_dir"] = str(prepared)
    with pytest.raises(ValueError, match="incomplete"):
        build_plan(config)
    config["data_cfg"]["prepared_dir"] = ""
    parent = tmp_path / "parent"
    write(parent / "record.json", dict(status="failed"))
    config["run_cfg"]["parent_runs"] = [str(parent)]
    with pytest.raises(ValueError, match="not completed"):
        build_plan(config)


def test_prepared_contract_change_detected(config, tmp_path):
    prepared = tmp_path / "prepared"
    write(prepared / "prepare_complete.json", dict(complete=True))
    write(prepared / "resolved_config.json", dict(resolution=64))
    config["data_cfg"]["prepared_dir"] = str(prepared)
    plan = build_plan(config)
    write(prepared / "resolved_config.json", dict(resolution=32))
    with pytest.raises(ValueError, match="Prepared input changed"):
        execution.verify_inputs(plan)


def test_evaluation_requires_dataset_and_split_manifests(config):
    config["workflow_cfg"].update(stage="evaluate", workflow="default")
    config["data_cfg"].update(dataset_id="data", split_id="split")
    with pytest.raises(ValueError, match="manifests"):
        build_plan(config)


def test_recipe_unknown_fields_rejected(tmp_path):
    path = tmp_path / "recipe.json"
    write(path, dict(data_cfg=dict(typo=True)))
    with pytest.raises(ValueError, match="Unknown fields"):
        configuration(path)


def test_run_claim_is_unique_and_requires_clean_source(config):
    plan = build_plan(config)
    store = RunRecord(plan["run_root"], plan["run_id"])
    with pytest.raises(ValueError, match="Commit source"):
        store.create(plan, dict(dirty=True))
    store.create(plan, dict(dirty=False, fingerprint="unit"))
    store.finish("failed", error="synthetic failure")
    assert read(store.path / "record.json")["status"] == "failed"
    with pytest.raises(FileExistsError):
        RunRecord(plan["run_root"], plan["run_id"]).create(plan, dict(dirty=False))


def test_failed_worker_is_recorded(config):
    plan = build_plan(config)
    plan["command"] = [sys.executable, "-c", "raise SystemExit(7)"]
    with patch.object(execution, "source_identity", return_value=dict(dirty=False, fingerprint="unit")), patch.object(execution, "snapshot_source", return_value=PROJECT):
        with pytest.raises(subprocess.CalledProcessError):
            execution.execute(plan)
    record = read(Path(plan["run_root"]) / plan["run_id"] / "record.json")
    assert record["status"] == "failed"


def test_completed_worker_needs_a_real_completion_record(config):
    plan = build_plan(config)
    plan["command"] = [sys.executable, "-c", "pass"]
    with patch.object(execution, "source_identity", return_value=dict(dirty=False, fingerprint="unit")), patch.object(execution, "snapshot_source", return_value=PROJECT):
        with pytest.raises(FileNotFoundError):
            execution.execute(plan)
    assert read(Path(plan["run_root"]) / plan["run_id"] / "record.json")["status"] == "failed"


def test_resume_rejects_changed_execution_code(config):
    plan = build_plan(config)
    plan["stage"] = "train"
    store = RunRecord(plan["run_root"], plan["run_id"])
    store.create(plan, dict(dirty=False, fingerprint="old"))
    store.finish("interrupted")
    with patch.object(execution, "source_identity", return_value=dict(dirty=False, fingerprint="new")):
        with pytest.raises(ValueError, match="unchanged committed"):
            execution.execute(plan, resume=True)


def test_conclusion_requires_outcome():
    experiment = read(PROJECT / "experiments/exp0001_evaluated_baseline/experiment.json")
    experiment["status"] = "concluded"
    with pytest.raises(ValueError, match="outcome and conclusion"):
        validate_experiment(experiment)


def test_promotion_rejects_unconcluded_experiment(tmp_path):
    with pytest.raises(ValueError, match="concluded, supported"):
        promotion.prepare(PROJECT / "experiments/exp0001_evaluated_baseline/experiment.json", "unused", "unused", tmp_path / "out.json")


def evaluation_fixture(path, fingerprint="unit", protocol="input_visible_scene_rigid_v3"):
    """Synthetic promotion unit-test records; never used as project validation."""
    write(path / "artifacts/report.json", dict(unit_fixture=True))
    result = dict(validation="real_backend_completed", artifacts={"report.json": sha256(path / "artifacts/report.json")},
                  protocol=protocol, dataset_id="unit-data", split_id="unit-split", dataset_sha256="datahash",
                  split_sha256="splithash", evaluation_contract_sha256="protocolhash")
    write(path / "result.json", result)
    write(path / "record.json", dict(status="completed", stage="evaluate", run_id=path.name,
          experiment="exp0001_evaluated_baseline", model="evaluated", source=dict(fingerprint=fingerprint),
          result_sha256=sha256(path / "result.json")))


def test_promotion_checks_artifact_integrity_and_protocol(tmp_path):
    a, b = tmp_path / "baseline", tmp_path / "candidate"
    evaluation_fixture(a)
    evaluation_fixture(b, protocol="different")
    experiment = read(PROJECT / "experiments/exp0001_evaluated_baseline/experiment.json")
    experiment.update(status="concluded", outcome="supported", conclusion="unit fixture")
    experiment_path = tmp_path / "experiment.json"
    write(experiment_path, experiment)
    with pytest.raises(ValueError, match="comparison mismatch"):
        promotion.prepare(experiment_path, a, b, tmp_path / "promotion.json")
    evaluation_fixture(b)
    write(b / "artifacts/report.json", dict(tampered=True))
    with pytest.raises(ValueError, match="artifact changed"):
        promotion.evidence(b)


def test_promotion_packet_is_local_and_has_no_private_run_paths(tmp_path):
    a, b = tmp_path / "baseline", tmp_path / "candidate"
    evaluation_fixture(a)
    evaluation_fixture(b)
    experiment = read(PROJECT / "experiments/exp0001_evaluated_baseline/experiment.json")
    experiment.update(status="concluded", outcome="supported", conclusion="unit fixture")
    path = tmp_path / "experiment.json"
    write(path, experiment)
    with patch.object(promotion, "source_identity", return_value=dict(dirty=False, fingerprint="unit")):
        output = promotion.prepare(path, a, b, tmp_path / "packet.json")
    packet = read(output)
    assert packet["shared_push_performed"] is False
    assert str(tmp_path) not in output.read_text()


def test_baseline_hash_mismatch_refused_without_loading_model(tmp_path):
    from g3r.research.worker import verify_checkpoints
    path = tmp_path / "wrong.bin"
    path.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        verify_checkpoints(dict(ss_checkpoint=str(path)), ["ss"])


def test_training_adapter_uses_retained_launcher_and_managed_output(config):
    from g3r.research import worker
    plan = build_plan(config)
    plan.update(stage="train", backend="g3r.training.omega.launch")
    plan["config"]["workflow_cfg"].update(model="omega-features-fullft", workflow="shape")
    plan["config"]["data_cfg"]["arguments"] = ["--data", "/approved/ssd", "--checkpoint", "/approved/initializer"]
    with patch.object(worker, "call") as call, patch.object(worker, "sha256", return_value="unit-checkpoint"):
        worker.experimental(plan)
    assert call.call_args.args == ("g3r.training.omega.launch", ["shape", "--data", "/approved/ssd", "--checkpoint", "/approved/initializer",
        "--learning-rate", "3e-05", "--max-steps", "1000000", "--save-every", "20000", "--output", plan["output"]])


def test_ordinary_inference_uses_fresh_fork_and_chunk_first_uses_fresh_child(config, tmp_path):
    from g3r.research import worker
    prepared = tmp_path / "prepared"
    write(prepared / "prepare_complete.json", dict(complete=True))
    write(prepared / "resolved_config.json", dict(resolution=64, stages="ss_shape"))
    config["workflow_cfg"].update(stage="infer", workflow="chunk-first")
    config["data_cfg"]["prepared_dir"] = str(prepared)
    config["assets_cfg"].update(models_root="/approved/models", dino="/approved/dino")
    plan = build_plan(config)
    with patch.object(worker, "verify_checkpoints", return_value={"ss": {"sha256": "s"}, "shape": {"sha256": "h"}}):
        with patch.object(worker, "call") as call:
            worker.evaluated(plan)
    assert call.call_args.args[0] == "g3r.inference.chunk_first.entry"
    assert "--prepared" in call.call_args.args[1]


def test_hook_blocks_shared_remote():
    result = subprocess.run([sys.executable, str(PROJECT / ".githooks/pre-push"), "upstream", "ssh://git@ssh.github.com:443/SG3X/G3R.git"], capture_output=True, text=True)
    assert result.returncode != 0 and "Blocked" in result.stderr


def test_torch_free_management_help():
    script = "import sys;from g3r.research.cli import main;\ntry:main(['--help'])\nexcept SystemExit:pass\nassert 'torch' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_training_defaults_and_explicit_ablation():
    from g3r.research.planning import TrainingCfg
    from g3r.training.bbox14.launch import recipe
    for stage, lr in (("ss", 5e-5), ("shape", 3e-5)):
        cfg = recipe(stage, "pool", "initializer", "dino", "shape-cache")
        trainer = cfg["trainer"]["args"]
        assert trainer["optimizer"]["args"]["lr"] == lr
        assert trainer["max_steps"] == 1_000_000
        assert trainer["batch_size_per_gpu"] == trainer["batch_split"] == 8
        assert cfg["dataset"]["args"]["mesh_drop_probability"] == .05
        assert trainer["ema_rate"] == [.9999]
        assert str(lr) in TrainingCfg().build_arguments(stage)
    changed = recipe("ss", "pool", "initializer", "dino", learning_rate=1e-5, max_steps=100, save_every=50)
    assert changed["trainer"]["args"]["optimizer"]["args"]["lr"] == 1e-5
    assert changed["trainer"]["args"]["max_steps"] == 100
    assert changed["trainer"]["args"]["i_save"] == 50
    with pytest.raises(ValueError):
        TrainingCfg(learning_rate=float("nan")).build_arguments("ss")
    with pytest.raises(ValueError):
        recipe("ss", "pool", "initializer", "dino", max_steps=-1)


def test_recipe_types_are_checked(tmp_path):
    path = tmp_path / "recipe.json"
    write(path, dict(data_cfg=dict(arguments="not-a-list")))
    with pytest.raises(ValueError, match="Invalid recipe type"):
        configuration(path)


def test_report_changes_do_not_change_execution_fingerprint(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", f"safe.directory={tmp_path}", "-C", str(tmp_path), *args], check=True, capture_output=True)
    git("init")
    git("config", "user.name", "Unit Test")
    git("config", "user.email", "unit@example.invalid")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/code.py").write_text("value=1\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/report.md").write_text("initial report\n")
    git("add", ".")
    git("commit", "-m", "unit fixture")
    before = source_identity(tmp_path)
    (tmp_path / "docs/report.md").write_text("new conclusion\n")
    after = source_identity(tmp_path)
    assert after["dirty"] and before["fingerprint"] == after["fingerprint"]
    (tmp_path / "src/code.py").write_text("value=2\n")
    assert source_identity(tmp_path)["fingerprint"] != before["fingerprint"]


def test_source_snapshot_preserves_commit_and_detects_tampering(tmp_path):
    root = tmp_path / "repository"
    root.mkdir()
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True)
    from g3r.research.records import git_command
    command = git_command(root)
    original = root / "module.py"
    original.write_text("committed = True\n")
    subprocess.run([*command, "add", "."], check=True)
    subprocess.run([*command, "-c", "user.name=Unit Fixture", "-c", "user.email=fixture@example.test",
                    "commit", "-m", "fixture"], check=True, capture_output=True)
    run = tmp_path / "run"
    run.mkdir()
    snapshot = execution.snapshot_source(run, root=root)
    original.write_text("concurrent_edit = True\n")
    assert (snapshot / "module.py").read_text() == "committed = True\n"
    assert execution.snapshot_source(run, resume=True, root=root) == snapshot
    (snapshot / "module.py").write_text("tampered = True\n")
    with pytest.raises(ValueError, match="Source snapshot changed"):
        execution.snapshot_source(run, resume=True, root=root)
