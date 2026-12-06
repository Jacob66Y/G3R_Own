"""Real TinyExp help/planning checks; no toy network or GPU/Ray job."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]


def environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))


def test_g3r_package_lazy_import_and_no_genrecon():
    script = (
        "import importlib.util, sys, g3r; "
        "assert 'torch' not in sys.modules; "
        "assert importlib.util.find_spec('genrecon') is None; "
        "assert g3r.research is not None"
    )
    result = subprocess.run([sys.executable, "-c", script], env=environment(), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def require_tinyexp():
    spec = importlib.util.find_spec("tinyexp")
    if spec is None or spec.origin is None:
        pytest.skip("Install environments/research.txt for actual TinyExp checks")


def test_tinyexp_not_shadowed_from_repo_root():
    require_tinyexp()
    result = subprocess.run([sys.executable, "-c", "from tinyexp import TinyExp,store_and_run_exp; import tinyexp;assert tinyexp.__file__"], cwd=ROOT, env=environment(), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["bbox14_train_exp", "omega_train_exp", "evaluated_infer_exp", "managed_pipeline"])
def test_actual_tinyexp_help(tmp_path, name):
    require_tinyexp()
    result = subprocess.run([sys.executable, "-m", "g3r.experiments." + name, "mode=help", "output_root=" + str(tmp_path / "tinyexp")], cwd=tmp_path, env=environment(), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Configurations" in result.stdout
    for section in ("run_cfg:", "workflow_cfg:", "data_cfg:", "assets_cfg:"):
        assert section in result.stdout


def test_actual_tinyexp_plan_and_typed_override(tmp_path):
    require_tinyexp()
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps(dict(scene="synthetic-contract-fixture")))
    command = [sys.executable, "-m", "g3r.experiments.managed_pipeline", "mode=plan", "workflow_cfg.stage=prepare", "workflow_cfg.workflow=default", "data_cfg.config_file=" + str(scene), "output_root=" + str(tmp_path / "help"), "run_cfg.run_root=" + str(tmp_path / "runs")]
    result = subprocess.run(command, cwd=tmp_path, env=environment(), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["stage"] == "prepare"
    assert plan["backend"] == "g3r.inference.pipeline.cli"
    assert not Path(plan["output"]).exists()
    invalid = subprocess.run([*command, "data_cfg.misspelled=oops"], cwd=tmp_path, env=environment(), capture_output=True, text=True)
    assert invalid.returncode != 0
