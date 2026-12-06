"""CPU-only governance gate used locally and in GitHub Actions."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from g3r.cli.main import models
from g3r.research.planning import configuration
from g3r.research.records import validate_experiment, git_command

required = ("AGENTS.md", "docs/WORKFLOW.md", "docs/PROJECT_STATUS.md", ".github/pull_request_template.md")
for name in required:
    assert (root / name).is_file(), name
registry = models()
for name in ("bbox14-concat-fullft", "omega-features-fullft"):
    assert not registry[name]["commands"].get("infer"), "Unqualified inference must stay unsupported"
    assert not registry[name]["commands"].get("evaluate"), "Unqualified evaluation must stay unsupported"
count = 0
for folder in sorted((root / "experiments").iterdir()):
    if not folder.is_dir():
        continue
    record = validate_experiment(json.loads((folder / "experiment.json").read_text()))
    assert record["id"] == folder.name
    assert record["model"] in registry
    assert (folder / "README.md").is_file()
    for path in folder.glob("*.recipe.json"):
        # Example placeholders are resolved using the non-private path template.
        cfg, paths = configuration(path, root / "configs/research/paths.example.yaml")
        assert cfg["workflow_cfg"]["model"] == record["model"], path
        assert cfg["run_cfg"]["experiment"] == str(folder.relative_to(root) / "experiment.json"), path
        w = cfg["workflow_cfg"]
        assert w["workflow"] in registry[w["model"]]["commands"].get(w["stage"], {}), path
    count += 1
git = git_command(root)
files = subprocess.check_output([*git, "ls-files"], text=True).splitlines()
assert "AGENTS.md" in files and "README.md" in files, "Stage the project files before checking the tracked tree"
for name in files:
    assert not name.startswith(("local_only/", "runs/", "data/", "datasets/", "weights/", "outputs/", "checkpoints/")), name
    assert not name.endswith((".pt", ".pth", ".safetensors", ".npz", ".npy", ".local.yaml")), name
    assert not Path(name).name.startswith(".env"), name
print(f"Research governance passed: {count} experiments; model boundaries and tracked artifacts checked")
