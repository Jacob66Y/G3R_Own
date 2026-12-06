"""Small durable records; large model/data artifacts remain outside Git."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from g3r.storage.safety import check_path

def project_root():
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "docs/upstream_import.json").is_file() and (candidate / "AGENTS.md").is_file():
            return candidate
    return Path(__file__).resolve().parents[3]


PROJECT = project_root()
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\Z")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def checked(path):
    check_path(path)
    return Path(path).expanduser().resolve()


def read(path):
    path = checked(path)
    if path.suffix in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(path.read_text())
    return json.loads(path.read_text())


def write(path, value):
    path = checked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with checked(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_command(root=PROJECT):
    marker = root / ".git"
    directory = marker
    if marker.is_file():
        value = marker.read_text().strip()
        if not value.startswith("gitdir: "):
            raise ValueError("Invalid Git worktree marker")
        directory = (root / value[8:]).resolve()
    # Explicit trusted project paths also work on AFS with mapped ownership.
    return ["git", f"--git-dir={directory}", f"--work-tree={root}"]


def git(*args, root=PROJECT):
    return subprocess.check_output([*git_command(root), *args], text=True).strip()


def source_identity(root=PROJECT):
    """Fingerprint execution code/configs, allowing later report-only commits."""
    files = git("ls-files", root=root).splitlines()
    records = {}
    for name in files:
        execution = name.startswith(("src/", "configs/", "tinyexp/", "environments/", "tools/runtime_guard/")) or name == "pyproject.toml"
        experiment_code = name.startswith("experiments/") and (name.endswith(".recipe.json") or name.endswith(".py"))
        if execution or experiment_code:
            path = root / name
            if path.is_file():
                records[name] = sha256(path)
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return dict(commit=git("rev-parse", "HEAD", root=root),
                branch=git("branch", "--show-current", root=root),
                dirty=bool(git("status", "--porcelain", root=root)), fingerprint=fingerprint)


def validate_experiment(record):
    required = ("id", "title", "question", "hypothesis", "model", "baseline", "protocol", "owner", "status")
    for key in required:
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Experiment needs nonempty {key}")
    if not IDENTIFIER.fullmatch(record["id"]):
        raise ValueError("Invalid experiment identifier")
    if record["status"] not in ("idea", "ready", "in_progress", "analysis", "concluded", "blocked"):
        raise ValueError("Invalid experiment status")
    if record["status"] == "concluded" and (
        record.get("outcome") not in ("supported", "unsupported", "inconclusive", "implementation_failed")
        or not record.get("conclusion")
    ):
        raise ValueError("Concluded experiments need an outcome and conclusion")
    return record


class RunRecord:
    """Claim a fresh run once; preserve failed/interrupted records and logs."""
    def __init__(self, root, identifier):
        if not IDENTIFIER.fullmatch(identifier):
            raise ValueError("Invalid run identifier")
        self.path = checked(root) / identifier

    def create(self, plan, source):
        if source["dirty"]:
            raise ValueError("Commit source/config changes before executing a managed run")
        self.path.mkdir(parents=True, exist_ok=False)
        self.record = dict(schema_version=1, run_id=self.path.name, status="running", started_at=utc_now(),
                           source=source, experiment=plan["experiment"]["id"], model=plan["model"],
                           stage=plan["stage"], parent_runs=plan["parent_runs"],
                           inputs=plan["inputs"], command=plan["command"],
                           scheduler={key: os.environ[key] for key in ("SLURM_JOB_ID", "JOB_ID") if key in os.environ})
        write(self.path / "record.json", self.record)
        write(self.path / "plan.json", plan)

    def finish(self, status, **fields):
        if status not in ("completed", "failed", "interrupted"):
            raise ValueError("Invalid terminal run status")
        self.record.update(status=status, finished_at=utc_now(), **fields)
        write(self.path / "record.json", self.record)
