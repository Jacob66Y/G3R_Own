"""Run one planned stage in an isolated process and retain its provenance."""
import importlib.metadata
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile

from .records import PROJECT, RunRecord, checked, git_command, read, sha256, source_identity, utc_now, write


def verify_inputs(plan):
    for key, item in plan["inputs"].items():
        path = Path(item["path"])
        if key == "prepared":
            path = path / "prepare_complete.json"
        if sha256(path) != item["sha256"]:
            raise ValueError("Input changed since planning: " + key)
        if key == "prepared":
            for name, digest in item.items():
                if name not in ("path", "sha256") and sha256(Path(item["path"]) / name) != digest:
                    raise ValueError("Prepared input changed: " + name)


def snapshot_source(run_path, resume=False, root=PROJECT, commit="HEAD"):
    """Archive committed source once; verify every extracted file on resume."""
    target = run_path / "source"
    archive = run_path / "source.tar"
    receipt = run_path / "source_snapshot.json"
    if resume:
        record = read(receipt)
        if sha256(archive) != record["archive_sha256"]:
            raise ValueError("Source archive changed")
        actual = {str(path.relative_to(target)): sha256(path)
                  for path in target.rglob("*") if path.is_file()}
        if actual != record["files"]:
            raise ValueError("Source snapshot changed")
        return target
    with archive.open("wb") as stream:
        subprocess.run([*git_command(root), "archive", "--format=tar", commit],
                       stdout=stream, check=True)
    target.mkdir()
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        for member in members:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe member in committed source archive: " + member.name)
        stream.extractall(target, members=members)
    files = {str(path.relative_to(target)): sha256(path)
             for path in target.rglob("*") if path.is_file()}
    write(receipt, dict(archive_sha256=sha256(archive), files=files))
    return target


def execute(plan, resume=False):
    source = source_identity()
    verify_inputs(plan)
    store = RunRecord(plan["run_root"], plan["run_id"])
    if resume:
        old = read(store.path / "record.json")
        if old["status"] not in ("failed", "interrupted") or plan["stage"] != "train":
            raise ValueError("Resume requires a failed/interrupted training run")
        if source["dirty"] or source["fingerprint"] != old["source"]["fingerprint"]:
            raise ValueError("Resume requires unchanged committed execution code/configuration")
        store.record = old
        store.record.setdefault("attempts", []).append(dict(status=old["status"], finished_at=old.get("finished_at")))
        store.record.update(status="running", resumed_at=utc_now())
        write(store.path / "record.json", store.record)
    else:
        store.create(plan, source)
    process = None
    previous = signal.getsignal(signal.SIGTERM)

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Managed run interrupted")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        snapshot = snapshot_source(store.path, resume=resume, commit=source.get("commit", "HEAD"))
        write(store.path / "environment.json", dict(
            python=sys.version, executable=sys.executable,
            packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "")))
        env = dict(os.environ, G3R_MANAGED_RUN="1", G3R_PROJECT_ROOT=str(snapshot),
                   G3R_WRITE_ROOT=str(store.path), G3R_MODEL=plan["model"],
                   G3R_PATHS_JSON=__import__("json").dumps(plan["paths"]),
                   PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = os.pathsep.join((str(snapshot / "tools/runtime_guard"),
            str(snapshot / "src"), env.get("PYTHONPATH", "")))
        with (store.path / "stdout.log").open("a") as log:
            process = subprocess.Popen(plan["command"], env=env, cwd=snapshot,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print(f"Run {plan['run_id']}; log: {store.path / 'stdout.log'}", flush=True)
            returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, plan["command"])
        result = read(store.path / "result.json")
        if result.get("complete") is not True or result.get("model") != plan["model"]:
            raise ValueError("Worker did not publish a matching completion record")
        store.finish("completed", result_sha256=sha256(store.path / "result.json"))
    except BaseException as error:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        store.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    return store.path
