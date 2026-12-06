"""Run one planned stage in an isolated process and retain its provenance."""
import importlib.metadata
import os
from pathlib import Path
import signal
import subprocess
import sys

from .records import PROJECT, RunRecord, checked, read, sha256, source_identity, utc_now, write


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
    write(store.path / "environment.json", dict(
        python=sys.version, executable=sys.executable,
        packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "")))
    env = dict(os.environ, G3R_MANAGED_RUN="1", G3R_PROJECT_ROOT=str(PROJECT),
               G3R_WRITE_ROOT=str(store.path), G3R_MODEL=plan["model"],
               G3R_PATHS_JSON=__import__("json").dumps(plan["paths"]))
    guard = PROJECT / "tools/runtime_guard"
    env["PYTHONPATH"] = os.pathsep.join((str(guard), str(PROJECT / "src"), env.get("PYTHONPATH", "")))
    process = None
    previous = signal.getsignal(signal.SIGTERM)

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Managed run interrupted")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with (store.path / "stdout.log").open("a") as log:
            process = subprocess.Popen(plan["command"], env=env, cwd=PROJECT,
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
