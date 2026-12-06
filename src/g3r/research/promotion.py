"""Prepare local evidence for reviewed shared-repository promotion; never push."""
from .records import checked, read, sha256, source_identity, validate_experiment, write


def evidence(run):
    root = checked(run)
    record = read(root / "record.json")
    result_path = root / "result.json"
    if record["status"] != "completed" or record["stage"] != "evaluate":
        raise ValueError("Promotion requires completed real evaluation runs")
    if sha256(result_path) != record.get("result_sha256"):
        raise ValueError("Run result was modified")
    result = read(result_path)
    if result.get("validation") != "real_backend_completed" or not result.get("artifacts"):
        raise ValueError("Run has no real evaluation artifacts")
    for name, digest in result["artifacts"].items():
        path = checked(root / "artifacts" / name)
        if not path.is_relative_to(root / "artifacts") or sha256(path) != digest:
            raise ValueError("Evaluation artifact changed")
    return record, result


def prepare(experiment_path, baseline_run, candidate_run, output):
    experiment = validate_experiment(read(experiment_path))
    if experiment["status"] != "concluded" or experiment.get("outcome") != "supported":
        raise ValueError("Promotion requires a concluded, supported experiment")
    baseline, b = evidence(baseline_run)
    candidate, c = evidence(candidate_run)
    if checked(baseline_run) == checked(candidate_run):
        raise ValueError("Baseline and candidate must be distinct runs")
    if candidate["experiment"] != experiment["id"] or candidate["model"] != experiment["model"]:
        raise ValueError("Candidate does not belong to the experiment/model")
    for key in ("protocol", "dataset_id", "split_id", "dataset_sha256", "split_sha256", "evaluation_contract_sha256"):
        if not b.get(key) or b[key] != c.get(key):
            raise ValueError("Evaluation comparison mismatch: " + key)
    if c["protocol"] != experiment["protocol"]:
        raise ValueError("Experiment/evaluation protocol mismatch")
    source = source_identity()
    if source["dirty"] or candidate["source"]["fingerprint"] != source["fingerprint"]:
        raise ValueError("Candidate was not evaluated with the current committed execution code")
    packet = dict(schema_version=1, status="ready_for_review", experiment=experiment["id"],
                  source=source, conclusion=experiment["conclusion"],
                  comparison={key: c[key] for key in ("protocol", "dataset_id", "split_id")},
                  baseline=dict(run_id=baseline["run_id"], source=baseline["source"], artifacts=b["artifacts"]),
                  candidate=dict(run_id=candidate["run_id"], source=candidate["source"], artifacts=c["artifacts"]),
                  shared_push_performed=False)
    output = checked(output)
    if output.exists():
        raise FileExistsError(output)
    write(output, packet)
    return output
