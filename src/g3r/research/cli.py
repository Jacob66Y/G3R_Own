"""Local project management; never sends GitHub messages or pushes."""
import argparse
import json
import subprocess
import sys
from .planning import build_plan, configuration
from .records import IDENTIFIER, PROJECT, checked, read, validate_experiment, write


def main(argv=None):
    parser = argparse.ArgumentParser(prog="g3r research")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="List committed research questions and status")
    p = sub.add_parser("runs", help="List local run states without scanning artifacts")
    p.add_argument("--root", default="local_only/runs")
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--recipe", required=True)
        p.add_argument("--paths")
    p = sub.add_parser("new")
    p.add_argument("identifier")
    for name in ("title", "question", "hypothesis"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--model", default="evaluated")
    for name in ("show", "resume"):
        p = sub.add_parser(name)
        p.add_argument("run")
    p = sub.add_parser("promote")
    for name in ("experiment", "baseline-run", "candidate-run", "output"):
        p.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action in ("plan", "run"):
            cfg, paths = configuration(args.recipe, args.paths)
            if args.action == "plan":
                print(json.dumps(build_plan(cfg, paths), indent=2))
            else:
                command = [sys.executable, "-m", "g3r.experiments.managed_pipeline", "mode=execute"]
                if args.paths:
                    command.append("paths_file=" + json.dumps(str(checked(args.paths))))
                for section, values in cfg.items():
                    for key, value in values.items():
                        command.append(section + "." + key + "=" + json.dumps(value))
                subprocess.run(command, check=True, cwd=PROJECT)
        elif args.action == "list":
            for path in sorted((PROJECT / "experiments").glob("*/experiment.json")):
                record = validate_experiment(read(path))
                print(f"{record['id']}\t{record['model']}\t{record['status']}\t{record['title']}")
        elif args.action == "runs":
            for path in sorted(checked(args.root).glob("*/record.json")):
                record = read(path)
                print(f"{record['run_id']}\t{record['stage']}\t{record['status']}\t{record['experiment']}")
        elif args.action == "new":
            if not IDENTIFIER.fullmatch(args.identifier):
                raise ValueError("Invalid experiment identifier")
            from g3r.cli.main import models
            if args.model not in models():
                raise ValueError("Unknown model")
            folder = PROJECT / "experiments" / args.identifier
            record = dict(schema_version=1, id=args.identifier, title=args.title, question=args.question,
                          hypothesis=args.hypothesis, model=args.model, baseline="evaluated-observed9-v1",
                          protocol="input_visible_scene_rigid_v3", owner="Jacob66Y", status="idea",
                          issue_url="", outcome=None, conclusion="")
            validate_experiment(record)
            folder.mkdir(exist_ok=False)
            write(folder / "experiment.json", record)
            (folder / "README.md").write_text(
                f"# {args.title}\n\nQuestion: {args.question}\n\nHypothesis: {args.hypothesis}\n\n"
                "Record the baseline, controlled changes, pilot budget, run IDs, results and conclusion here.\n")
            print(folder)
        elif args.action == "show":
            print(json.dumps(read(checked(args.run) / "record.json"), indent=2))
        elif args.action == "resume":
            from .execution import execute
            print(execute(read(checked(args.run) / "plan.json"), resume=True))
        else:
            from .promotion import prepare
            print(prepare(args.experiment, args.baseline_run, args.candidate_run, args.output))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
