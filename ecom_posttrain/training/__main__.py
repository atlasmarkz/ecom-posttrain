"""Command line for the training stages.

    python -m ecom_posttrain.training train sft dpo grpo --run demo
    python -m ecom_posttrain.training evaluate base sft dpo grpo --run demo
    python -m ecom_posttrain.training merge grpo --run demo
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ecom_posttrain._console import setup_console
from ecom_posttrain.evaluation.evaluate_model import evaluate_file, format_table
from ecom_posttrain.paths import REPO_ROOT
from ecom_posttrain.training import launch
from ecom_posttrain.training.config import STAGES, parse_overrides, profile_names
from ecom_posttrain.training.runs import Run


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run", required=True, help="run name; stages of one run build on each other")
    common.add_argument("--root", type=Path, default=os.environ.get("ECOM_RUNS_ROOT", REPO_ROOT / "output" / "runs"))
    hardware = argparse.ArgumentParser(add_help=False)
    hardware.add_argument("--profile", choices=profile_names(), help="default: detected from the GPU")
    hardware.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override an ms-swift argument")

    parser = argparse.ArgumentParser(prog="ecom-train", description="ms-swift training stages")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train", parents=[common, hardware])
    p.add_argument("stages", nargs="+", choices=STAGES)
    p.add_argument("--parent", choices=("base", *STAGES), help="start from another stage; single stage only")
    p = commands.add_parser("evaluate", parents=[common, hardware])
    p.add_argument("sources", nargs="+", choices=("base", *STAGES))
    p.add_argument("--limit", type=int)
    p = commands.add_parser("merge", parents=[common])
    p.add_argument("stage", choices=STAGES)
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    run = Run(Path(args.root).resolve(), args.run)
    if args.command == "merge":
        print(launch.merge(run, args.stage))
        return 0

    if args.command == "train" and args.parent and len(args.stages) > 1:
        parser.error("--parent applies to a single stage")
    launch.require_colab(args.profile or "")
    profile = args.profile or launch.detect_profile()
    overrides = parse_overrides(args.set)
    if args.command == "train":
        for stage in sorted(args.stages, key=STAGES.index):
            print(f"{stage}: {launch.train(run, stage, profile, overrides, args.parent)}")
        return 0

    reports = {s: evaluate_file(launch.predict(run, s, profile, overrides, args.limit)) for s in args.sources}
    path = run.dir / "eval" / "report.json"
    path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(format_table(reports))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
