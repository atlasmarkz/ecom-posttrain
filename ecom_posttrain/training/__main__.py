"""Command line for the relevance pipeline. One run goes through, in order:

    ecom-train prepare --run demo                  # KuaiSearch splits
    ecom-train train label --run demo              # label-only baseline
    ecom-train reason --run demo --teacher local   # teacher explains the labels
    ecom-train train sft --run demo
    ecom-train sample --run demo                   # SFT model answers N times
    ecom-train train dpo grpo --run demo
    ecom-train evaluate base label sft dpo grpo teacher --run demo
    ecom-train merge grpo --run demo
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ecom_posttrain._console import setup_console
from ecom_posttrain.llm.client import read_jsonl
from ecom_posttrain.llm.serve import connect, load_teacher
from ecom_posttrain.paths import CONFIG_DIR, REPO_ROOT
from ecom_posttrain.relevance import data, metrics, synthesis
from ecom_posttrain.training import launch
from ecom_posttrain.training.config import STAGES, parse_overrides, profile_names, serving_config
from ecom_posttrain.training.runs import Run


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run", required=True, help="run name; stages of one run build on each other")
    common.add_argument("--root", type=Path, default=os.environ.get("ECOM_RUNS_ROOT", REPO_ROOT / "output" / "runs"))
    hardware = argparse.ArgumentParser(add_help=False)
    hardware.add_argument("--profile", choices=profile_names(), help="default: detected from the GPU")
    swift = argparse.ArgumentParser(add_help=False)
    swift.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override an ms-swift argument")
    teacher = argparse.ArgumentParser(add_help=False)
    teacher.add_argument("--teacher", default="local", help="name in configs/teachers or a YAML path (default: local)")
    teacher.add_argument("--teacher-set", action="append", default=[], metavar="KEY=VALUE",
                         help="override a teacher setting, e.g. model=Qwen/Qwen3.5-4B")

    parser = argparse.ArgumentParser(prog="ecom-train", description="Search relevance post-training with ms-swift")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", parents=[common], help="download the labels and split them")
    p.add_argument("--train-size", type=int, help="default: all training rows")
    p.add_argument("--test-size", type=int, help="default: the full published test split")
    commands.add_parser("reason", parents=[common, hardware, teacher], help="teacher explains the human labels")
    p = commands.add_parser("sample", parents=[common, hardware], help="build DPO and GRPO data from the SFT model")
    p.add_argument("--rows", type=int, default=8000)
    p.add_argument("--samples", type=int, default=5, help="answers per row")
    p = commands.add_parser("train", parents=[common, hardware, swift])
    p.add_argument("stages", nargs="+", choices=STAGES)
    p.add_argument("--parent", choices=("base", *STAGES), help="start from another stage; single stage only")
    p = commands.add_parser("evaluate", parents=[common, hardware, swift, teacher])
    p.add_argument("sources", nargs="+", choices=("base", *STAGES, "teacher"))
    p = commands.add_parser("merge", parents=[common])
    p.add_argument("stage", choices=STAGES)
    return parser


def _teacher(args: argparse.Namespace, profile: str) -> dict:
    config = serving_config(profile, load_teacher(args.teacher))
    return {**config, **parse_overrides(args.teacher_set)}


def _reason(run: Run, teacher: dict) -> None:
    if (run.data_dir / "reasoning.json").exists():
        print("reason: already finished")
        return
    with connect(teacher, run.dir / "logs" / "teacher.log") as client:
        synthesis.write_reasoning(client, run.data_dir)


def _sample(run: Run, rows: int, samples: int) -> None:
    if (run.data_dir / "samples.json").exists():
        print("sample: already finished")
        return
    # Profile limits are for the larger teacher; the student fits every supported GPU.
    server = load_teacher(str(CONFIG_DIR / "student_server.yaml"))
    server["model"] = str(launch.merge(run, "sft"))
    with connect(server, run.dir / "logs" / "student.log") as client:
        synthesis.sample_answers(client, run.data_dir, rows, samples)


def _evaluate(run: Run, profile: str, args: argparse.Namespace) -> None:
    path = run.dir / "eval" / "report.json"
    reports = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for source in args.sources:
        if source == "teacher":
            config = _teacher(args, profile)
            name = f"teacher:{Path(config['model']).name}"
            with connect(config, run.dir / "logs" / "teacher.log") as client:
                output = synthesis.predict(client, run.data_dir, path.parent / f"teacher-{Path(config['model']).name}.jsonl")
        else:
            name, output = source, launch.predict(run, source, profile, parse_overrides(args.set))
        reports[name] = metrics.evaluate(read_jsonl(output))
        path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics.format_table(reports))
    print(path)


def main(argv: list[str] | None = None) -> int:
    setup_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    run = Run(Path(args.root).resolve(), args.run)
    if args.command == "prepare":
        data.prepare(run.data_dir, args.train_size, args.test_size)
        return 0
    if args.command == "merge":
        print(launch.merge(run, args.stage))
        return 0

    if args.command == "train" and args.parent and len(args.stages) > 1:
        parser.error("--parent applies to a single stage")
    if args.command == "reason" and "base_url" in load_teacher(args.teacher):
        # A hosted teacher needs no GPU, so this step may run anywhere.
        _reason(run, {**load_teacher(args.teacher), **parse_overrides(args.teacher_set)})
        return 0
    launch.require_colab(args.profile or "")
    profile = args.profile or launch.detect_profile()
    if args.command == "reason":
        _reason(run, _teacher(args, profile))
    elif args.command == "sample":
        _sample(run, args.rows, args.samples)
    elif args.command == "train":
        for stage in sorted(args.stages, key=STAGES.index):
            print(f"{stage}: {launch.train(run, stage, profile, parse_overrides(args.set), args.parent)}")
    else:
        _evaluate(run, profile, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
