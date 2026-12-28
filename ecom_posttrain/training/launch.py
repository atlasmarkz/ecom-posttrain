"""Launches ms-swift for each stage and records what was produced."""
from __future__ import annotations

import datetime
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from ecom_posttrain.paths import REPO_ROOT
from ecom_posttrain.training.config import build_config
from ecom_posttrain.training.runs import Run

PARENT = {"label": "base", "sft": "base", "dpo": "sft", "grpo": "dpo"}
SUPERVISED = ("label", "sft")


def on_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ


def require_colab(profile: str) -> None:
    if profile != "smoke" and not on_colab():
        raise RuntimeError(
            "Training runs on Google Colab: open notebooks/train_on_colab.ipynb there. "
            "Only --profile smoke is available on this machine."
        )


def detect_profile() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU attached. In Colab choose Runtime > Change runtime type > GPU.")
    # is_bf16_supported() also reports emulated support, which T4 has.
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return "large" if memory_gb > 20 and torch.cuda.is_bf16_supported(including_emulation=False) else "t4"


def swift(command: str, *args: str) -> None:
    if importlib.util.find_spec("swift") is None:
        raise RuntimeError("ms-swift is not installed: pip install -e '.[train]'")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")]))}
    subprocess.run([sys.executable, "-m", "swift.cli.main", command, *args], check=True, env=env)


def _git_commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return result.stdout.strip() or None


def resolve_adapter(run: Run, source: str) -> Path | None:
    """``base`` means no adapter; otherwise a stage of this run."""
    return None if source == "base" else run.checkpoint(source)


def train(run: Run, stage: str, profile: str, overrides: dict[str, Any], parent: str | None = None) -> Path:
    """Run one stage, resuming an interrupted one. A finished stage is left untouched."""
    require_colab(profile)
    if run.record(stage):
        print(f"{stage}: already finished, using {run.checkpoint(stage)}")
        return run.checkpoint(stage)

    parent = parent or PARENT[stage]
    adapter = resolve_adapter(run, parent)
    config = build_config(stage, profile, overrides, run.data_dir)
    config.update(output_dir=str(run.stage_dir(stage)), add_version=False)
    resume = run.last_checkpoint(stage)
    if resume:
        config["resume_from_checkpoint"] = str(resume)
    elif adapter:
        config["adapters"] = [str(adapter)]
    if adapter and stage not in SUPERVISED:
        # The reference policy stays at the parent checkpoint, also when resuming.
        config["ref_adapters"] = [str(adapter)]

    run.dir.mkdir(parents=True, exist_ok=True)
    config_path = run.config_path(stage)
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    swift("sft" if stage in SUPERVISED else "rlhf", str(config_path))

    checkpoint = run.selected_checkpoint(stage)
    run.write_record(stage, {
        "stage": stage,
        "parent": parent,
        "checkpoint": str(checkpoint.relative_to(run.dir)),
        "model": config["model"],
        "profile": profile,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "ms_swift": importlib.metadata.version("ms-swift"),
    })
    return checkpoint


def _model_args(run: Run, source: str, model: str) -> list[str]:
    adapter = resolve_adapter(run, source)
    # The base model comes from Hugging Face in training; without this flag
    # ms-swift downloads a second copy from ModelScope.
    return [*(["--adapters", str(adapter)] if adapter else ["--model", model]), "--use_hf", "true"]


def predict(run: Run, source: str, profile: str, overrides: dict[str, Any]) -> Path:
    """Label the test split with ``base`` or a finished stage; one token per row is enough."""
    require_colab(profile)
    config = build_config("sft", profile, overrides)
    output = run.dir / "eval" / f"{source}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)  # ms-swift appends to an existing file
    swift(
        "infer", *_model_args(run, source, config["model"]),
        "--torch_dtype", config["torch_dtype"],
        "--enable_thinking", "false",
        "--val_dataset", str(run.data_dir / "label_test.jsonl"),
        "--load_data_args", "false",
        "--result_path", str(output),
        "--stream", "false",
        "--temperature", "0",
        "--max_new_tokens", "1",
        "--logprobs", "true",
        "--top_logprobs", "20",
        "--max_batch_size", str(config["per_device_eval_batch_size"]),
    )
    return output


def merge(run: Run, stage: str) -> Path:
    """Merge a stage's adapter into a standalone Hugging Face model."""
    output = run.dir / f"{stage}-merged"
    swift("export", "--adapters", str(run.checkpoint(stage)), "--use_hf", "true", "--merge_lora", "true",
          "--output_dir", str(output), "--exist_ok", "true")
    return output
