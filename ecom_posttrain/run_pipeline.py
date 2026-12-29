"""Local pipeline: data preparation and the template demos.

Training, model evaluation and adapter merging run on Colab through
``ecom_posttrain.training``. Any failing step stops the pipeline.

    python -m ecom_posttrain.run_pipeline data
    python -m ecom_posttrain.run_pipeline data demo
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ecom_posttrain._console import setup_console
from ecom_posttrain.paths import PROCESSED_DIR, REPO_ROOT


def data_steps(regenerate: int | None) -> list[list[str]]:
    dataset = PROCESSED_DIR.parent
    steps = [["data.process_data", "--input_dir", str(dataset), "--output_dir", str(PROCESSED_DIR)]]
    if regenerate:
        steps.insert(0, ["data.prepare_data", "--num_products", str(regenerate), "--output_dir", str(dataset)])
    return steps


def demo_steps(output: Path) -> list[list[str]]:
    """Hard-coded templates and simulated metrics; no model is involved."""
    products = str(PROCESSED_DIR / "products_tagged.json")
    steps = []
    for mode in ("baseline", "tuned"):
        steps += [
            ["generation.generate_content", "--input_path", products, "--mode", mode,
             "--output_path", str(output / f"{mode}.json")],
            ["generation.content_filter", "--input_path", str(output / f"{mode}.json"),
             "--source_path", products, "--output_path", str(output / f"{mode}_filtered.json")],
        ]
    return steps + [
        ["generation.post_process", "--input_path", str(output / "tuned_filtered.json"),
         "--output_path", str(output / "final_content.json")],
        ["evaluation.ab_test", "--control_path", str(output / "baseline_filtered.json"),
         "--experiment_path", str(output / "tuned_filtered.json"),
         "--output_path", str(output / "ab_test_result.json")],
        ["model.multi_modal_align", "--data_path", str(PROCESSED_DIR / "multimodal_train.jsonl"),
         "--output_dir", str(output / "multimodal_align")],
    ]


def main(argv: list[str] | None = None) -> int:
    setup_console()
    parser = argparse.ArgumentParser(description="Local data preparation and template demos")
    parser.add_argument("groups", nargs="+", choices=("data", "demo"))
    parser.add_argument("--regenerate", type=int, metavar="N", help="synthesize N products per language first")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "output" / "demo")
    args = parser.parse_args(argv)

    steps = []
    if "data" in args.groups:
        steps += data_steps(args.regenerate)
    if "demo" in args.groups:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        steps += demo_steps(args.output_dir.resolve())
    for module, *options in steps:
        print(f"\n▶ {module}", flush=True)
        subprocess.run([sys.executable, "-m", f"ecom_posttrain.{module}", *options], check=True, cwd=REPO_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
