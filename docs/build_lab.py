"""Build the data behind docs/index.html from real run directories.

    python docs/build_lab.py                                   # rebuild docs/lab/data.js
    python docs/build_lab.py --add output/runs/demo --id demo

``--add`` condenses one ``ecom-train`` run into ``docs/lab/data/<id>.json``, which
is small enough to commit. ``--extra grpo_no_dpo=output/runs/nodpo/grpo`` adds a stage
of another run on the same test rows under a name that the page knows (see
``EXTRAS``); repeat it for several. ``docs/lab/notes/<id>.json`` holds the date,
hardware, headline and findings, which no log can supply.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS.parent))

from ecom_posttrain.llm.client import read_jsonl  # noqa: E402
from ecom_posttrain.relevance.metrics import evaluate, label_probabilities  # noqa: E402

LAB = DOCS / "lab"
STAGES = ("label", "sft", "dpo", "grpo")
EXTRAS = ("grpo_no_dpo", "sft_weighted", "dpo_weighted", "grpo_weighted")
CURVES = ("loss", "eval_loss", "token_acc", "eval_token_acc", "rewards/margins", "eval_rewards/margins",
          "rewards/accuracies", "eval_rewards/accuracies", "reward", "kl")
RESAMPLES, EXAMPLES, EXPLANATIONS, MAX_POINTS = 1000, 300, 24, 300


def _macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    counts = np.bincount(truth * 5 + predicted, minlength=20).reshape(4, 5)  # column 4: invalid answer
    hits = np.diag(counts[:, :4])
    return float(np.mean(2 * hits / np.maximum(counts.sum(1) + counts[:, :4].sum(0), 1)))


def _auc(positive: np.ndarray, scores: np.ndarray) -> float:
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    p = positive.sum()
    return float((ranks[positive].sum() - p * (p + 1) / 2) / (p * (len(scores) - p)))


def _interval(values: list[float]) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def score(predictions: dict[str, list[dict[str, Any]]], baseline: str = "label") -> dict[str, Any]:
    """Point scores with paired bootstrap intervals over the shared test rows."""
    arrays, models = {}, {}
    for name, rows in predictions.items():
        report = evaluate(rows)
        truth = np.array([int(r["labels"]) for r in rows])
        predicted = np.array([4 if r["label"] is None else r["label"] for r in rows])
        top = np.array([r["p"][3] for r in rows])
        assert abs(_macro_f1(truth, predicted) - report["macro_f1"]) < 1e-9
        assert abs(_auc(truth == 3, top) - report["auc"]) < 1e-9
        arrays[name] = (truth, predicted, top)
        models[name] = {k: report[k] for k in ("macro_f1", "accuracy", "auc", "f1", "predicted", "invalid")}
    rng, size = np.random.default_rng(0), len(next(iter(arrays.values()))[0])
    draws: dict[str, dict[str, list[float]]] = {n: {"macro_f1": [], "accuracy": [], "auc": []} for n in arrays}
    for _ in range(RESAMPLES):
        rows = rng.integers(size, size=size)
        for name, (truth, predicted, top) in arrays.items():
            t, p = truth[rows], predicted[rows]
            draws[name]["macro_f1"].append(_macro_f1(t, p))
            draws[name]["accuracy"].append(float(np.mean(t == p)))
            draws[name]["auc"].append(_auc(t == 3, top[rows]))
    for name, model in models.items():
        model["interval"] = {k: _interval(v) for k, v in draws[name].items()}
        if name != baseline:
            model["vs_baseline"] = {
                k: _interval(np.subtract(v, draws[baseline][k])) for k, v in draws[name].items()
            }
    return models


def _seconds(text: str) -> int:
    return sum(int(n) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit] for n, unit in re.findall(r"(\d+)([dhms])", text))


def curves(path: Path) -> dict[str, Any]:
    """Logged values per step. A resumed stage logs some steps twice and restarts its clock."""
    series: dict[str, dict[int, float]] = {k: {} for k in CURVES}
    clock: dict[int, int] = {}
    memory, step, steps, before = 0.0, 0, 0, 0
    for row in read_jsonl(path):
        if "global_step/max_steps" not in row:
            continue
        previous = step
        step, steps = map(int, row["global_step/max_steps"].split("/"))
        if step < previous:
            before = max((t for s, t in clock.items() if s < step), default=0)
        if "elapsed_time" in row:
            clock[step] = before + _seconds(row["elapsed_time"])
        memory = max(memory, row.get("memory(GiB)", 0))
        for key in CURVES:
            if key in row:
                series[key][step] = float(f"{row[key]:.4g}")
    points = {k: [[s, v[s]] for s in sorted(v)] for k, v in series.items() if v}
    thin = {k: v[:: max(1, -(-len(v) // MAX_POINTS))] for k, v in points.items()}
    minutes = round(clock[max(clock)] / 60) if clock else 0
    time = f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"
    return {"steps": steps, "time": time, "memory_gib": memory, "series": thin}


def _predictions(path: Path, order: list[int]) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if "id" in rows[0]:  # teacher answers are saved in completion order
        by_id = {r["id"]: r for r in rows}
        rows = [by_id[i] for i in order]
    for row in rows:
        row["p"] = label_probabilities(row["logprobs"])
        row["label"] = max(range(4), key=row["p"].__getitem__)
    return rows


def condense(run: Path, run_id: str, notes: dict[str, Any], extras: dict[str, Path]) -> dict[str, Any]:
    data = run / "data"
    tests = read_jsonl(data / "rows_test.jsonl")
    order = [r["id"] for r in tests]
    files = {s: run / "eval" / f"{s}.jsonl" for s in ("base", *STAGES)}
    files |= {name: stage.parent / "eval" / f"{stage.name}.jsonl" for name, stage in extras.items()}
    teachers = sorted((run / "eval").glob("teacher-*.jsonl"))
    if teachers:
        files["teacher"] = teachers[0]
    predictions = {name: _predictions(path, order) for name, path in files.items() if path.exists() or name in extras}
    truth = [str(r["label"]) for r in tests]
    assert all([str(r["labels"]) for r in rows] == truth for rows in predictions.values())

    logs = {s: run / s / "logging.jsonl" for s in STAGES}
    logs |= {name: stage / "logging.jsonl" for name, stage in extras.items()}
    picked = sorted(random.Random(0).sample(range(len(tests)), min(EXAMPLES, len(tests))))
    return {
        "id": run_id,
        **notes,
        "teacher": teachers[0].stem.removeprefix("teacher-") if teachers else None,
        "sizes": {n: sum(1 for _ in (data / f"rows_{n}.jsonl").open(encoding="utf-8")) for n in ("train", "valid", "test")},
        "test_labels": {str(k): truth.count(str(k)) for k in range(4)},
        "samples": json.loads((data / "samples.json").read_text(encoding="utf-8")),
        "models": score(predictions),
        "training": {s: curves(p) for s, p in logs.items() if p.exists() or s in extras},
        "examples": [
            {**{k: tests[i][k] for k in ("query", "item_title", "brand", "attr_value", "label")},
             "p": {name: [round(100 * v) for v in rows[i]["p"]] for name, rows in predictions.items()}}
            for i in picked
        ],
        "explanations": _explanations(data),
    }


def _explanations(data: Path) -> list[dict[str, Any]]:
    """Training rows with the teacher's explanation and the student's sampled answers."""
    rows = {r["id"]: r for r in read_jsonl(data / "rows_train.jsonl")}
    reasons = {r["id"]: r["reasoning"] for r in read_jsonl(data / "reasoning_train.jsonl") if r["reasoning"]}
    samples = [s for s in read_jsonl(data / "samples.jsonl") if s["id"] in reasons]
    samples.sort(key=lambda s: s["id"])
    return [
        {**{k: rows[s["id"]][k] for k in ("query", "item_title", "label")}, "teacher": reasons[s["id"]],
         "student": [a["text"].strip() for a in s["answers"] if a["complete"]][:5]}
        for s in random.Random(0).sample(samples, min(EXPLANATIONS, len(samples)))
    ]


def deployment() -> dict[str, Any]:
    """The measured RTX 3060 runs, averaged over their repetitions."""
    record = json.loads((DOCS / "verification" / "local_3060_2026-10-22.json").read_text(encoding="utf-8"))
    out = []
    for run in record["runs"]:
        config, points = run["config"], run.get("benchmark") or []
        middle = {k: round(median(p[k] for p in points), 2) for k in ("prefill_tps", "decode_tps")} if points else {}
        out.append({
            **{k: config[k] for k in ("model", "quantization", "attention")}, "status": run["status"],
            "message": run["message"], **middle,
            # Loading can need more memory than inference; an unfinished run has no summary.
            "peak_mb": round((run.get("result") or max(points, key=lambda p: p["peak_allocated_mb"]))["peak_allocated_mb"])
            if points else None,
            "tasks": {t["task"]: t["acc"] for t in run.get("task_scores") or []},
        })
    return {"date": record["date"], "runs": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--add", type=Path, metavar="RUN_DIR")
    parser.add_argument("--id")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=RUN_DIR/STAGE")
    args = parser.parse_args()
    if args.add:
        if not args.id:
            parser.error("--add needs --id")
        notes = json.loads((LAB / "notes" / f"{args.id}.json").read_text(encoding="utf-8"))
        extras = {name: Path(stage) for name, _, stage in (e.partition("=") for e in args.extra)}
        if unknown := extras.keys() - set(EXTRAS):
            parser.error(f"--extra accepts {', '.join(EXTRAS)}, not {', '.join(unknown)}")
        run = condense(args.add, args.id, notes, extras)
        (LAB / "data").mkdir(parents=True, exist_ok=True)
        (LAB / "data" / f"{args.id}.json").write_text(
            json.dumps(run, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in (LAB / "data").glob("*.json")]
    runs.sort(key=lambda r: (r["date"], r["sizes"]["train"]), reverse=True)
    bundle = json.dumps({"runs": runs, "deployment": deployment()}, ensure_ascii=False, separators=(",", ":"))
    # A script instead of JSON, so the page also opens from disk without a server.
    (LAB / "data.js").write_text(f"window.LAB = {bundle};\n", encoding="utf-8")
    print(f"docs/lab/data.js: {len(runs)} run(s), {len(bundle) // 1024} KB")


if __name__ == "__main__":
    main()
