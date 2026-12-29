"""Four-level relevance metrics on saved predictions; no model loading."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from ecom_posttrain.relevance.task import LABELS, parse_label

POSITIVE = 3  # AUC treats "fully relevant" as positive


def label_probabilities(logprobs: dict[str, Any] | None) -> list[float] | None:
    """Normalized probability of each label at the first generated token."""
    content = (logprobs or {}).get("content")
    if not content:
        return None
    scores = {}
    for option in [content[0], *(content[0].get("top_logprobs") or [])]:
        token = option["token"].strip()
        if token in {str(label) for label in LABELS}:
            scores[int(token)] = max(option["logprob"], scores.get(int(token), -math.inf))
    if not scores:
        return None
    # Labels outside the returned candidates are less likely than all of them.
    floor = min(scores.values()) - 5
    weights = [math.exp(scores.get(label, floor)) for label in LABELS]
    return [w / sum(weights) for w in weights]


def roc_auc(truth: list[bool], scores: list[float]) -> float:
    """Probability that a positive outranks a negative; ties count half."""
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    positives = sum(truth)
    negatives = len(truth) - positives
    if not positives or not negatives:
        return math.nan
    return (sum(r for r, t in zip(ranks, truth) if t) - positives * (positives + 1) / 2) / (positives * negatives)


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Score rows with ``response``, ``labels`` and optional ``logprobs``."""
    if not rows:
        raise ValueError("No predictions to evaluate")
    truth = [int(r["labels"]) for r in rows]
    predicted = [parse_label(r["response"]) for r in rows]
    confusion = Counter(zip(truth, predicted))
    f1 = {}
    for label in LABELS:
        hit = confusion[label, label]
        total = sum(t == label for t in truth) + sum(p == label for p in predicted)
        f1[label] = 2 * hit / total if total else 0.0
    probabilities = [label_probabilities(r.get("logprobs")) for r in rows]
    auc = None
    if all(probabilities):
        auc = roc_auc([t == POSITIVE for t in truth], [p[POSITIVE] for p in probabilities])
    return {
        "macro_f1": sum(f1.values()) / len(LABELS),
        "accuracy": sum(t == p for t, p in zip(truth, predicted)) / len(rows),
        "auc": auc,
        "f1": {str(k): v for k, v in f1.items()},
        "invalid": sum(p is None for p in predicted) / len(rows),
        "predicted": {str(label): sum(p == label for p in predicted) for label in LABELS},
        "num_samples": len(rows),
    }


def format_table(reports: dict[str, dict[str, Any]]) -> str:
    header = ["model", "macro_f1", "accuracy", "auc", *(f"f1_{label}" for label in LABELS), "invalid", "n"]
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    for name, r in reports.items():
        values = [r["macro_f1"], r["accuracy"], r["auc"], *r["f1"].values(), r["invalid"]]
        cells = ["-" if v is None else f"{v:.3f}" for v in values]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {r['num_samples']} |")
    return "\n".join(lines)
