"""Training data made with models: reasoning for SFT, pairs for DPO, prompts for GRPO.

Follows TaoSR1 (arXiv:2508.12365): a stronger model explains the human labels;
the SFT model is then sampled several times per training row. Mixed results
become DPO pairs and GRPO prompts, and rows it never solves are corrected with
the stronger model's answer.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ecom_posttrain.llm.client import ChatClient, map_to_jsonl, read_jsonl, write_jsonl
from ecom_posttrain.relevance.data import to_chat
from ecom_posttrain.relevance.task import (
    LABELS,
    build_answer,
    build_prompt,
    build_reasoning_prompt,
    clean_reasoning,
    parse_label,
    strip_thinking,
)

ATTEMPTS = 3


def _report(path: Path, values: dict[str, Any]) -> None:
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(values, ensure_ascii=False), flush=True)


def write_reasoning(client: ChatClient, data_dir: Path) -> None:
    """Ask the teacher to justify every training and validation label."""

    def explain(row: dict[str, Any]) -> dict[str, Any]:
        prompt = build_reasoning_prompt(row)
        for attempt in range(ATTEMPTS):
            text = client.text(prompt, max_tokens=300, temperature=0.3 + 0.3 * attempt)
            reasoning = clean_reasoning(text, row["label"])
            if reasoning:
                return {"id": row["id"], "reasoning": reasoning}
        return {"id": row["id"], "reasoning": None, "rejected": text}

    counts = {}
    for name in ("valid", "train"):
        rows = read_jsonl(data_dir / f"rows_{name}.jsonl")
        results = map_to_jsonl(rows, explain, data_dir / f"reasoning_{name}.jsonl", client.concurrency)
        kept = [to_chat(row, r["reasoning"]) for row, r in zip(rows, results) if r["reasoning"]]
        if len(kept) < 0.8 * len(rows):
            raise RuntimeError(f"Only {len(kept)}/{len(rows)} usable answers; see reasoning_{name}.jsonl")
        write_jsonl(data_dir / f"sft_{name}.jsonl", kept)
        counts[name] = {"rows": len(rows), "kept": len(kept)}
    _report(data_dir / "reasoning.json", {"teacher": client.model, **counts, "usage": dict(client.usage)})


def sample_answers(client: ChatClient, data_dir: Path, num_rows: int, num_samples: int, seed: int = 42) -> None:
    """Sample the SFT model on training rows and build the DPO and GRPO files."""
    rows = read_jsonl(data_dir / "rows_train.jsonl")
    rows = random.Random(seed).sample(rows, min(num_rows, len(rows)))

    def sample(row: dict[str, Any]) -> dict[str, Any]:
        choices = client.choices(build_prompt(row), n=num_samples, temperature=1.0, top_p=0.95, max_tokens=300)
        # A truncated answer never ends, so it must not become a training target.
        return {"id": row["id"], "answers": [
            {"text": strip_thinking(c["message"].get("content")), "complete": c.get("finish_reason") == "stop"} for c in choices
        ]}

    samples = map_to_jsonl(rows, sample, data_dir / "samples.jsonl", client.concurrency)
    reasoning = {r["id"]: r["reasoning"] for r in read_jsonl(data_dir / "reasoning_train.jsonl")}
    pairs, prompts, stats = build_preferences(rows, samples, reasoning, seed)
    held_out = max(1, len(pairs) // 20)
    write_jsonl(data_dir / "dpo_valid.jsonl", pairs[:held_out])
    write_jsonl(data_dir / "dpo_train.jsonl", pairs[held_out:])
    write_jsonl(data_dir / "grpo_train.jsonl", prompts)
    _report(data_dir / "samples.json", stats)


def build_preferences(
    rows: list[dict[str, Any]], samples: list[dict[str, Any]], reasoning: dict[int, str | None], seed: int
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    rng = random.Random(seed)
    pairs, undecided, outcome, first = [], {label: [] for label in LABELS}, Counter(), 0
    for row, sample in zip(rows, samples):
        label, answers = row["label"], sample["answers"]
        graded = [(a, parse_label(a["text"]) == label) for a in answers]
        first += graded[0][1]
        right = [a["text"].strip() for a, ok in graded if ok and a["complete"]]
        wrong = [a["text"].strip() for a, ok in graded if not ok and a["complete"] and a["text"].strip()]
        solved = sum(ok for _, ok in graded)
        kind = "always" if solved == len(graded) else "sometimes" if solved else "never"
        outcome[kind] += 1
        if kind == "sometimes":
            undecided[label].append(row)
        chosen = rng.choice(right) if right else None
        if kind == "never" and reasoning.get(row["id"]):
            chosen = build_answer(label, reasoning[row["id"]])
        if chosen and wrong:
            pairs.append({
                "id": row["id"],
                "source": "self" if kind == "sometimes" else "teacher",
                "messages": [{"role": "user", "content": build_prompt(row)}, {"role": "assistant", "content": chosen}],
                "rejected_response": rng.choice(wrong),
            })
    rng.shuffle(pairs)

    # Balanced labels: TaoSR1 found skewed GRPO data hurts the rare classes.
    per_label = min(map(len, undecided.values()))
    prompts = [
        {"id": row["id"], "messages": [{"role": "user", "content": build_prompt(row)}], "relevance": label}
        for label, candidates in undecided.items() for row in rng.sample(candidates, per_label)
    ]
    rng.shuffle(prompts)
    if not pairs or not prompts:
        raise RuntimeError(f"Not enough mixed answers to build DPO and GRPO data: {dict(outcome)}")
    stats = {
        "rows": len(rows), "pass@1": first / len(rows),
        f"pass@{len(samples[0]['answers'])}": 1 - outcome["never"] / len(rows),
        "outcome": dict(outcome), "pairs": dict(Counter(p["source"] for p in pairs)), "grpo_prompts": len(prompts),
    }
    return pairs, prompts, stats


def predict(client: ChatClient, data_dir: Path, output: Path) -> Path:
    """Zero-shot labels of a served or hosted model on the test split."""

    def classify(row: dict[str, Any]) -> dict[str, Any]:
        choice = client.choices(row["messages"][0]["content"], max_tokens=1, temperature=0, logprobs=True, top_logprobs=20)[0]
        return {"id": row["id"], "response": choice["message"].get("content") or "",
                "labels": row["messages"][-1]["content"], "logprobs": choice.get("logprobs")}

    map_to_jsonl(read_jsonl(data_dir / "label_test.jsonl"), classify, output, client.concurrency)
    return output
