#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ecommerce_project/evaluation/evaluate_model.py
==============================================
模型评估脚本（模块 6：评估体系）

对 ``swift infer`` 保存的真实模型预测打分，不加载模型：
  - ROUGE / BLEU（中文按字、英文按词切分）
  - 价格正确率与错误率、属性覆盖率、流畅度（与 GRPO 奖励共用规则）
  - 多样性（Distinct-2）

通常由 ``python -m ecom_posttrain.training evaluate`` 调用，也可单独运行：
    python -m ecom_posttrain.evaluation.evaluate_model --predictions_path sft.jsonl
"""

from __future__ import annotations
# --- console / import bootstrap ---
import sys
from pathlib import Path
try:
    from ecom_posttrain._console import bootstrap
    bootstrap()
except Exception:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ecom_posttrain.paths import PROCESSED_DIR
from ecom_posttrain.rewards.rules import coverage, fluency, price_status
from ecom_posttrain.text import tokenize

# ---------------------------------------------------------------------------
# 指标实现
# ---------------------------------------------------------------------------


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def rouge_n(reference: str, hypothesis: str, n: int = 1) -> float:
    """ROUGE-N F1。"""
    ref_toks = tokenize(reference)
    hyp_toks = tokenize(hypothesis)
    ref_ngrams = Counter(_ngrams(ref_toks, n))
    hyp_ngrams = Counter(_ngrams(hyp_toks, n))
    if not ref_ngrams or not hyp_ngrams:
        return 0.0
    overlap = sum((ref_ngrams & hyp_ngrams).values())
    if overlap == 0:
        return 0.0
    precision = overlap / max(sum(hyp_ngrams.values()), 1)
    recall = overlap / max(sum(ref_ngrams.values()), 1)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: list[str], b: list[str]) -> int:
    """最长公共子序列长度（用于 ROUGE-L）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            if x == y:
                cur.append(prev[j] + 1)
            else:
                cur.append(max(cur[j], prev[j + 1]))
        prev = cur
    return prev[-1]


def rouge_l(reference: str, hypothesis: str) -> float:
    ref_toks = tokenize(reference)
    hyp_toks = tokenize(hypothesis)
    lcs = _lcs_length(ref_toks, hyp_toks)
    if lcs == 0:
        return 0.0
    precision = lcs / max(len(hyp_toks), 1)
    recall = lcs / max(len(ref_toks), 1)
    return 2 * precision * recall / (precision + recall)


def bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """BLEU（带 brevity penalty 的简化实现）。"""
    ref_toks = tokenize(reference)
    hyp_toks = tokenize(hypothesis)
    if not hyp_toks:
        return 0.0
    log_precisions = 0.0
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(_ngrams(ref_toks, n))
        hyp_ngrams = Counter(_ngrams(hyp_toks, n))
        total = max(sum(hyp_ngrams.values()), 0)
        if total == 0:
            return 0.0
        match = sum((ref_ngrams & hyp_ngrams).values())
        if match == 0:
            # 高阶 n-gram 无匹配时，BLEU 退化为 0（标准行为）
            return 0.0
        log_precisions += math.log(match / total)
    geo_mean = math.exp(log_precisions / max_n)
    brevity_penalty = 1.0 if len(hyp_toks) > len(ref_toks) else math.exp(1 - len(ref_toks) / max(len(hyp_toks), 1))
    return geo_mean * brevity_penalty


def distinct_n(texts: list[str], n: int = 1) -> float:
    """Distinct-n：所有生成文本中唯一 n-gram 的比例（多样性指标）。"""
    all_ngrams: list[tuple[str, ...]] = []
    for t in texts:
        all_ngrams.extend(_ngrams(tokenize(t), n))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


# ---------------------------------------------------------------------------
# 评估流程
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def evaluate(predictions: list[str], references: list[str], products: list[dict[str, Any]]) -> dict[str, float]:
    if not predictions or not len(predictions) == len(references) == len(products):
        raise ValueError("Predictions, references and products must be non-empty and aligned")
    pairs = list(zip(references, predictions))
    status = Counter(price_status(p, m) for p, m in zip(predictions, products))
    n = len(predictions)
    return {
        "rouge_1": _mean([rouge_n(r, p, 1) for r, p in pairs]),
        "rouge_2": _mean([rouge_n(r, p, 2) for r, p in pairs]),
        "rouge_l": _mean([rouge_l(r, p) for r, p in pairs]),
        "bleu": _mean([bleu(r, p) for r, p in pairs]),
        "attribute_coverage": _mean([coverage(p, m) for p, m in zip(predictions, products)]),
        "fluency": _mean([fluency(p, m) for p, m in zip(predictions, products)]),
        "price_correct": status["correct"] / n,
        "price_wrong": status["wrong"] / n,
        "distinct_2": distinct_n(predictions, 2),
        "num_samples": n,
    }


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_file(
    predictions_path: str | Path,
    data_path: str | Path = PROCESSED_DIR / "sft_test.jsonl",
    products_path: str | Path = PROCESSED_DIR / "products_tagged.json",
) -> dict[str, dict[str, float]]:
    """评估 ``swift infer`` 的输出，返回总体与分任务指标。

    ms-swift 可能采样或重排数据，因此按（问题, 参考答案）而非行号关联商品。
    """
    products = {p["product_id"]: p for p in json.loads(Path(products_path).read_text(encoding="utf-8"))}
    examples = {(ex["messages"][-2]["content"], ex["messages"][-1]["content"]): ex["meta"] for ex in _read_jsonl(data_path)}
    groups: dict[str, list[tuple[str, str, dict[str, Any]]]] = defaultdict(list)
    for row in _read_jsonl(predictions_path):
        question = next(m["content"] for m in reversed(row["messages"]) if m["role"] == "user")
        meta = examples[question, row["labels"]]
        item = (row["response"], row["labels"], products[meta["product_id"]])
        groups["overall"].append(item)
        groups[meta["task_type"]].append(item)
    if not groups:
        raise ValueError(f"No predictions in {predictions_path}")
    return {name: evaluate(*map(list, zip(*items))) for name, items in groups.items()}


def format_table(reports: dict[str, dict[str, dict[str, float]]]) -> str:
    """各模型总体指标的 Markdown 对比表。"""
    columns = ["rouge_l", "attribute_coverage", "fluency", "price_correct", "price_wrong", "num_samples"]
    lines = ["| model | " + " | ".join(columns) + " |", "| --- |" + " ---: |" * len(columns)]
    for name, report in reports.items():
        row = report["overall"]
        lines.append(f"| {name} | " + " | ".join(f"{row[c]:.3f}" if c != "num_samples" else str(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="评估 swift infer 生成的预测")
    parser.add_argument("--predictions_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, default=str(PROCESSED_DIR / "sft_test.jsonl"))
    parser.add_argument("--products_path", type=str, default=str(PROCESSED_DIR / "products_tagged.json"))
    parser.add_argument("--output_path", type=str, default="output/eval_report.json")
    args = parser.parse_args()

    report = evaluate_file(args.predictions_path, args.data_path, args.products_path)
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"  报告已保存：{out_path.resolve()}")
    return 0


if __name__ == "__main__":
    exit(main())
