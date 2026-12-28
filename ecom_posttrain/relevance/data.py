"""KuaiSearch relevance labels: download, splits and chat-format files.

46,422 real Kuaishou query-product pairs with expert labels from 0 to 3, MIT
license: https://huggingface.co/datasets/benchen4395/KuaiSearch
"""
from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from ecom_posttrain.llm.client import read_jsonl, write_jsonl
from ecom_posttrain.paths import REPO_ROOT
from ecom_posttrain.relevance.task import build_answer, build_prompt

_REVISION = "16f555af360f6a86209f60eb1f12462f9e25be2c"
_SHA256 = "b26c79a3ae6fde4aadc756c7b9eda9f6dcc6e112b725db603def868ab9f9c720"
_URL = f"https://huggingface.co/datasets/benchen4395/KuaiSearch/resolve/{_REVISION}/relevance/train.jsonl"
RAW_PATH = REPO_ROOT / "dataset" / "relevance" / "kuaisearch.jsonl"
_FIELDS = ("query", "item_title", "brand", "seller_name", "attr_value")


def download(path: Path = RAW_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != _SHA256:
            raise RuntimeError(f"Unexpected content from {_URL}")
        path.write_bytes(content)
    return path


def split(rows: list[dict[str, Any]], valid_size: int, train_size: int | None, seed: int) -> dict[str, list[dict]]:
    """Keep the published test split; no query is shared between splits."""
    examples = [
        {"id": i, "label": int(r["score"]), "split": r["split"], **{k: r.get(k) or "" for k in _FIELDS}}
        for i, r in enumerate(rows)
    ]
    test = [e for e in examples if e["split"] == "test"]
    held_out = {e["query"] for e in test}
    rest = [e for e in examples if e["split"] != "test" and e["query"] not in held_out]
    random.Random(seed).shuffle(rest)
    valid_queries = {e["query"] for e in rest[:valid_size]}
    valid = [e for e in rest if e["query"] in valid_queries]
    train = [e for e in rest if e["query"] not in valid_queries][:train_size]
    return {"train": train, "valid": valid, "test": test}


def to_chat(row: dict[str, Any], reasoning: str = "") -> dict[str, Any]:
    return {
        "id": row["id"],
        "messages": [
            {"role": "user", "content": build_prompt(row)},
            {"role": "assistant", "content": build_answer(row["label"], reasoning)},
        ],
    }


def prepare(data_dir: Path, train_size: int | None, test_size: int | None, valid_size: int = 1000, seed: int = 42) -> None:
    """Write ``rows_*`` (source rows) and the label-only chat files of one run."""
    settings = {"train_size": train_size, "test_size": test_size, "valid_size": valid_size, "seed": seed}
    marker = data_dir / "prepare.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != settings:
            raise RuntimeError(f"{data_dir} was prepared with other settings; use a new run name")
        print(f"data: already prepared in {data_dir}")
        return
    splits = split(read_jsonl(download()), valid_size, train_size, seed)
    splits["test"] = splits["test"][:test_size]
    for name, rows in splits.items():
        write_jsonl(data_dir / f"rows_{name}.jsonl", rows)
        write_jsonl(data_dir / f"label_{name}.jsonl", map(to_chat, rows))
        print(f"data: {name} {len(rows)}, labels {dict(sorted(Counter(r['label'] for r in rows).items()))}")
    marker.write_text(json.dumps(settings), encoding="utf-8")
