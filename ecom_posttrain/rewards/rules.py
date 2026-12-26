"""Rule rewards in [0, 1]. Heuristics, not measured user preference.

Each rule is a pure ``(text, meta) -> float`` so that training rewards and
held-out evaluation share one definition.
"""
from __future__ import annotations

import re
from typing import Any

from ecom_posttrain.text import tokenize

_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_PRICE = re.compile(
    rf"[¥￥$]\s*{_NUM}"
    rf"|{_NUM}\s*(?:元|块|cny|rmb|usd|dollars?)"
    rf"|(?:价格|售价|仅售|只要|priced\s+at|price\s+of|price\s+is|price|costs?|for\s+only)\s*[:：是为]?\s*{_NUM}",
    re.IGNORECASE,
)
# "(¥50-¥200)" or "(>¥1000)" states a price band, not a price.
_PRICE_BAND = re.compile(rf"[<>≤≥]\s*[¥￥$]?\s*{_NUM}|[¥￥$]\s*{_NUM}\s*[-~–]\s*[¥￥$]?\s*{_NUM}")
_UNKNOWN = {"", "未知", "unknown"}


def mentioned_prices(text: str) -> list[float]:
    text = _PRICE_BAND.sub(" ", text or "")
    return [float(next(g for g in m.groups() if g).replace(",", "")) for m in _PRICE.finditer(text)]


def price_status(text: str, meta: dict[str, Any]) -> str:
    """``correct``, ``wrong`` (any stated price disagrees) or ``absent``."""
    prices = mentioned_prices(text)
    if not prices:
        return "absent"
    truth = float(meta.get("price") or 0)
    return "correct" if all(abs(p - truth) < 1 for p in prices) else "wrong"


def attributes(meta: dict[str, Any]) -> list[str]:
    values = [str(meta.get(key) or "") for key in ("brand", "category", "material")]
    return [v for v in values if v.lower() not in _UNKNOWN]


def factual(text: str, meta: dict[str, Any]) -> float:
    """Omitting the price is acceptable; inventing one scores zero."""
    if not (text or "").strip():
        return 0.0
    return {"correct": 1.0, "absent": 0.7, "wrong": 0.0}[price_status(text, meta)]


def coverage(text: str, meta: dict[str, Any]) -> float:
    keys = attributes(meta)
    low = (text or "").lower()
    return sum(k.lower() in low for k in keys) / len(keys) if keys else 0.0


def fluency(text: str, meta: dict[str, Any]) -> float:
    """Penalizes repetition, very short answers and bare attribute lists."""
    tokens = tokenize(text)
    if len(tokens) < 8:
        return 0.0
    rest = text.lower()
    for value in (*attributes(meta), str(meta.get("price") or ""), str(meta.get("price_band") or "")):
        if value:
            rest = rest.replace(value.lower(), " ")
    if len(tokenize(rest)) < 0.4 * len(tokens):
        return 0.0
    trigrams = list(zip(tokens, tokens[1:], tokens[2:]))
    score = len(set(trigrams)) / len(trigrams)
    if "。。" in text or ".." in text:
        score -= 0.3
    return max(0.0, score)


RULES = {"factual": factual, "coverage": coverage, "fluency": fluency}
