"""Tokenization that works for both Chinese and English."""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[\u4e00-\u9fff]|\d+(?:\.\d+)?|[^\W\d_\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """One token per Chinese character, number or Latin word; punctuation is dropped."""
    return _TOKEN.findall((text or "").lower())
