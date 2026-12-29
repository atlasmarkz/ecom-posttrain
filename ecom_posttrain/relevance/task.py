"""Prompt, answer format and labels, shared by data, rewards and evaluation.

The answer comes first and the reasoning after it, so one generated token is
enough for scoring and for online use.
"""
from __future__ import annotations

import re
from typing import Any

LABELS = (0, 1, 2, 3)
LABEL_NAMES = {3: "完全相关", 2: "部分相关", 1: "弱相关", 0: "不相关"}
RUBRIC = """3 完全相关：商品满足搜索词的全部要求
2 部分相关：商品大类符合，但品牌、型号或关键属性不符
1 弱相关：商品属于相关或相近类目，没有满足搜索意图
0 不相关：类目或核心需求明显不符"""

_PROMPT = """你是电商搜索的相关性评估员，请判断商品与搜索词的相关程度。

评分标准：
{rubric}

{pair}

先输出一个数字（0、1、2 或 3），再说明理由。"""

_REASONING_PROMPT = """你是电商搜索的相关性评估专家。下面的商品已由人工标注，请写出支持该标注的判断过程。

评分标准：
{rubric}

{pair}

人工标注：{label}（{name}）

严格按下面四行输出，每行一句话，总共不超过 120 字。只依据给出的信息，不要编造商品属性，不要提到“标注”：
意图：用户想找什么，有哪些品牌、型号或属性要求
商品：这个商品实际是什么
匹配：哪些要求符合，哪些不符合
结论：{name}"""

_FIELDS = ("意图", "商品", "匹配", "结论")


def describe_pair(row: dict[str, Any]) -> str:
    lines = [f"搜索词：{row['query']}", f"商品标题：{row['item_title']}"]
    if row.get("brand") and row["brand"] != "无品牌":
        lines.append(f"品牌：{row['brand']}")
    if row.get("seller_name"):
        lines.append(f"店铺：{row['seller_name']}")
    if row.get("attr_value"):
        lines.append(f"属性：{row['attr_value']}")
    return "\n".join(lines)


def build_prompt(row: dict[str, Any]) -> str:
    return _PROMPT.format(rubric=RUBRIC, pair=describe_pair(row))


def build_reasoning_prompt(row: dict[str, Any]) -> str:
    label = row["label"]
    return _REASONING_PROMPT.format(rubric=RUBRIC, pair=describe_pair(row), label=label, name=LABEL_NAMES[label])


def strip_thinking(text: str | None) -> str:
    """Drop the empty think block that ms-swift puts before non-thinking answers."""
    return re.sub(r"^\s*<think>\s*</think>\s*", "", text or "")


def parse_label(text: str | None) -> int | None:
    """The leading digit, or None when the answer does not start with a valid label."""
    match = re.match(r"\s*([0-3])(?!\d)", strip_thinking(text))
    return int(match[1]) if match else None


def clean_reasoning(text: str, label: int) -> str | None:
    """Normalize teacher output; None when it breaks the format or contradicts the label."""
    lines = [line.strip().lstrip("-*# ").replace("**", "") for line in (text or "").splitlines() if line.strip()]
    lines = [line.replace(":", "：", 1) if re.match(r"\w{2}:", line) else line for line in lines]
    if len(lines) != len(_FIELDS) or any(not ln.startswith(f"{f}：") for ln, f in zip(lines, _FIELDS)):
        return None
    leaked = re.search("人工|标注(结果|等级|分)", "".join(lines))
    if leaked or any(len(line) < 4 for line in lines) or sum(map(len, lines)) > 260:
        return None
    # Some teachers explain the level again here; keep only the level itself.
    if [name for name in LABEL_NAMES.values() if name in lines[-1]] != [LABEL_NAMES[label]]:
        return None
    lines[-1] = f"结论：{LABEL_NAMES[label]}"
    return "\n".join(lines)


def build_answer(label: int, reasoning: str = "") -> str:
    return f"{label}\n{reasoning}" if reasoning else str(label)
