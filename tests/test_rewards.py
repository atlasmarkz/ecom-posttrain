import json

import pytest

from ecom_posttrain.paths import PROCESSED_DIR
from ecom_posttrain.rewards.rules import RULES, coverage, factual, fluency, price_status

META = {"brand": "九阳", "category": "宠物用品", "material": "玻璃", "price": 5527.01, "price_band": "premium"}
WEIGHTS = {"factual": 0.5, "coverage": 0.3, "fluency": 0.2}


def total(text, meta=META):
    return sum(WEIGHTS[name] * rule(text, meta) for name, rule in RULES.items())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("九阳宠物用品，售价5527.01元。", "correct"),
        ("Priced at $5,527.01 today.", "correct"),
        ("现在只要 99 元！", "wrong"),
        ("售价5527.01元，原价9999元。", "wrong"),
        ("已售出 12000 件，用户评分 4.8 分。", "absent"),
        ("主打玻璃工艺，高价 (>¥1000)，支持多种使用场景。", "absent"),
        ("中低价 (¥50-¥200)，支持多种使用场景。", "absent"),
        ("", "absent"),
    ],
)
def test_price_status(text, expected):
    assert price_status(text, META) == expected


def test_inventing_a_price_scores_below_omitting_it():
    assert factual("售价 1 元", META) < factual("采用玻璃材质", META) < factual("售价 5527.01 元", META)


def test_keyword_stuffing_scores_below_real_copy():
    copy = "这款宠物用品由九阳推出，采用玻璃材质，适合日常生活场景使用。"
    stuffed = "九阳 宠物用品 玻璃 premium 5527.01"
    assert coverage(stuffed, META) == coverage(copy, META) == 1
    assert fluency(stuffed, META) == 0
    assert total(stuffed) < total(copy)


def test_repetition_is_penalized_in_both_languages():
    for once in ("这款玻璃制品适合日常使用，", "A sturdy bottle for your daily commute and travel. "):
        assert fluency(once * 5, META) < 0.5 < fluency(once, META)


def test_preference_pairs_agree_with_the_reward():
    rows = [json.loads(line) for line in (PROCESSED_DIR / "preference_train.jsonl").open(encoding="utf-8")]
    agree = sum(total(r["chosen"], r["meta"]) > total(r["rejected"], r["meta"]) for r in rows)
    assert agree == len(rows)
