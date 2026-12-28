import json
import math
import sys
import types

import pytest

from ecom_posttrain.relevance import metrics, synthesis
from ecom_posttrain.relevance.data import split
from ecom_posttrain.relevance.task import build_prompt, clean_reasoning, parse_label

ROW = {"id": 1, "label": 2, "query": "浪莎安全裤", "item_title": "冰丝安全裤女", "brand": "无品牌",
       "seller_name": "三生万物", "attr_value": "薄款,夏季"}
REASONING = "意图：想买浪莎牌安全裤\n商品：无品牌冰丝安全裤\n匹配：品类符合，品牌不符合\n结论：部分相关"


def test_prompt_never_reveals_the_label():
    prompt = build_prompt(ROW)
    assert "浪莎安全裤" in prompt and "无品牌" not in prompt
    assert build_prompt({**ROW, "label": 0}) == prompt


@pytest.mark.parametrize("text, label", [
    ("3", 3), (" 0\n意图：", 0), ("2。", 2), ("12", None), ("4", None), ("相关：3", None), ("", None), (None, None),
    ("<think>\n\n</think>\n\n3\n意图：", 3), ("<think>想</think>3", None),
])
def test_label_must_lead_the_answer(text, label):
    assert parse_label(text) == label


def test_reasoning_must_follow_the_format_and_agree_with_the_label():
    assert clean_reasoning(REASONING, 2) == REASONING
    assert clean_reasoning("**意图**：想买\n\n- " + REASONING.split("\n", 1)[1].replace("\n", "\n- ") + "。", 2).endswith("部分相关")
    assert clean_reasoning(REASONING, 3) is None
    assert clean_reasoning(REASONING.replace("品类符合", "根据人工标注，品类符合"), 2) is None
    assert clean_reasoning(REASONING.rsplit("\n", 1)[0], 2) is None
    explained = REASONING.replace("结论：部分相关", "结论：品类相同但品牌不符，部分相关。")
    assert clean_reasoning(explained, 2) == REASONING
    assert clean_reasoning(REASONING.replace("结论：部分相关", "结论：不是完全相关，部分相关"), 2) is None


def test_splits_keep_the_published_test_set_and_share_no_query():
    raw = [{**ROW, "query": f"q{i // 2}", "score": i % 4, "split": "test" if i % 10 == 0 else "train"} for i in range(400)]
    parts = split(raw, valid_size=30, train_size=None, seed=1)
    queries = {name: {r["query"] for r in rows} for name, rows in parts.items()}
    assert len(parts["test"]) == 40
    assert not queries["train"] & queries["test"] and not queries["train"] & queries["valid"]
    assert not queries["valid"] & queries["test"]
    assert parts["train"][:50] == split(raw, 30, 50, 1)["train"]


def answer(text, complete=True):
    return {"text": text, "complete": complete}


def test_preferences_follow_the_sampling_outcome():
    rows, samples = [], []
    for i in range(12):
        label = i % 4
        wrong = f"{(label + 1) % 4}\n错"
        answers = [[answer(f"{label}\n对"), answer(wrong)], [answer(f"{label}\n对")] * 2, [answer(wrong)] * 2][i // 4]
        rows.append({**ROW, "id": i, "label": label})
        samples.append({"id": i, "answers": answers})
    pairs, prompts, stats = synthesis.build_preferences(rows, samples, {i: REASONING for i in range(12)}, seed=0)
    assert stats["outcome"] == {"sometimes": 4, "always": 4, "never": 4}
    assert stats["pass@1"] == pytest.approx(8 / 12) and stats["pass@2"] == pytest.approx(8 / 12)
    assert stats["pairs"] == {"self": 4, "teacher": 4}
    for pair in pairs:
        label = rows[pair["id"]]["label"]
        assert parse_label(pair["messages"][-1]["content"]) == label != parse_label(pair["rejected_response"])
    assert sorted(p["relevance"] for p in prompts) == [0, 1, 2, 3]
    assert all(p["id"] < 4 and p["messages"][-1]["role"] == "user" for p in prompts)


def test_truncated_answers_are_never_training_targets():
    rows = [{**ROW, "id": i, "label": i % 4} for i in range(8)]
    samples = [{"id": i, "answers": [answer(f"{i % 4}\n半句", complete=i < 4), answer(f"{(i + 1) % 4}\n错")]} for i in range(8)]
    pairs, _, _ = synthesis.build_preferences(rows, samples, {}, seed=0)
    assert {p["id"] for p in pairs} == {0, 1, 2, 3}


def prediction(label, response, probabilities=None):
    row = {"labels": str(label), "response": response}
    if probabilities:
        options = [{"token": str(i), "logprob": math.log(p)} for i, p in enumerate(probabilities) if p]
        row["logprobs"] = {"content": [{**options[0], "top_logprobs": options}]}
    return row


def test_metrics_match_hand_computed_values():
    report = metrics.evaluate([
        prediction(3, "3", [0.1, 0.1, 0.1, 0.7]), prediction(3, "2", [0.1, 0.1, 0.5, 0.3]),
        prediction(2, "2", [0.1, 0.1, 0.4, 0.4]), prediction(0, "嗯", [0.7, 0.1, 0.1, 0.1]),
    ])
    assert report["f1"] == pytest.approx({"0": 0, "1": 0, "2": 2 / 3, "3": 2 / 3})
    assert report["macro_f1"] == pytest.approx(1 / 3)
    assert report["accuracy"] == 0.5 and report["invalid"] == 0.25
    assert report["auc"] == pytest.approx(3 / 4)
    assert metrics.evaluate([prediction(3, "3")])["auc"] is None


def test_ties_and_missing_labels_in_probabilities():
    assert metrics.roc_auc([True, False], [0.5, 0.5]) == 0.5
    probabilities = metrics.label_probabilities(prediction(3, "3", [0, 0, 0.5, 0.5])["logprobs"])
    assert probabilities[0] < 0.01 and sum(probabilities) == pytest.approx(1)


def test_reward_plugin(monkeypatch):
    registry = {}
    stub = types.ModuleType("swift.rewards")
    stub.ORM, stub.orms = object, registry
    monkeypatch.setitem(sys.modules, "swift", types.ModuleType("swift"))
    monkeypatch.setitem(sys.modules, "swift.rewards", stub)
    monkeypatch.delitem(sys.modules, "ecom_posttrain.rewards.swift_plugin", raising=False)
    import ecom_posttrain.rewards.swift_plugin  # noqa: F401

    assert registry["relevance"]()(["2\n部分", "3", ""], relevance=[2, "2", 0]) == [1.0, 0.0, 0.0]


def test_reports_format():
    table = metrics.format_table({"base": metrics.evaluate([prediction(3, "3")])})
    assert "| base | 0.250 | 1.000 | - |" in table
    json.dumps(metrics.evaluate([prediction(3, "3", [0.1, 0.1, 0.1, 0.7])]))


def test_label_weight_plugin_raises_only_the_label(monkeypatch):
    class LossScale:
        def get_loss_scale(self, context, **kwargs):
            return [context], [1.0]

    stub = types.ModuleType("swift.loss_scale")
    stub.LossScale, stub.loss_scale_map = LossScale, {}
    monkeypatch.setitem(sys.modules, "swift", types.ModuleType("swift"))
    monkeypatch.setitem(sys.modules, "swift.loss_scale", stub)
    monkeypatch.delitem(sys.modules, "ecom_posttrain.training.label_weight_plugin", raising=False)
    from ecom_posttrain.training.label_weight_plugin import LABEL_WEIGHT

    scale = stub.loss_scale_map["label_first"]().get_loss_scale
    answer = "\n意图：买手机"
    assert scale("2" + answer) == (["2", answer], [LABEL_WEIGHT, 1.0])
    think = "<think>\n\n</think>\n\n"
    assert scale(think + "3" + answer) == ([think, "3", answer], [1.0, LABEL_WEIGHT, 1.0])
    # The end-of-turn suffix and unexpected text keep the default weight.
    for other in ("<|im_end|>\n", "30\n", [1, 2]):
        assert scale(other) == ([other], [1.0])
