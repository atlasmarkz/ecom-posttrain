import json

import pytest

from ecom_posttrain.evaluation.evaluate_model import evaluate, evaluate_file, format_table, rouge_l
from ecom_posttrain.paths import PROCESSED_DIR


def write_predictions(path, respond):
    rows = [json.loads(line) for line in (PROCESSED_DIR / "sft_test.jsonl").open(encoding="utf-8")]
    with path.open("w", encoding="utf-8") as f:
        for row in reversed(rows):  # order must not matter
            question, label = (m["content"] for m in row["messages"])
            messages = [{"role": "user", "content": question}, {"role": "assistant", "content": respond(label)}]
            f.write(json.dumps({"response": respond(label), "labels": label, "messages": messages}) + "\n")


def test_reports_overall_and_per_task(tmp_path):
    path = tmp_path / "p.jsonl"
    write_predictions(path, lambda label: label)
    report = evaluate_file(path)
    assert report["overall"]["num_samples"] == 54
    assert report["customer_service"]["price_correct"] == 1
    assert report["overall"]["rouge_l"] == pytest.approx(1)

    write_predictions(path, lambda label: "售价 1 元")
    wrong = evaluate_file(path)
    assert wrong["overall"]["price_wrong"] == 1
    assert "| sft | " in format_table({"sft": wrong})


def test_chinese_overlap_is_measured_per_character():
    assert 0 < rouge_l("这款杯子采用玻璃材质", "这款杯子采用塑料材质") < 1


def test_misaligned_inputs_are_rejected():
    with pytest.raises(ValueError):
        evaluate(["a"], ["a", "b"], [{}, {}])
