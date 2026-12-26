import json

import pytest

from ecom_posttrain.paths import PROCESSED_DIR


def product_ids(split):
    ids = set()
    for task in ("sft", "preference", "multimodal"):
        with open(PROCESSED_DIR / f"{task}_{split}.jsonl", encoding="utf-8") as f:
            ids |= {json.loads(line)["meta"]["product_id"] for line in f}
    return ids


@pytest.mark.parametrize("held_out", ["valid", "test"])
def test_held_out_products_never_appear_in_any_training_task(held_out):
    assert product_ids(held_out)
    assert not product_ids("train") & product_ids(held_out)
