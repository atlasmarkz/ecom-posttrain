import json
import subprocess
import sys

from ecom_posttrain.paths import REPO_ROOT

LAB = REPO_ROOT / "docs" / "lab"


def bundle():
    text = (LAB / "data.js").read_text(encoding="utf-8")
    return json.loads(text.removeprefix("window.LAB = ").rstrip().removesuffix(";"))


def test_page_data_is_up_to_date_with_its_sources():
    before = bundle()
    subprocess.run([sys.executable, str(REPO_ROOT / "docs" / "build_lab.py")], check=True, capture_output=True)
    assert bundle() == before


def test_every_run_can_be_shown():
    for run in bundle()["runs"]:
        assert run["headline"] and run["findings"] and run["models"]["label"]
        assert all(len(e["p"]) == len(run["models"]) for e in run["examples"])
        for name, model in run["models"].items():
            low, high = model["interval"]["macro_f1"]
            assert low <= model["macro_f1"] <= high, name
            assert sum(model["predicted"].values()) == run["sizes"]["test"]
