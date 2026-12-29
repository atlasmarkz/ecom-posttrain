import json
from pathlib import Path

import pytest
import yaml

from ecom_posttrain.paths import REPO_ROOT
from ecom_posttrain.training import launch
from ecom_posttrain.training.__main__ import main
from ecom_posttrain.training.config import STAGES, build_config, parse_overrides, profile_names, serving_config
from ecom_posttrain.training.runs import Run


def add_checkpoint(run, stage, step, best=None):
    path = run.stage_dir(stage) / f"checkpoint-{step}"
    path.mkdir(parents=True)
    state = {"best_model_checkpoint": best and f"/elsewhere/{stage}/checkpoint-{best}"}
    (path / "trainer_state.json").write_text(json.dumps(state))
    return path


@pytest.fixture
def swift_calls(monkeypatch, tmp_path):
    """Replace ms-swift with a stub that writes one checkpoint."""
    calls = []
    run = Run(tmp_path, "r")
    run.data_dir.mkdir(parents=True)
    for name in ("label_train", "label_valid", "sft_train", "sft_valid", "dpo_train", "dpo_valid", "grpo_train"):
        (run.data_dir / f"{name}.jsonl").touch()

    def fake(command, *args):
        config = yaml.safe_load(Path(args[0]).read_text(encoding="utf-8"))
        calls.append((command, config))
        stage = config["output_dir"].rsplit("/", 1)[-1]
        if run.last_checkpoint(stage) is None:
            add_checkpoint(run, stage, 2)

    monkeypatch.setattr(launch, "swift", fake)
    monkeypatch.setattr(launch.importlib.metadata, "version", lambda name: "test")
    return run, calls


@pytest.mark.parametrize("profile", profile_names())
@pytest.mark.parametrize("stage", STAGES)
def test_every_profile_resolves(stage, profile):
    config = build_config(stage, profile)
    assert config["torch_dtype"] and config["per_device_train_batch_size"]


def test_overrides_win_and_keep_their_types():
    config = build_config("sft", "t4", parse_overrides(["max_steps=7", "target_modules=[q_proj]"]))
    assert config["max_steps"] == 7 and config["target_modules"] == ["q_proj"]
    with pytest.raises(ValueError):
        parse_overrides(["max_steps"])


def test_stages_chain_through_parent_adapters(swift_calls):
    run, calls = swift_calls
    for stage in STAGES:
        launch.train(run, stage, "smoke", {})
    (label_cmd, label), (sft_cmd, sft), (dpo_cmd, dpo), (_, grpo) = calls
    assert (label_cmd, sft_cmd, dpo_cmd) == ("sft", "sft", "rlhf")
    for supervised in (label, sft):
        assert "adapters" not in supervised and "ref_adapters" not in supervised
    assert sft["dataset"] == [str(run.data_dir / "sft_train.jsonl")]
    assert dpo["adapters"] == dpo["ref_adapters"] == [str(run.stage_dir("sft") / "checkpoint-2")]
    assert grpo["adapters"] == grpo["ref_adapters"] == [str(run.stage_dir("dpo") / "checkpoint-2")]
    assert run.record("grpo")["parent"] == "dpo"


def test_only_sft_weights_the_label(swift_calls):
    run, calls = swift_calls
    for stage in STAGES:
        launch.train(run, stage, "smoke", {})
    label, sft, dpo, grpo = (config for _, config in calls)
    assert sft["loss_scale"] == "label_first"
    assert [Path(p).name for p in sft["external_plugins"]] == ["label_weight_plugin.py"]
    assert all("loss_scale" not in other for other in (label, dpo, grpo))


def test_missing_data_is_reported_before_training(swift_calls):
    run, calls = swift_calls
    (run.data_dir / "sft_train.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="sft_train"):
        launch.train(run, "sft", "smoke", {})
    assert not calls


def test_hardware_adjusts_local_teachers_but_not_hosted_ones():
    from ecom_posttrain.llm.serve import load_teacher

    assert serving_config("t4", load_teacher("local"))["model"] == "Qwen/Qwen3.5-4B"
    assert serving_config("t4", load_teacher("deepseek")) == load_teacher("deepseek")


def test_finished_stage_is_skipped_and_missing_parent_is_an_error(swift_calls):
    run, calls = swift_calls
    with pytest.raises(RuntimeError, match="'sft'.*has not finished"):
        launch.train(run, "dpo", "smoke", {})
    launch.train(run, "sft", "smoke", {})
    launch.train(run, "sft", "smoke", {})
    assert len(calls) == 1


def test_adapter_commands_do_not_download_the_base_model_again(swift_calls, monkeypatch):
    run, _ = swift_calls
    launch.train(run, "sft", "smoke", {})
    commands = []
    monkeypatch.setattr(launch, "swift", lambda *args: commands.append(args))
    launch.merge(run, "sft")
    launch.predict(run, "sft", "smoke", {})
    launch.predict(run, "base", "smoke", {})
    assert [c[0] for c in commands] == ["export", "infer", "infer"]
    assert all(c[c.index("--use_hf") + 1] == "true" for c in commands)


def test_interrupted_stage_resumes_with_the_original_reference(swift_calls):
    run, calls = swift_calls
    launch.train(run, "sft", "smoke", {})
    partial = add_checkpoint(run, "dpo", 1)
    (run.stage_dir("dpo") / "checkpoint-5").mkdir()  # killed while saving
    launch.train(run, "dpo", "smoke", {})
    config = calls[-1][1]
    assert config["resume_from_checkpoint"] == str(partial)
    assert "adapters" not in config
    assert config["ref_adapters"] == [str(run.stage_dir("sft") / "checkpoint-2")]


def test_best_checkpoint_is_selected_even_if_the_run_moved(tmp_path):
    run = Run(tmp_path, "r")
    best = add_checkpoint(run, "sft", 10)
    add_checkpoint(run, "sft", 20, best=10)
    assert run.selected_checkpoint("sft") == best


def test_training_is_refused_outside_colab(monkeypatch, tmp_path):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    with pytest.raises(RuntimeError, match="Colab"):
        main(["train", "sft", "--run", "x", "--root", str(tmp_path), "--profile", "t4"])


def test_run_names_cannot_escape_the_root(tmp_path):
    for name in ("../x", "a/b", ".."):
        with pytest.raises(ValueError):
            Run(tmp_path, name)


def test_notebook_commands_parse():
    import ast

    from ecom_posttrain.training.__main__ import build_parser

    notebook = json.loads((REPO_ROOT / "notebooks" / "train_on_colab.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    commands = 0
    for source in sources:
        if source.startswith("%"):
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and node.args and getattr(node.args[0], "value", None) == "ecom-train":
                build_parser().parse_args([getattr(a, "value", "demo") for a in node.args[1:] if not isinstance(a, ast.Starred)])
                commands += 1
    assert commands == 9


def test_a_hosted_teacher_runs_without_colab(tmp_path, monkeypatch):
    from ecom_posttrain.relevance import synthesis
    from ecom_posttrain.training.__main__ import main

    seen = []
    monkeypatch.setenv("MINIMAX_API_KEY", "test")
    monkeypatch.setattr(synthesis, "write_reasoning", lambda client, data_dir: seen.append(client.model))
    assert main(["reason", "--run", "r", "--root", str(tmp_path), "--teacher", "minimax"]) == 0
    assert seen == ["DeepSeek-Flash"]
