"""Builds the ms-swift arguments of one stage from ``configs/``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ecom_posttrain.paths import CONFIG_DIR, REPO_ROOT

STAGES = ("sft", "dpo", "grpo")
_PATH_KEYS = ("dataset", "val_dataset", "external_plugins")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def profile_names() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "profiles").glob("*.yaml"))


def build_config(stage: str, profile: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge common, stage, profile and command-line values; make paths absolute."""
    hardware = _load(CONFIG_DIR / "profiles" / f"{profile}.yaml")
    config = {
        **_load(CONFIG_DIR / "training" / "common.yaml"),
        **_load(CONFIG_DIR / "training" / f"{stage}.yaml"),
        **hardware.get("common", {}),
        **hardware.get(stage, {}),
        **(overrides or {}),
    }
    for key in _PATH_KEYS:
        if key in config:
            config[key] = [str((REPO_ROOT / p).resolve()) for p in config[key]]
            missing = [p for p in config[key] if not Path(p).exists()]
            if missing:
                raise FileNotFoundError(f"{key}: {', '.join(missing)}")
    return config


def parse_overrides(items: list[str]) -> dict[str, Any]:
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects key=value, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides
