"""Run directory: one folder per run, one record per finished stage.

    <root>/<run>/data/              splits, reasoning, samples and training files
    <root>/<run>/sft.yaml           resolved ms-swift arguments
    <root>/<run>/sft/checkpoint-*   ms-swift output
    <root>/<run>/sft.json           written only when the stage succeeded

Checkpoints are recorded relative to the run, so a run can be moved between
Google Drive and another machine.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Run:
    root: Path
    name: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[\w.-]+", self.name) or self.name.startswith("."):
            raise ValueError(f"Invalid run name: {self.name!r}")

    @property
    def dir(self) -> Path:
        return self.root / self.name

    @property
    def data_dir(self) -> Path:
        return self.dir / "data"

    def stage_dir(self, stage: str) -> Path:
        return self.dir / stage

    def config_path(self, stage: str) -> Path:
        return self.dir / f"{stage}.yaml"

    def record(self, stage: str) -> dict[str, Any] | None:
        path = self.dir / f"{stage}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def write_record(self, stage: str, record: dict[str, Any]) -> None:
        path = self.dir / f"{stage}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    def checkpoint(self, stage: str) -> Path:
        """Checkpoint of a finished stage."""
        record = self.record(stage)
        if record is None:
            raise RuntimeError(f"Stage {stage!r} of run {self.name!r} has not finished; run it first")
        path = self.dir / record["checkpoint"]
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path

    def last_checkpoint(self, stage: str) -> Path | None:
        """Newest complete checkpoint on disk, finished stage or not."""
        found = [
            p for p in self.stage_dir(stage).glob("checkpoint-*")
            if p.name.split("-")[-1].isdigit() and (p / "trainer_state.json").exists()
        ]
        return max(found, key=lambda p: int(p.name.split("-")[-1]), default=None)

    def selected_checkpoint(self, stage: str) -> Path:
        """Best checkpoint by validation metric, or the last one without validation."""
        last = self.last_checkpoint(stage)
        if last is None:
            raise RuntimeError(f"ms-swift produced no checkpoint in {self.stage_dir(stage)}")
        state = json.loads((last / "trainer_state.json").read_text(encoding="utf-8"))
        best = state.get("best_model_checkpoint")
        candidate = self.stage_dir(stage) / Path(best).name if best else last
        return candidate if candidate.is_dir() else last
