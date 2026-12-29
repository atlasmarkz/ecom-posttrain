"""Repository locations shared by the pipeline, training and tests."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
PROCESSED_DIR = REPO_ROOT / "dataset" / "processed"
