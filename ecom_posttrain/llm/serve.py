"""Connects to a configured chat model, starting a local server when needed.

A config in ``configs/teachers`` describes either a hosted API (``base_url``)
or a model to serve on this machine (``engine``). Callers see one client.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from ecom_posttrain.llm.client import ChatClient
from ecom_posttrain.paths import CONFIG_DIR, REPO_ROOT

TEACHER_DIR = CONFIG_DIR / "teachers"


def load_teacher(name: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    path = Path(name) if name.endswith((".yaml", ".yml")) else TEACHER_DIR / f"{name}.yaml"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in TEACHER_DIR.glob("*.yaml")))
        raise FileNotFoundError(f"No teacher config {path}; available: {available}")
    return {**yaml.safe_load(path.read_text(encoding="utf-8")), **(overrides or {})}


def _command(config: dict[str, Any], port: int) -> list[str]:
    extra = [str(a) for a in config.get("serve_args", [])]
    model = str(config["model"])
    if config["engine"] == "vllm":
        binary = os.environ.get("ECOM_VLLM") or shutil.which("vllm")
        if not binary:
            raise RuntimeError("vLLM not found: set ECOM_VLLM to its executable (the notebook installs it)")
        # vLLM reserves memory per sequence, so never plan for more than the client sends.
        return [binary, "serve", model, "--served-model-name", "served", "--port", str(port),
                "--max-num-seqs", str(config.get("concurrency", 32)), *extra]
    if config["engine"] == "swift":
        source = [] if Path(model).exists() else ["--use_hf", "true"]
        return [sys.executable, "-m", "swift.cli.main", "deploy", "--model", model, *source,
                "--served_model_name", "served", "--port", str(port), *extra]
    raise ValueError(f"Unknown engine {config['engine']!r}: use vllm or swift")


def _wait_until_ready(process: subprocess.Popen, base_url: str, log: Path, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=5):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(2)
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    # The cause is usually far above the final traceback.
    causes = [line for line in lines if re.search(r"\w+(Error|Exception): ", line)][:5]
    raise RuntimeError("\n".join([f"Model server did not start; {log}:", *causes, "...", *lines[-15:]]))


def _stop(process: subprocess.Popen) -> None:
    """Stop the server and its workers so the GPU is free for the next stage."""
    for sig, patience in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(patience)
        except subprocess.TimeoutExpired:
            continue
    process.wait()


@contextmanager
def connect(config: dict[str, Any], log: Path) -> Iterator[ChatClient]:
    """Yield a client; a locally served model runs only inside the block."""
    options = {k: config[k] for k in ("request", "concurrency", "timeout", "retries") if k in config}
    if "base_url" in config:
        key = ""
        if config.get("api_key_env"):
            key = os.environ.get(config["api_key_env"], "")
            if not key:
                raise RuntimeError(f"Set the environment variable {config['api_key_env']} to your API key")
        yield ChatClient(config["base_url"], config["model"], key, **options)
        return

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}/v1"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Serving {config['model']} with {config['engine']}, log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(_command(config, port), stdout=out, stderr=subprocess.STDOUT,
                                   cwd=REPO_ROOT, start_new_session=True)
        try:
            _wait_until_ready(process, base_url, log, config.get("startup_timeout", 1800))
            yield ChatClient(base_url, "served", **options)
        finally:
            _stop(process)
