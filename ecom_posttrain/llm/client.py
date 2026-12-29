"""Minimal client for any OpenAI-compatible ``/chat/completions`` endpoint."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class ChatClient:
    base_url: str
    model: str
    api_key: str = ""
    request: dict[str, Any] = field(default_factory=dict)  # merged into every request body
    concurrency: int = 32
    timeout: float = 300
    retries: int = 5
    usage: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def choices(self, prompt: str, **params: Any) -> list[dict[str, Any]]:
        """All choices for one user message. ``params`` override the configured request."""
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], **self.request, **params}
        payload = self._post(body)
        with self._lock:
            for key in ("prompt_tokens", "completion_tokens"):
                self.usage[key] += (payload.get("usage") or {}).get(key) or 0
            self.usage["requests"] += 1
        return payload["choices"]

    def text(self, prompt: str, **params: Any) -> str:
        return self.choices(prompt, **params)[0]["message"].get("content") or ""

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions", json.dumps(body).encode(), headers
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:500]
                if error.code not in _RETRY_STATUS or attempt == self.retries:
                    raise RuntimeError(f"{self.model}: HTTP {error.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == self.retries:
                    raise RuntimeError(f"{self.base_url} is unreachable: {error}") from error
            time.sleep(min(2**attempt, 30))
        raise AssertionError("unreachable")


def map_to_jsonl(
    rows: Iterable[dict[str, Any]],
    work: Callable[[dict[str, Any]], dict[str, Any]],
    path: Path,
    concurrency: int,
    log_every: int = 500,
) -> list[dict[str, Any]]:
    """Run ``work`` on every row in parallel and append results keyed by ``id``.

    Rows already in ``path`` are skipped, so an interrupted job continues and
    paid requests are never repeated. Results come back in input order.
    """
    rows = list(rows)
    done = {r["id"]: r for r in read_jsonl(path, tolerate_partial=True)} if path.exists() else {}
    pending = iter([r for r in rows if r["id"] not in done])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, done.values())  # drops a half-written last line
    start, finished = time.time(), 0
    with path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(concurrency) as pool:
        # A bounded window: the first failure stops the job without queueing the rest.
        active = {pool.submit(work, r) for r in islice(pending, concurrency * 2)}
        while active:
            complete, active = wait(active, return_when=FIRST_COMPLETED)
            for future in complete:
                try:
                    result = future.result()
                except BaseException:
                    for other in active:
                        other.cancel()
                    raise
                done[result["id"]] = result
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                finished += 1
                if finished % log_every == 0:
                    out.flush()
                    print(f"  {path.name}: {len(done)}/{len(rows)}, {finished / (time.time() - start):.1f}/s", flush=True)
            active |= {pool.submit(work, r) for r in islice(pending, len(complete))}
    return [done[r["id"]] for r in rows]


def read_jsonl(path: str | Path, tolerate_partial: bool = False) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if not (tolerate_partial and number == len(lines)):
                raise
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
