import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ecom_posttrain.llm import serve
from ecom_posttrain.llm.client import ChatClient, map_to_jsonl, read_jsonl
from ecom_posttrain.training.config import serving_config


@pytest.fixture
def api(monkeypatch):
    """A chat endpoint that replays queued status codes, then answers 200."""
    seen, failures = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            status = failures.pop(0) if failures else 200
            payload = {"choices": [{"message": {"content": "3"}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 7, "completion_tokens": 1}} if status == 200 else {"error": "no"}
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr("ecom_posttrain.llm.client.time.sleep", lambda s: None)
    yield f"http://127.0.0.1:{server.server_port}/v1", seen, failures
    server.shutdown()
    server.server_close()


def test_hosted_teacher_uses_the_key_from_the_environment(api, monkeypatch, tmp_path):
    url, seen, _ = api
    config = serve.load_teacher("deepseek", {"base_url": url})
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"), serve.connect(config, tmp_path / "log"):
        pass
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-value")
    with serve.connect(config, tmp_path / "log") as client:
        assert client.text("hi", max_tokens=1) == "3"
    path, authorization, body = seen[0]
    assert path == "/v1/chat/completions" and authorization == "Bearer test-value"
    assert body["model"] == "deepseek-flash" and body["thinking"] == {"type": "disabled"} and body["max_tokens"] == 1
    assert client.usage == {"prompt_tokens": 7, "completion_tokens": 1, "requests": 1}


def test_transient_errors_are_retried_and_others_are_not(api):
    url, seen, failures = api
    client = ChatClient(url, "m", retries=2)
    failures += [429, 503]
    assert client.text("hi") == "3" and len(seen) == 3
    failures += [401]
    with pytest.raises(RuntimeError, match="HTTP 401"):
        client.text("hi")
    assert len(seen) == 4


def test_interrupted_jobs_continue_without_repeating_requests(tmp_path):
    path = tmp_path / "out.jsonl"
    rows = [{"id": i} for i in range(20)]

    def fail_late(row):
        if row["id"] == 15:
            raise RuntimeError("quota")
        return {"id": row["id"], "value": row["id"] * 2}

    with pytest.raises(RuntimeError, match="quota"):
        map_to_jsonl(rows, fail_late, path, concurrency=1)
    kept = {r["id"] for r in read_jsonl(path)}
    assert {0, 1, 2} <= kept
    with path.open("a") as f:
        f.write('{"id": 99, "val')  # killed while writing
    calls = []
    results = map_to_jsonl(rows, lambda r: calls.append(r["id"]) or {"id": r["id"], "value": r["id"] * 2}, path, 4)
    assert not kept & set(calls)
    assert [r["value"] for r in results] == [i * 2 for i in range(20)]
    assert len(read_jsonl(path)) == 20


def test_local_server_is_started_and_stopped(monkeypatch, tmp_path):
    script = (
        "import sys,http.server as h\n"
        "class H(h.BaseHTTPRequestHandler):\n"
        "    def do_GET(self): self.send_response(200); self.end_headers()\n"
        "h.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()"
    )
    started = []
    popen = serve.subprocess.Popen
    monkeypatch.setattr(serve, "_command", lambda config, port: [sys.executable, "-c", script, str(port)])
    monkeypatch.setattr(serve.subprocess, "Popen", lambda *a, **k: started.append(popen(*a, **k)) or started[-1])
    with pytest.raises(ZeroDivisionError), serve.connect({"engine": "vllm", "model": "m"}, tmp_path / "log") as client:
        assert client.model == "served" and started[0].poll() is None
        raise ZeroDivisionError
    assert started[0].poll() is not None


def test_failed_server_reports_its_log(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "_command", lambda *a: [sys.executable, "-c", "print('ValueError: too many sequences'); print('x\\n' * 50)"])
    with pytest.raises(RuntimeError, match="too many sequences"), serve.connect({"engine": "vllm", "model": "m"}, tmp_path / "log"):
        pass


def test_vllm_reserves_no_more_sequences_than_the_client_sends(monkeypatch):
    monkeypatch.setenv("ECOM_VLLM", "vllm")
    command = serve._command(serving_config("t4", serve.load_teacher("local")), 1234)
    assert command[command.index("--max-num-seqs") + 1] == "48"


def test_unknown_teacher_lists_the_available_ones():
    with pytest.raises(FileNotFoundError, match="deepseek, local"):
        serve.load_teacher("nope")
