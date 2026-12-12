"""Tests for scripts/ingest_client.py: auth header (#183) and the real 202+poll contract (#420)."""

import contextlib
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import respx

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import ingest_client  # noqa: E402


def _submit(client: httpx.Client) -> dict:
    return ingest_client.submit_and_wait(
        client,
        "http://api.test",
        "x.pdf",
        io.BytesIO(b"%PDF-"),
        {"source": "arxiv"},
        poll_timeout=5,
        poll_interval=0,
    )


def _mock_ingest_and_done_job(paper_id: int = 1, chunks: int = 1):
    """Mock the server's real contract: 202+job_id from POST, then GET /jobs/{id} -> done."""
    submit_route = respx.post("http://api.test/papers/ingest").mock(
        return_value=httpx.Response(202, json={"job_id": "job-1", "paper_id": paper_id})
    )
    respx.get("http://api.test/jobs/job-1").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "job-1",
                "status": "done",
                "result": {"paper_id": paper_id, "chunks": chunks, "status": "indexed"},
            },
        )
    )
    return submit_route


@respx.mock
def test_submit_sends_api_key_when_configured(monkeypatch):
    monkeypatch.setenv("PAPER_API_KEY", "sekrit")
    submit_route = _mock_ingest_and_done_job()

    with httpx.Client() as client:
        result = _submit(client)

    assert result == {"paper_id": 1, "chunks": 1, "status": "ingested"}
    assert submit_route.calls[0].request.headers["X-API-Key"] == "sekrit"


@respx.mock
def test_submit_omits_header_when_key_unset(monkeypatch):
    monkeypatch.delenv("PAPER_API_KEY", raising=False)
    submit_route = _mock_ingest_and_done_job()

    with httpx.Client() as client:
        _submit(client)

    assert "X-API-Key" not in submit_route.calls[0].request.headers


@respx.mock
def test_submit_returns_duplicate_on_409():
    respx.post("http://api.test/papers/ingest").mock(return_value=httpx.Response(409))

    with httpx.Client() as client:
        result = _submit(client)

    assert result == {"status": "duplicate"}


@respx.mock
def test_submit_raises_runtime_error_when_job_fails():
    respx.post("http://api.test/papers/ingest").mock(
        return_value=httpx.Response(202, json={"job_id": "job-1", "paper_id": 1})
    )
    respx.get("http://api.test/jobs/job-1").mock(
        return_value=httpx.Response(200, json={"id": "job-1", "status": "failed", "errors": ["boom"]})
    )

    with httpx.Client() as client, pytest.raises(RuntimeError, match="boom"):
        _submit(client)


class _SlowJobHandler(BaseHTTPRequestHandler):
    """Accepts the ingest POST at once, but answers GET /jobs/* only after a long delay."""

    delay = 3.0

    def do_POST(self):  # noqa: N802
        self._send(202, {"job_id": "job-1", "paper_id": 1})

    def do_GET(self):  # noqa: N802
        time.sleep(self.delay)
        with contextlib.suppress(OSError):  # the client may have given up already
            self._send(200, {"id": "job-1", "status": "running"})

    def _send(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_poll_timeout_bounds_a_slow_poll_request():
    """A poll sent just before the deadline must not wait the full submit_timeout (#1038)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowJobHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client() as client:
            start = time.monotonic()
            with pytest.raises(TimeoutError):
                ingest_client.submit_and_wait(
                    client,
                    f"http://127.0.0.1:{server.server_port}",
                    "x.pdf",
                    io.BytesIO(b"%PDF-"),
                    {"source": "arxiv"},
                    submit_timeout=30,
                    poll_timeout=1,
                    poll_interval=0,
                )
            elapsed = time.monotonic() - start
    finally:
        server.shutdown()
        server.server_close()

    assert elapsed < _SlowJobHandler.delay - 0.5


@respx.mock
def test_poll_request_timeout_is_capped_by_remaining_time():
    submit_route = _mock_ingest_and_done_job()
    job_route = respx.get("http://api.test/jobs/job-1").mock(
        return_value=httpx.Response(200, json={"id": "job-1", "status": "done", "result": {}})
    )

    with httpx.Client() as client:
        ingest_client.submit_and_wait(
            client,
            "http://api.test",
            "x.pdf",
            io.BytesIO(b"%PDF-"),
            {"source": "arxiv"},
            submit_timeout=30,
            poll_timeout=5,
            poll_interval=0,
        )

    assert submit_route.calls[0].request.extensions["timeout"]["read"] == 30
    assert job_route.calls[0].request.extensions["timeout"]["read"] <= 5


@respx.mock
def test_no_poll_request_is_sent_when_deadline_already_passed():
    respx.post("http://api.test/papers/ingest").mock(
        return_value=httpx.Response(202, json={"job_id": "job-1", "paper_id": 1})
    )
    job_route = respx.get("http://api.test/jobs/job-1").mock(return_value=httpx.Response(200, json={}))

    with httpx.Client() as client, pytest.raises(TimeoutError):
        ingest_client.submit_and_wait(
            client,
            "http://api.test",
            "x.pdf",
            io.BytesIO(b"%PDF-"),
            {"source": "arxiv"},
            poll_timeout=0,
            poll_interval=0,
        )

    assert job_route.call_count == 0
