"""Tests for academic_paper_client: I/O-free request building and error classification."""

import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from academic_paper_client import (
    DEFAULT_API_URL,
    ErrorKind,
    Request,
    classify_exception,
    classify_status,
    error_message,
    list_request,
    paper_request,
    resolve_connection,
    search_request,
    stats_request,
    summary_request,
)


def test_search_request_defaults_and_optional_paper_id():
    assert search_request("rag") == Request("/search", {"q": "rag", "mode": "nugget", "limit": 5})
    scoped = search_request("rag", mode="hybrid", limit=9, paper_id=0)
    assert scoped.params == {"q": "rag", "mode": "hybrid", "limit": 9, "paper_id": 0}


def test_list_request_omits_unset_filters():
    assert list_request() == Request("/papers", {"limit": 20, "offset": 0, "sort": "ingested_at"})
    assert list_request(author="", category="").params == {"limit": 20, "offset": 0, "sort": "ingested_at"}
    full = list_request(limit=3, offset=6, author="Ng", category="cs.AI", sort="score")
    assert full.params == {"limit": 3, "offset": 6, "sort": "score", "author": "Ng", "category": "cs.AI"}


def test_id_and_stats_paths_carry_no_query():
    assert paper_request(7) == Request("/papers/7", None)
    assert summary_request(7) == Request("/papers/7/summary", None)
    assert stats_request() == Request("/stats", None)


def test_resolve_connection_prefers_arguments_then_environment(monkeypatch):
    monkeypatch.setenv("PAPER_API_URL", "http://env.test:1")
    monkeypatch.setenv("PAPER_API_KEY", "env-key")
    assert resolve_connection() == ("http://env.test:1", {"X-API-Key": "env-key"})
    assert resolve_connection("http://arg.test:2", "arg-key") == ("http://arg.test:2", {"X-API-Key": "arg-key"})
    assert resolve_connection(api_key="") == ("http://env.test:1", {})  # an explicit empty key beats the env
    monkeypatch.delenv("PAPER_API_URL")
    monkeypatch.delenv("PAPER_API_KEY")
    assert resolve_connection() == (DEFAULT_API_URL, {})


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (200, None),
        (399, None),
        (400, ErrorKind.SERVER),
        (401, ErrorKind.AUTH),
        (403, ErrorKind.FORBIDDEN),
        (404, ErrorKind.NOT_FOUND),
        (422, ErrorKind.BAD_REQUEST),
        (429, ErrorKind.SERVER),
        (500, ErrorKind.SERVER),
        (503, ErrorKind.SERVER),
    ],
)
def test_classify_status(status, kind):
    assert classify_status(status) is kind


def test_classify_exception_splits_timeout_from_unreachable():
    assert classify_exception(httpx.ReadTimeout("slow")) is ErrorKind.TIMEOUT
    assert classify_exception(httpx.ConnectTimeout("slow")) is ErrorKind.TIMEOUT
    assert classify_exception(httpx.ConnectError("refused")) is ErrorKind.UNREACHABLE
    assert classify_exception(httpx.ReadError("reset")) is ErrorKind.UNREACHABLE


def test_error_message_is_short_and_names_the_operation():
    assert error_message("get_paper", ErrorKind.NOT_FOUND) == "get_paper: not found"
    assert "PAPER_API_KEY" in error_message("x", ErrorKind.AUTH)
    assert "read scope" in error_message("x", ErrorKind.FORBIDDEN)
    assert "rejected" in error_message("x", ErrorKind.BAD_REQUEST)
    assert "PAPER_API_URL" in error_message("x", ErrorKind.UNREACHABLE)
    assert "in time" in error_message("x", ErrorKind.TIMEOUT)
    assert error_message("x", ErrorKind.SERVER, 502) == "x: the paper API failed (HTTP 502)"
    assert error_message("x", ErrorKind.SERVER) == "x: the paper API failed"


def test_every_kind_has_a_distinct_message_without_secrets():
    secret = "sk-secret-key-123"
    messages = {error_message("op", kind, 500) for kind in ErrorKind}
    assert len(messages) == len(ErrorKind)
    # The inputs that could carry secrets (key, body, exception text) are not parameters at all:
    # the classifiers take only a status code or an exception *type*, and the text is fixed.
    exc = httpx.ConnectError(f"boom {secret} 10.0.0.1")
    text = error_message("op", classify_exception(exc))
    assert secret not in text
    assert "10.0.0.1" not in text


def test_client_package_does_not_import_mcp():
    # A fresh interpreter, so modules other tests imported do not mask a leak.
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import academic_paper_client\n"
        "leaked = [m for m in sys.modules if m == 'mcp' or m.startswith('mcp.')]\n"
        "sys.exit(f'imported {leaked}' if leaked else 0)"
    )
    root = str(Path(__file__).resolve().parent.parent)
    result = subprocess.run([sys.executable, "-I", "-c", code, root], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
