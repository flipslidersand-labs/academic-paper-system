"""Tests for the paper-kb CLI (academic_paper_cli): exit codes, output formats, profiles, no key leaks."""

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from academic_paper_cli import main

ROOT = Path(__file__).parent.parent
KEY = "sk-test-SECRET-key-123"  # gitleaks:allow (test dummy)
BODY_SECRET = "SECRET-RESPONSE-BODY"

RESULTS = [
    {"rank": 1, "score": 0.9, "paper_id": 3, "chunk_index": 0, "page_start": 12, "snippet": "alpha beta."},
    {"rank": 2, "score": 0.8, "paper_id": 4, "chunk_index": 1, "page_start": None, "snippet": "line one\nline  two"},
]
SEARCH_BODY = {"mode": "nugget", "query": "q", "results": RESULTS}


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))  # never read the real ~/.config/paper-kb/profiles.toml
    monkeypatch.delenv("PAPER_PROFILE", raising=False)
    monkeypatch.setenv("PAPER_API_URL", "http://api.test")
    monkeypatch.setenv("PAPER_API_KEY", KEY)


@pytest.fixture
def seen():
    return []


def run(argv, capsys, seen, *, json_body=None, status=200, handler=None):
    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request) if handler else httpx.Response(status, json=json_body or {})

    code = main(argv, transport=httpx.MockTransport(respond))
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize(("status", "code"), [(401, 3), (403, 3), (404, 4), (422, 2), (500, 1)])
def test_http_status_maps_to_exit_code_without_leaking(status, code, capsys, seen):
    body = {"detail": f"{BODY_SECRET} {KEY}"}
    got, out, err = run(["stats"], capsys, seen, json_body=body, status=status)
    assert (got, out) == (code, "")
    assert err.strip()
    assert KEY not in err + out and BODY_SECRET not in err + out


@pytest.mark.parametrize(
    ("exc", "code"),
    [(httpx.ConnectError(f"boom {KEY}"), 5), (httpx.ReadTimeout(f"boom {KEY}"), 5), (RuntimeError(f"boom {KEY}"), 1)],
)
def test_transport_failures_exit_code_without_leaking(exc, code, capsys, seen):
    def boom(request):
        raise exc

    got, out, err = run(["stats"], capsys, seen, handler=boom)
    assert (got, out) == (code, "")
    assert err.strip() and KEY not in err and "boom" not in err and "Traceback" not in err


def test_unreadable_200_exits_1_without_the_body(capsys, seen):
    got, out, err = run(["stats"], capsys, seen, handler=lambda r: httpx.Response(200, text=f"not json {BODY_SECRET}"))
    assert (got, out) == (1, "") and BODY_SECRET not in err


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["frobnicate"],
        ["paper", "abc"],
        ["search", "q", "--mode", "bogus"],
        ["search", "q", "--limit", "0"],
        ["search", "q", "--format", "xml"],
        ["search", "q", "--max-chars", "-1"],
        ["list", "--sort", "newest"],
        ["stats", "--profile", "nope"],
        # the key is never taken from arguments, and argparse must not echo the value back
        ["stats", "--api-key=SECRET"],
        ["stats", "--api-key", "SECRET"],
        ["search", "q", "--format", "SECRET"],
    ],
)
def test_bad_arguments_exit_2_without_calling_the_api(argv, capsys, seen):
    got, out, err = run(argv, capsys, seen, json_body={})
    assert (got, out, seen) == (2, "", [])
    assert "SECRET" not in err and err.strip()


def test_requests_are_get_only_and_carry_the_key_header(capsys, seen):
    calls = [
        (["search", "rag", "--mode", "hybrid", "--limit", "2", "--paper-id", "7"], "/search"),
        (["paper", "7"], "/papers/7"),
        (["summary", "7"], "/papers/7/summary"),
        (["stats"], "/stats"),
        (["list", "--limit", "4", "--offset", "8", "--author", "Ng", "--category", "c", "--sort", "score"], "/papers"),
    ]
    for argv, path in calls:
        seen.clear()
        assert run(argv, capsys, seen, json_body={"ok": True})[0] == 0
        (request,) = seen
        assert (request.method, request.url.path) == ("GET", path)
        assert request.headers["x-api-key"] == KEY
    assert dict(seen[0].url.params) == {"limit": "4", "offset": "8", "sort": "score", "author": "Ng", "category": "c"}


def test_search_defaults_json_and_text_output(capsys, seen):
    got, out, err = run(["search", "q"], capsys, seen, json_body=SEARCH_BODY)
    assert (got, err) == (0, "")
    assert json.loads(out) == SEARCH_BODY
    assert dict(seen[0].url.params) == {"q": "q", "mode": "nugget", "limit": "5"}
    got, out, err = run(["search", "q", "--format", "text"], capsys, seen, json_body=SEARCH_BODY)
    assert (got, err) == (0, "")
    assert out == "[3 p.12] alpha beta.\n[4] line one line two\n"
    body = {"total": 1, "papers": [{"id": 1, "title": "T"}]}  # other commands: key: value lines
    _, out, _ = run(["list", "--format", "text"], capsys, seen, json_body=body)
    assert out == 'total: 1\npapers[0]: {"id": 1, "title": "T"}\n'


def test_text_output_never_carries_control_characters(capsys, seen):
    evil = "a\x1b[31mb\x1b]0;x\x07c\x00d\u00a0e\u200bf\r\ng"
    rows = {"results": [{"paper_id": "1\n2", "page_start": "\x1b", "snippet": evil}]}
    for argv, body in ((["search", "q"], rows), (["stats"], {"k\n1": evil})):
        out = run([*argv, "--format", "text"], capsys, seen, json_body=body)[1]
        assert out.count("\n") == 1 and all(c.isprintable() for c in out[:-1]), repr(out)


def _long_results():
    return {"results": [{"paper_id": i, "page_start": 1, "snippet": "x" * 1000} for i in range(1, 6)]}


def test_max_chars_cuts_whole_results_and_reports_on_stderr(capsys, seen):
    line = len("[1 p.1] " + "x" * 1000) + 1
    body = _long_results()

    def cut(limit, fmt="text"):
        return run(["search", "q", "--format", fmt, "--max-chars", str(limit)], capsys, seen, json_body=body)

    got, out, err = cut(2 * line)
    assert got == 0
    assert out.count("\n") == 2 and all(row.endswith("x" * 1000) for row in out.splitlines())
    assert "3" in err and KEY not in err
    assert cut(2 * line - 1)[1].count("\n") == 1
    got, out, err = cut(10)  # the first result is always printed whole
    assert (got, out.count("\n")) == (0, 1) and "4 of 5" in err
    got, out, _ = cut(10, "json")
    assert len(json.loads(out)["results"]) == 5  # the budget applies to text output only


def test_profiles_and_precedence(capsys, seen, monkeypatch):
    body = _long_results()

    def search(*argv):
        seen.clear()
        _, out, _ = run(["search", "q", *argv], capsys, seen, json_body=body)
        return out, dict(seen[0].url.params)

    out, params = search("--profile", "agent")
    assert (params["mode"], params["limit"], out.startswith("{")) == ("nugget", "5", True)
    out, params = search("--profile", "pipe")  # text, limit 3, max_chars 3000 -> 2 of 5 lines fit
    assert (params["limit"], out.startswith("[1 p.1]"), out.count("\n")) == ("3", True, 2)
    out, params = search("--profile", "pipe", "--limit", "9", "--format", "json", "--mode", "keyword")
    assert (params["limit"], params["mode"], out.startswith("{")) == ("9", "keyword", True)  # arguments win
    out, params = search("--profile", "pipe", "--max-chars", "100000")
    assert out.count("\n") == 5
    monkeypatch.setenv("PAPER_PROFILE", "pipe")
    out, params = search()  # the environment selects the profile
    assert (params["limit"], out.startswith("[1 p.1]")) == ("3", True)
    out, params = search("--profile", "agent")  # --profile beats PAPER_PROFILE
    assert (params["limit"], out.startswith("{")) == ("5", True)
    monkeypatch.setenv("PAPER_PROFILE", "nope")
    assert run(["search", "q"], capsys, seen, json_body=body)[0] == 2
    run(["list", "--profile", "pipe"], capsys, seen, json_body={"papers": []})  # profile limit is search-only
    assert seen[-1].url.params["limit"] == "20"


def test_cli_does_not_import_the_mcp_sdk():
    code = "import sys, academic_paper_cli; print([m for m in sys.modules if m.split('.')[0] in ('mcp', 'academic_paper_mcp')])"
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
