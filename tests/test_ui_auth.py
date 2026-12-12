"""#386: the bundled SPA must send X-API-Key; data endpoints stay gated."""

import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from academic_paper.config import get_settings
from academic_paper.server import app

INDEX = Path(__file__).parent.parent / "frontend" / "index.html"


def _client(temp_db):
    with (
        patch.object(get_settings(), "academic_db", temp_db),
        patch("academic_paper.server.EmbedderClient", return_value=MagicMock(embed=AsyncMock())),
        patch("academic_paper.server.QdrantStore", return_value=MagicMock()),
    ):
        return TestClient(app)


def test_frontend_sends_api_key_on_every_api_call():
    html = INDEX.read_text(encoding="utf-8")
    # The only raw fetch() is inside apiFetch; everything else must go through it.
    assert len(re.findall(r"(?<![\w.])fetch\(", html)) == 1
    assert "headers.set('X-API-Key'" in html
    assert "localStorage.getItem('apiKey')" in html
    assert 'type="password"' in html


def test_api_data_endpoints_require_key_while_ui_shell_is_static(temp_db):
    client = _client(temp_db)
    with patch.object(get_settings(), "api_key", "secret-key"):
        # Every endpoint the SPA calls is gated; with the header it works.
        for path in ("/stats", "/papers", "/search?q=x", "/papers/1/summary"):
            assert client.get(path).status_code == 401, path
            assert client.get(path, headers={"X-API-Key": "secret-key"}).status_code != 401, path
        # The static shell holds no data (browser navigation cannot send X-API-Key).
        assert client.get("/ui/").status_code == 200


def test_frontend_list_load_checks_response_and_drops_stale():  # #722
    html = INDEX.read_text(encoding="utf-8")
    body = html[html.index("async loadPapers()") : html.index("toggleSort() {")]
    assert "!r.ok" in body
    assert "data.papers ?? []" in body and "data.total ?? 0" in body
    assert "_listSeq" in body
    assert "listError" in html


def test_frontend_filter_and_sort_changes_reset_offset():  # #892
    html = INDEX.read_text(encoding="utf-8")
    # Author/category inputs must not call loadPapers() directly (offset would stay on a later page).
    for model in ("filterAuthor", "filterCategory"):
        tag = re.search(rf'<input[^>]*x-model="{model}"[^>]*>', html).group(0)
        assert '@change="applyFilter()"' in tag, model
    assert '@change="loadPapers()"' not in html
    body = html[html.index("applyFilter() {") : html.index("toggleSort() {")]
    assert body.index("this.offset = 0") < body.index("this.loadPapers()")
    sort_body = html[html.index("toggleSort() {") : html.index("async doSearch()")]
    assert sort_body.index("this.offset = 0") < sort_body.index("this.loadPapers()")
    # Paging keeps its own offset arithmetic.
    assert "this.offset += this.limit" in html and "this.offset - this.limit" in html


def test_security_headers_on_ui_and_api_734(temp_db):
    client = _client(temp_db)
    for path in ("/ui/", "/health"):
        r = client.get(path)
        assert r.headers["X-Content-Type-Options"] == "nosniff", path
        assert r.headers["X-Frame-Options"] == "DENY", path
        assert r.headers["Referrer-Policy"] == "no-referrer", path
    assert "Content-Security-Policy" not in client.get("/health").headers


def test_ui_csp_matches_index_html_734(temp_db):
    import base64
    import hashlib

    csp = _client(temp_db).get("/ui/").headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in csp
    assert "default-src 'self'" in csp
    assert "connect-src 'self'" in csp
    html = INDEX.read_text(encoding="utf-8")
    # Alpine is vendored (CSP build): no external script host, no 'unsafe-eval' (#1037).
    assert not re.findall(r'<script[^>]*\bsrc="https?://', html)
    assert "jsdelivr" not in csp
    script_src = next(d for d in csp.split(";") if d.strip().startswith("script-src"))
    assert "'unsafe-eval'" not in script_src
    assert "'unsafe-inline'" not in script_src
    # Every inline <script> block is allowed by hash; nothing else besides 'self'.
    hashes = []
    for body in re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S):
        digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
        hashes.append(f"'sha256-{digest}'")
    assert script_src.split()[1:] == ["'self'", *hashes]


def test_ui_serves_vendored_alpine_csp_build_1037(temp_db):
    client = _client(temp_db)
    r = client.get("/ui/vendor/alpine-csp.min.js")
    assert r.status_code == 200
    assert b"Alpine" in r.content
