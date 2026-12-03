"""Guard against #965: stale responses must not overwrite newer UI state; 0-hit search shows "0 件".

frontend/index.html is plain Alpine.js, so the ``app()`` factory is extracted from the page and run
under node with a fake ``fetch`` whose responses the test resolves in a chosen order.
Skipped when ``node`` is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

INDEX = Path(__file__).parent.parent / "frontend" / "index.html"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is required to run the UI logic")

HARNESS = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const start = html.indexOf('function app()');
const end = html.indexOf('</script>', start);
const app = new Function(html.slice(start, end) + '\nreturn app;')();

// Fake fetch: every call parks until the test resolves it by URL substring.
const pending = [];
global.fetch = (url, opts = {}) => new Promise((resolve) => pending.push({ url: String(url), method: opts.method || 'GET', resolve }));
global.localStorage = { getItem: () => '', setItem: () => {} };
const alerts = [];
global.alert = (m) => alerts.push(m);

const resp = (status, body) => ({ ok: status >= 200 && status < 300, status, json: async () => body, text: async () => JSON.stringify(body) });
const tick = () => new Promise((r) => setTimeout(r, 0));
async function settle(url, status, body, method = 'GET') {
  const i = pending.findIndex((p) => p.url.includes(url) && p.method === method);
  if (i < 0) throw new Error('no pending request for ' + method + ' ' + url);
  pending.splice(i, 1)[0].resolve(resp(status, body));
  await tick();
}
const vis = (expr, st) => new Function('s', 'with (s) { return !!(' + expr + '); }')(st);

const scenarios = {
  async summary_stale_while_new_pending() {
    const s = app();
    const a = s.openSummary('A');
    const b = s.openSummary('B');
    await settle('/papers/A/summary', 200, { objective: 'sum-A' });
    await settle('/papers/A', 200, { title: 'title-A' });
    const mid = JSON.parse(JSON.stringify(s.modal));
    await settle('/papers/B/summary', 200, { objective: 'sum-B' });
    await settle('/papers/B', 200, { title: 'title-B' });
    await Promise.all([a, b]);
    return { mid, end: JSON.parse(JSON.stringify(s.modal)) };
  },
  async summary_stale_after_new_done() {
    const s = app();
    const a = s.openSummary('A');
    const b = s.openSummary('B');
    await settle('/papers/B/summary', 200, { objective: 'sum-B' });
    await settle('/papers/B', 200, { title: 'title-B' });
    await settle('/papers/A/summary', 404, {});
    await settle('/papers/A', 200, { title: 'title-A' });
    // A stale response should not even start the POST generation; if it does, answer it so A can finish.
    const posted = pending.some((p) => p.method === 'POST');
    if (posted) await settle('/papers/A/summary', 200, { objective: 'sum-A' }, 'POST');
    await Promise.all([a, b]);
    return { end: JSON.parse(JSON.stringify(s.modal)), posted };
  },
  async search_stale_response() {
    const s = app();
    s.query = 'slow';
    const a = s.doSearch();
    s.query = 'fast';
    const b = s.doSearch();
    await settle('q=fast', 200, { results: [{ paper_id: 'F', chunk_index: 0 }] });
    await settle('q=slow', 200, { results: [{ paper_id: 'S', chunk_index: 0 }] });
    await Promise.all([a, b]);
    return { ids: s.searchResults.map((r) => r.paper_id), loading: s.loading, alerts };
  },
  async search_stale_error_is_silent() {
    const s = app();
    s.query = 'slow';
    const a = s.doSearch();
    s.query = 'fast';
    const b = s.doSearch();
    await settle('q=fast', 200, { results: [{ paper_id: 'F', chunk_index: 0 }] });
    await settle('q=slow', 500, { detail: 'boom' });
    await Promise.all([a, b]);
    return { ids: s.searchResults.map((r) => r.paper_id), alerts };
  },
  async search_cleared_while_in_flight() {
    const s = app();
    s.query = 'slow';
    const a = s.doSearch();
    s.clearSearch();
    await settle('q=slow', 200, { results: [{ paper_id: 'S', chunk_index: 0 }] });
    await settle('/papers?', 200, { papers: [], total: 0 });
    await a;
    return { ids: s.searchResults.map((r) => r.paper_id), searched: s.searched, loading: s.loading };
  },
  async search_zero_results() {
    const s = app();
    s.query = 'nothing';
    const a = s.doSearch();
    await settle('q=nothing', 200, { results: [] });
    await a;
    const zero = html.match(/<div x-show="([^"]+)">\s*<div[^>]*>\s*<p[^>]*>検索結果 <span[^>]*>0<\/span> 件/);
    const list = html.match(/<!-- Paper list -->\s*<div x-show="([^"]+)"/);
    return {
      searched: s.searched,
      loading: s.loading,
      zero_block_found: !!zero,
      zero_visible: zero ? vis(zero[1], s) : null,
      list_visible: list ? vis(list[1], s) : null,
    };
  },
};

scenarios[process.argv[3]]().then((r) => console.log(JSON.stringify(r)), (e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    path = tmp_path_factory.mktemp("ui_harness") / "harness.js"
    path.write_text(HARNESS)
    return path


def _run(harness: Path, scenario: str) -> dict:
    out = subprocess.run(
        ["node", str(harness), str(INDEX), scenario], capture_output=True, text=True, timeout=30, check=False
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_open_summary_ignores_stale_response(harness):
    # A's answers arrive while B's modal is still loading: B's modal must stay untouched.
    r = _run(harness, "summary_stale_while_new_pending")
    assert r["mid"]["title"] == ""
    assert r["mid"]["summary"] is None
    assert r["mid"]["loading"] is True
    assert r["end"]["title"] == "title-B"
    assert r["end"]["summary"] == {"objective": "sum-B"}
    assert r["end"]["loading"] is False


def test_open_summary_stale_response_after_new_finished(harness):
    r = _run(harness, "summary_stale_after_new_done")
    assert r["end"]["title"] == "title-B"
    assert r["end"]["summary"] == {"objective": "sum-B"}
    assert r["end"]["error"] == ""
    assert r["posted"] is False, "a superseded request must not trigger summary generation"


def test_do_search_ignores_stale_response(harness):
    r = _run(harness, "search_stale_response")
    assert r["ids"] == ["F"]
    assert r["loading"] is False


def test_do_search_stale_error_does_not_alert(harness):
    r = _run(harness, "search_stale_error_is_silent")
    assert r["ids"] == ["F"]
    assert r["alerts"] == []


def test_do_search_response_after_clear_is_dropped(harness):
    r = _run(harness, "search_cleared_while_in_flight")
    assert r["ids"] == []
    assert r["searched"] is False
    assert r["loading"] is False


def test_search_zero_results_shows_empty_message(harness):
    r = _run(harness, "search_zero_results")
    assert r["searched"] is True
    assert r["loading"] is False
    assert r["zero_block_found"], "expected a '検索結果 0 件' block in the page"
    assert r["zero_visible"] is True
    assert r["list_visible"] is False, "0-hit search must not fall back to the paper list"
