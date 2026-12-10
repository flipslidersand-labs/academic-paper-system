"""Unit tests for collector scripts' fetch/parse logic (#151).

These cover the code paths the nightly cron exercises before hitting the
ingest API: search-API response parsing, filtering, and pure formatting
helpers. HTTP calls are mocked with respx.
"""

import json
import xml.etree.ElementTree as ET
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

# scripts/ is added to sys.path in tests/conftest.py (#272).
import generate_portfolio  # noqa: E402
import httpx
import openalex_collect  # noqa: E402
import pubmed_collect  # noqa: E402
import pytest
import respx
import semantic_scholar_collect  # noqa: E402
from arxiv_collect import fetch_papers as arxiv_fetch_papers  # noqa: E402

ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2410.10071v1</id>
    <title>Content Caching-Assisted Vehicular Edge Computing</title>
    <author><name>Jinjin Shen</name></author>
    <author><name>Yan Lin</name></author>
    <category term="cs.MA"/>
    <published>2024-10-14T00:00:00Z</published>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00001v2</id>
    <title>Old Paper</title>
    <author><name>Someone</name></author>
    <category term="cs.AI"/>
    <published>2023-01-01T00:00:00Z</published>
  </entry>
</feed>
"""


@respx.mock
def test_arxiv_fetch_papers_parses_atom():
    respx.get(url__startswith="https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, text=ARXIV_ATOM)
    )
    papers = arxiv_fetch_papers(["cs.AI"], max_results=10)

    assert len(papers) == 2
    p = papers[0]
    assert p["arxiv_id"] == "2410.10071v1"
    assert p["title"] == "Content Caching-Assisted Vehicular Edge Computing"
    assert p["authors"] == ["Jinjin Shen", "Yan Lin"]
    assert p["categories"] == ["cs.MA"]
    assert p["published_date"] == "2024-10-14"
    assert p["file_name"] == "arxiv_2410.10071v1.pdf"
    assert p["pdf_url"].endswith("2410.10071v1.pdf")


ARXIV_ATOM_EMPTY_ELEMENTS = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id></id>
    <title>Has empty id</title>
    <author><name>Someone</name></author>
    <category term="cs.AI"/>
    <published>2024-10-14T00:00:00Z</published>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2410.10071v1</id>
    <title></title>
    <author><name>Someone Else</name></author>
    <category term="cs.AI"/>
    <published>2024-10-14T00:00:00Z</published>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00001v2</id>
    <title>Valid Paper</title>
    <author><name>Third Person</name></author>
    <category term="cs.AI"/>
    <published>2023-01-01T00:00:00Z</published>
  </entry>
</feed>
"""


@respx.mock
def test_arxiv_fetch_papers_skips_empty_id_or_title_elements():
    """Entries with empty (but present) <id>/<title> text must not raise (#337)."""
    respx.get(url__startswith="https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, text=ARXIV_ATOM_EMPTY_ELEMENTS)
    )
    papers = arxiv_fetch_papers(["cs.AI"], max_results=10)

    assert [p["arxiv_id"] for p in papers] == ["2301.00001v2"]


@respx.mock
def test_arxiv_fetch_papers_date_post_filter():
    respx.get(url__startswith="https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, text=ARXIV_ATOM)
    )
    papers = arxiv_fetch_papers(["cs.AI"], max_results=10, from_date="2024-01-01")

    assert [p["arxiv_id"] for p in papers] == ["2410.10071v1"]


def _s2_paper(pid: str, with_pdf: bool = True) -> dict:
    return {
        "paperId": pid,
        "title": f"Paper {pid}",
        "authors": [{"name": "A"}],
        "publicationDate": "2026-01-01",
        "fieldsOfStudy": ["Computer Science"],
        "openAccessPdf": {"url": f"https://example.org/{pid}.pdf"} if with_pdf else None,
    }


@respx.mock
def test_s2_fetch_papers_filters_and_dedupes():
    respx.get(url__startswith=semantic_scholar_collect.S2_API).mock(
        return_value=httpx.Response(
            200,
            json={
                "total": 4,
                "data": [_s2_paper("aaa"), _s2_paper("aaa"), _s2_paper("bbb", with_pdf=False), _s2_paper("ccc")],
            },
        )
    )
    papers, fetch_error = semantic_scholar_collect.fetch_papers("query", max_results=10)

    assert fetch_error is None
    assert [p["paperId"] for p in papers] == ["aaa", "ccc"]  # dedup + no-PDF filtered


@respx.mock
def test_s2_fetch_papers_reports_fetch_error():
    respx.get(url__startswith=semantic_scholar_collect.S2_API).mock(return_value=httpx.Response(500, text="boom"))
    papers, fetch_error = semantic_scholar_collect.fetch_papers("query", max_results=10)

    assert papers == []
    assert fetch_error is not None


@respx.mock
def test_pubmed_fetch_pmc_ids():
    respx.get(url__startswith=pubmed_collect.ESEARCH_URL).mock(
        return_value=httpx.Response(200, json={"esearchresult": {"idlist": ["111", "222"]}})
    )
    with httpx.Client() as client:
        assert pubmed_collect.fetch_pmc_ids(["ai"], max_results=5, client=client) == ["111", "222"]


@respx.mock
def test_pubmed_error_message_does_not_leak_api_key():
    respx.get(url__startswith=pubmed_collect.ESEARCH_URL).mock(return_value=httpx.Response(429))
    with httpx.Client() as client:
        with pytest.raises(httpx.HTTPStatusError) as ei:
            pubmed_collect.fetch_pmc_ids(["ai"], max_results=5, client=client, api_key="SECRETKEY123")
    assert "SECRETKEY123" in str(ei.value)  # precondition: raw str leaks
    msg = pubmed_collect._safe_error(ei.value)
    assert "SECRETKEY123" not in msg
    assert "429" in msg


def test_pubmed_main_uses_ncbi_api_key_env(monkeypatch):
    seen = {}

    def fake_fetch(terms, max_results, *, client, api_key="", **kw):
        seen["api_key"] = api_key
        return []

    monkeypatch.setattr(pubmed_collect, "fetch_pmc_ids", fake_fetch)
    monkeypatch.setenv("NCBI_API_KEY", "ENVKEY")
    monkeypatch.setattr("sys.argv", ["pubmed_collect.py"])
    with pytest.raises(SystemExit) as ei:
        pubmed_collect.main()
    assert ei.value.code == 0
    assert seen["api_key"] == "ENVKEY"


def test_pubmed_parse_article():
    xml = """
    <article>
      <article-id pub-id-type="pmc">123456</article-id>
      <article-title>Deep Learning in Medicine</article-title>
      <contrib-group>
        <contrib contrib-type="author">
          <name><surname>Tanaka</surname><given-names>Yuki</given-names></name>
        </contrib>
      </contrib-group>
      <pub-date pub-type="epub"><year>2026</year><month>3</month><day>5</day></pub-date>
      <subject>Oncology</subject>
    </article>
    """
    meta = pubmed_collect._parse_article(ET.fromstring(xml))
    assert meta == {
        "pmc_id": "123456",
        "title": "Deep Learning in Medicine",
        "authors": ["Yuki Tanaka"],
        "pub_date": "2026-03-05",
        "categories": ["Oncology"],
    }


def test_pubmed_parse_article_without_pmc_id_returns_none():
    assert pubmed_collect._parse_article(ET.fromstring("<article/>")) is None


def test_openalex_request_does_not_select_abstract_inverted_index(monkeypatch):
    """#952: the collector never reads the abstract, so the API request must not ask for it."""
    assert "abstract_inverted_index" not in openalex_collect.FIELDS.split(",")
    assert not hasattr(openalex_collect, "reconstruct_abstract")

    captured: dict = {}

    def fake_get(url, params=None, timeout=None):
        captured.update(params or {})
        raise RuntimeError("stop after capturing the request")

    monkeypatch.setattr(openalex_collect.httpx, "get", fake_get)
    openalex_collect.fetch_papers("rag", max_results=1)
    assert "abstract_inverted_index" not in captured["select"].split(",")


def test_openalex_pdf_url_prefers_arxiv():
    work = {
        "ids": {"arxiv": "https://arxiv.org/abs/2608.27417"},
        "open_access": {"oa_url": "https://example.org/landing"},
    }
    assert openalex_collect.get_pdf_url(work) == "https://arxiv.org/pdf/2608.27417.pdf"


def test_openalex_pdf_url_requires_direct_pdf():
    assert openalex_collect.get_pdf_url({"open_access": {"oa_url": "https://example.org/landing"}}) is None
    assert (
        openalex_collect.get_pdf_url({"open_access": {"oa_url": "https://example.org/x.pdf"}})
        == "https://example.org/x.pdf"
    )


def test_portfolio_score_badge_tiers():
    assert "—" in generate_portfolio.score_badge(None)
    assert "bg-green-100" in generate_portfolio.score_badge(0.9)
    assert "bg-yellow-100" in generate_portfolio.score_badge(0.5)
    assert "bg-gray-100" in generate_portfolio.score_badge(0.1)


def test_score_badge_boundaries():
    # Thresholds are inclusive (>=): flipping to > must be caught.
    assert "bg-green-100" in generate_portfolio.score_badge(0.7)
    assert "bg-yellow-100" in generate_portfolio.score_badge(0.6999)
    assert "bg-yellow-100" in generate_portfolio.score_badge(0.4)
    assert "bg-gray-100" in generate_portfolio.score_badge(0.3999)


def test_score_badge_extremes_and_truncation():
    full = generate_portfolio.score_badge(1.0)
    assert "bg-green-100" in full
    assert ">100</span>" in full
    zero = generate_portfolio.score_badge(0.0)
    assert "bg-gray-100" in zero
    assert ">0</span>" in zero
    # Displayed value truncates (int), it does not round.
    truncated = generate_portfolio.score_badge(0.699)
    assert ">69</span>" in truncated
    assert "bg-yellow-100" in truncated


def _build_html_with_authors(authors: list) -> str:
    papers = [{"id": 1, "title": "T", "authors": authors, "source": "arxiv", "file_name": "x.pdf"}]
    return generate_portfolio.build_html(papers, {}, "2026-08-31")


def test_build_html_authors_exactly_four_has_no_et_al():
    out = _build_html_with_authors(["Auth1", "Auth2", "Auth3", "Auth4"])
    assert "Auth1, Auth2, Auth3, Auth4" in out
    assert "et al" not in out


def test_build_html_more_than_four_authors_truncated_with_et_al():
    out = _build_html_with_authors(["Auth1", "Auth2", "Auth3", "Auth4", "Auth5"])
    assert "Auth1, Auth2, Auth3, Auth4 et al." in out
    assert "Auth5" not in out


def test_portfolio_source_link_escapes_and_links():
    paper = {"source": "arxiv", "file_name": "arxiv_2410.10071v1.pdf", "title": "<b>Title</b>"}
    link = generate_portfolio.source_link(paper)
    assert "&lt;b&gt;Title&lt;/b&gt;" in link
    assert "arxiv.org/abs/" in link


def test_portfolio_source_link_builds_correct_arxiv_url():
    paper = {"source": "arxiv", "file_name": "arxiv_2410.01234.pdf", "title": "T"}
    link = generate_portfolio.source_link(paper)
    assert 'href="https://arxiv.org/abs/2410.01234"' in link


def test_portfolio_source_link_unknown_file_name_falls_back_to_span():
    paper = {"source": "arxiv", "file_name": "not-an-arxiv-name.pdf", "title": "T"}
    link = generate_portfolio.source_link(paper)
    assert link == "<span>T</span>"


def test_portfolio_build_html_smoke():
    papers = [{"id": 1, "title": "T", "authors": ["A"], "score": 0.8, "source": "arxiv", "file_name": "x.pdf"}]
    html_out = generate_portfolio.build_html(papers, {1: {"objective": "obj"}}, "2026-08-31")
    assert "1 papers" in html_out
    assert "obj" in html_out


def test_portfolio_build_html_footer_has_no_stale_org_path():
    """Regression test for #434: footer must not hardcode the pre-move owner."""
    html_out = generate_portfolio.build_html([], {}, "2026-08-31")
    assert "github.com/flipslidersand/academic-paper-system" not in html_out
    assert "github.com/flipslidersand-labs/academic-paper-system" in html_out


def _fake_urlopen(pages, key="papers"):
    """Build a urlopen stand-in that pages through `pages` by the offset query param.

    fetch_all() passes a urllib.request.Request (#418); use .full_url like urlopen would.
    """

    def _urlopen(req, timeout=15):
        offset = int(parse_qs(urlparse(req.full_url).query).get("offset", ["0"])[0])
        page = pages[offset // 100] if offset // 100 < len(pages) else []

        class _Resp:
            def read(self):
                return json.dumps({key: page}).encode()

        return _Resp()

    return _urlopen


def test_portfolio_fetch_all_stops_on_partial_batch(monkeypatch):
    pages = [[{"id": i} for i in range(100)], [{"id": i} for i in range(100, 130)]]
    monkeypatch.setattr(generate_portfolio, "urlopen", _fake_urlopen(pages))

    items = generate_portfolio.fetch_all("http://api.example/papers?sort=score")

    assert len(items) == 130
    assert items[0]["id"] == 0
    assert items[-1]["id"] == 129


def test_portfolio_fetch_all_stops_on_empty_batch(monkeypatch):
    monkeypatch.setattr(generate_portfolio, "urlopen", _fake_urlopen([[]]))

    assert generate_portfolio.fetch_all("http://api.example/summaries?") == []


def test_portfolio_fetch_all_exits_1_on_url_error(monkeypatch, capsys):
    def _raise(req, timeout=15):
        raise URLError("connection refused")

    monkeypatch.setattr(generate_portfolio, "urlopen", _raise)

    with pytest.raises(SystemExit) as exc:
        generate_portfolio.fetch_all("http://api.example/papers?sort=score")

    assert exc.value.code == 1
    assert "fetch failed" in capsys.readouterr().err


def test_portfolio_fetch_all_sends_x_api_key_when_env_set(monkeypatch):
    monkeypatch.setenv("PAPER_API_KEY", "secret-key")
    captured = {}

    def _urlopen(req, timeout=15):
        captured["header"] = req.get_header("X-api-key")

        class _Resp:
            def read(self):
                return b'{"papers": []}'

        return _Resp()

    monkeypatch.setattr(generate_portfolio, "urlopen", _urlopen)

    generate_portfolio.fetch_all("http://api.example/papers?sort=score")

    assert captured["header"] == "secret-key"


def test_portfolio_fetch_all_no_key_sends_no_auth_header(monkeypatch):
    monkeypatch.delenv("PAPER_API_KEY", raising=False)
    captured = {}

    def _urlopen(req, timeout=15):
        captured["header"] = req.get_header("X-api-key")

        class _Resp:
            def read(self):
                return b'{"papers": []}'

        return _Resp()

    monkeypatch.setattr(generate_portfolio, "urlopen", _urlopen)

    generate_portfolio.fetch_all("http://api.example/papers?sort=score")

    assert captured["header"] is None


def test_portfolio_fetch_all_401_exits_with_auth_error_not_empty_warning(monkeypatch, capsys):
    def _raise(req, timeout=15):
        raise HTTPError("http://api.example/papers", 401, "Unauthorized", {}, None)

    monkeypatch.setattr(generate_portfolio, "urlopen", _raise)

    with pytest.raises(SystemExit) as exc:
        generate_portfolio.fetch_all("http://api.example/papers?sort=score")

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "authentication failed" in err
    assert "PAPER_API_KEY" in err


def test_portfolio_category_badges_escapes_and_limits_to_five():
    cats = ["<script>", "b", "c", "d", "e", "f"]
    out = generate_portfolio.category_badges(cats)

    assert "&lt;script&gt;" in out
    for c in ["b", "c", "d", "e"]:
        assert f">{c}<" in out
    assert ">f<" not in out


def test_portfolio_category_badges_empty_input():
    assert generate_portfolio.category_badges([]) == ""
    assert generate_portfolio.category_badges(None) == ""


def test_portfolio_main_writes_index_and_json(monkeypatch, tmp_path):
    papers = [{"id": 1, "title": "T", "authors": ["A"], "score": 0.8, "source": "arxiv", "file_name": "x.pdf"}]
    summaries = [{"paper_id": 1, "objective": "obj"}]

    def _fake_fetch_all(url):
        return summaries if "summaries" in url else papers

    monkeypatch.setattr(generate_portfolio, "fetch_all", _fake_fetch_all)
    out_dir = tmp_path / "docs"
    monkeypatch.setattr(
        "sys.argv", ["generate_portfolio.py", "--api-url", "http://api.example", "--output-dir", str(out_dir)]
    )

    generate_portfolio.main()

    index_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "1 papers" in index_html
    assert "obj" in index_html
    papers_json = json.loads((out_dir / "papers.json").read_text(encoding="utf-8"))
    assert papers_json["count"] == 1
    # #856: only allowlisted public fields (no id / file_name)
    assert papers_json["papers"] == [{"title": "T", "authors": ["A"], "score": 0.8, "source": "arxiv"}]


def test_portfolio_main_aborts_when_no_papers_fetched(monkeypatch, tmp_path):
    monkeypatch.setattr(generate_portfolio, "fetch_all", lambda url: [])
    out_dir = tmp_path / "docs"
    monkeypatch.setattr("sys.argv", ["generate_portfolio.py", "--output-dir", str(out_dir)])

    with pytest.raises(SystemExit) as exc_info:
        generate_portfolio.main()

    assert exc_info.value.code == 1
    assert not (out_dir / "index.html").exists()


# --- #527: openalex / semantic_scholar use shared helpers ---


@pytest.mark.parametrize("module_name", ["openalex_collect", "semantic_scholar_collect"])
def test_fetch_failure_writes_fetch_error_summary_and_exits_1(monkeypatch, tmp_path, module_name):
    module = {"openalex_collect": openalex_collect, "semantic_scholar_collect": semantic_scholar_collect}[module_name]
    monkeypatch.setattr(module, "fetch_papers", lambda *a, **k: ([], "api 500"))
    out = tmp_path / "s.json"
    monkeypatch.setattr("sys.argv", [module_name, "--summary-file", str(out)])
    with pytest.raises(SystemExit) as ei:
        module.main()
    assert ei.value.code == 1
    data = json.loads(out.read_text())
    assert data["fetched"] == 0
    assert data["fetch_error"] == "api 500"


def _capture_ingest(monkeypatch):
    import contextlib

    import _collect_common

    captured = {}

    @contextlib.contextmanager
    def _fake_download(client, url, timeout=60, max_mb=None):
        captured["url"] = url
        yield "/tmp/fake.pdf"

    def _fake_ingest(client, api_url, file_name, tmp_path, metadata, poll_timeout=300):
        captured["file_name"] = file_name
        captured["metadata"] = metadata
        return {"status": "ingested"}

    monkeypatch.setattr(_collect_common, "download_pdf", _fake_download)
    monkeypatch.setattr(_collect_common, "ingest_pdf", _fake_ingest)
    return captured


def test_s2_ingest_paper_metadata_source(monkeypatch):
    captured = _capture_ingest(monkeypatch)
    paper = _s2_paper("abcdef1234567890")
    paper.update(
        title="T\nx",
        authors=[{"name": "A"}],
        fieldsOfStudy=["CS"],
        publicationDate="2025-01-02",
    )
    result = semantic_scholar_collect.ingest_paper(None, paper, "http://api")
    assert result["s2_id"] == "abcdef1234567890"
    assert captured["file_name"] == "s2_abcdef123456.pdf"
    assert captured["metadata"] == {
        "title": "T x",
        "authors": json.dumps(["A"]),
        "categories": json.dumps(["CS"]),
        "published_date": "2025-01-02",
        "source": "semantic_scholar",
    }


def test_openalex_ingest_paper_metadata_source(monkeypatch):
    captured = _capture_ingest(monkeypatch)
    work = {
        "id": "https://openalex.org/W123",
        "title": "Title",
        "_pdf_url": "https://example.com/a.pdf",
        "authorships": [{"author": {"display_name": "A"}}, {"author": {}}],
        "topics": [{"field": {"display_name": "CS"}}],
        "publication_date": None,
    }
    result = openalex_collect.ingest_paper(None, work, "http://api")
    assert result["id"] == "W123"
    assert captured["url"] == "https://example.com/a.pdf"
    assert captured["metadata"] == {
        "title": "Title",
        "authors": json.dumps(["A"]),
        "categories": json.dumps(["CS"]),
        "published_date": "",
        "source": "openalex",
    }


# --- #961: each collector passes its own ID keys to run_collect ---


def _recorded_label_keys(monkeypatch, module, argv):
    seen = {}
    monkeypatch.setattr(module, "run_collect", lambda *a, **k: seen.update(k))
    monkeypatch.setattr("sys.argv", argv)
    module.main()
    return seen["label_keys"]


def test_s2_main_passes_paper_id_label_key(monkeypatch):
    monkeypatch.setattr(semantic_scholar_collect, "fetch_papers", lambda **k: ([{"paperId": "p1"}], None))
    assert _recorded_label_keys(monkeypatch, semantic_scholar_collect, ["s2"]) == ("paperId",)


def test_openalex_main_passes_id_label_key(monkeypatch):
    monkeypatch.setattr(openalex_collect, "fetch_papers", lambda **k: ([{"id": "https://openalex.org/W1"}], None))
    assert _recorded_label_keys(monkeypatch, openalex_collect, ["openalex"]) == ("id",)


def test_pubmed_main_passes_pmc_id_label_key(monkeypatch):
    monkeypatch.setattr(pubmed_collect.time, "sleep", lambda s: None)
    monkeypatch.setattr(pubmed_collect, "fetch_pmc_ids", lambda *a, **k: ["1"])
    monkeypatch.setattr(pubmed_collect, "fetch_paper_metadata", lambda *a, **k: [{"pmc_id": "1"}])
    assert _recorded_label_keys(monkeypatch, pubmed_collect, ["pubmed"]) == ("pmc_id",)


# --- #528: pubmed uses shared helpers ---


def _run_pubmed_main(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["pubmed_collect", *argv])
    pubmed_collect.main()


def test_pubmed_zero_results_writes_zero_summary_and_exits_0(monkeypatch, tmp_path):
    monkeypatch.setattr(pubmed_collect, "fetch_pmc_ids", lambda *a, **k: [])
    out = tmp_path / "s.json"
    with pytest.raises(SystemExit) as ei:
        _run_pubmed_main(monkeypatch, ["--summary-file", str(out)])
    assert ei.value.code == 0
    assert json.loads(out.read_text()) == {"fetched": 0, "ingested": 0, "duplicate": 0, "failed": 0, "detail": []}


def test_pubmed_fetch_failure_keeps_current_behavior_no_summary(monkeypatch, tmp_path):
    # NEEDS_CONFIRMATION (#528): writing fetch_error here is undecided; current behavior is exit 1, no summary.
    def _boom(*a, **k):
        raise RuntimeError("ncbi down")

    monkeypatch.setattr(pubmed_collect, "fetch_pmc_ids", _boom)
    out = tmp_path / "s.json"
    with pytest.raises(SystemExit) as ei:
        _run_pubmed_main(monkeypatch, ["--summary-file", str(out)])
    assert ei.value.code == 1
    assert not out.exists()


def test_pubmed_ingest_paper_metadata_source(monkeypatch):
    captured = _capture_ingest(monkeypatch)
    paper = {"pmc_id": "123", "title": "T", "authors": ["A"], "pub_date": None, "categories": ["x"]}
    result = pubmed_collect.ingest_paper(None, paper, "http://api")
    assert result["label"] == "PMC123"
    assert captured["file_name"] == "pmc_123.pdf"
    assert captured["metadata"] == {
        "title": "T",
        "authors": json.dumps(["A"]),
        "categories": json.dumps(["x"]),
        "published_date": "",
        "source": "pubmed",
    }


def test_pubmed_main_keeps_rate_limit_sleep_and_shared_client(monkeypatch):
    sleeps = []
    monkeypatch.setattr(pubmed_collect.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(pubmed_collect, "fetch_pmc_ids", lambda *a, **k: ["1"])
    seen = {}

    def _meta(ids, client, api_key=""):
        seen["client"] = client
        return [{"pmc_id": "1", "title": "T", "authors": [], "pub_date": None, "categories": []}]

    monkeypatch.setattr(pubmed_collect, "fetch_paper_metadata", _meta)
    monkeypatch.setattr(pubmed_collect, "ingest_paper", lambda *a, **k: {"status": "ingested", "label": "PMC1"})
    _run_pubmed_main(monkeypatch, [])
    assert isinstance(seen["client"], httpx.Client)
    assert sleeps.count(0.34) == 2  # before metadata fetch + per-paper ingest
