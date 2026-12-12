"""scripts/semantic_scholar_collect.py の main() 引数処理と日付片側既定値のテスト (#940)。

main() は fetch_papers / run_collect を差し替えて呼ぶ。ネットワーク・API・実 data には触れない。
"""

from urllib.parse import parse_qs

import httpx
import pytest
import respx
import semantic_scholar_collect


@pytest.fixture
def captured(monkeypatch):
    """fetch_papers / run_collect を差し替え、fetch_papers に渡された kwargs を記録する。"""
    calls: dict = {}

    def fake_fetch(**kwargs):
        calls.update(kwargs)
        return [], None

    monkeypatch.setattr(semantic_scholar_collect, "fetch_papers", fake_fetch)
    monkeypatch.setattr(semantic_scholar_collect, "run_collect", lambda *a, **k: None)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    return calls


def _run_main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["semantic_scholar_collect.py", *argv])
    semantic_scholar_collect.main()


def test_main_topics_joined_into_query_with_warning(monkeypatch, captured, capsys):
    _run_main(monkeypatch, "--topics", "RAG", "nugget", "retrieval", "--query", "ignored")

    assert captured["query"] == "RAG nugget retrieval"
    assert "WARNING: --topics is deprecated" in capsys.readouterr().err


def test_main_query_without_topics_has_no_warning(monkeypatch, captured, capsys):
    _run_main(monkeypatch, "--query", "jailbreak")

    assert captured["query"] == "jailbreak"
    assert "deprecated" not in capsys.readouterr().err


def test_main_api_key_from_env_when_flag_absent(monkeypatch, captured, capsys):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "env-key")  # gitleaks:allow (test dummy)

    _run_main(monkeypatch)

    assert captured["api_key"] == "env-key"
    assert "[s2] using API key" in capsys.readouterr().out


def test_main_api_key_flag_takes_precedence_over_env(monkeypatch, captured):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "env-key")  # gitleaks:allow (test dummy)

    _run_main(monkeypatch, "--api-key", "flag-key")  # gitleaks:allow (test dummy)

    assert captured["api_key"] == "flag-key"


def test_main_no_api_key_anywhere_is_empty(monkeypatch, captured, capsys):
    _run_main(monkeypatch)

    assert captured["api_key"] == ""
    assert "using API key" not in capsys.readouterr().out


def _s2_date_param(**kwargs) -> str | None:
    """fetch_papers を実際に呼び、送信された publicationDateOrYear クエリ値を返す(無ければ None)。"""
    with respx.mock:
        route = respx.get(semantic_scholar_collect.S2_API).mock(
            return_value=httpx.Response(200, json={"data": [], "total": 0})
        )
        semantic_scholar_collect.fetch_papers("rag", **kwargs)
        query = parse_qs(route.calls[0].request.url.query.decode())
    values = query.get("publicationDateOrYear")
    return values[0] if values else None


def test_fetch_papers_one_sided_publication_date_defaults():
    assert _s2_date_param(from_date="2025-01-01") == "2025-01-01:2099-12-31"
    assert _s2_date_param(until_date="2025-12-31") == "2000-01-01:2025-12-31"


def test_fetch_papers_both_dates_and_no_dates():
    assert _s2_date_param(from_date="2025-01-01", until_date="2025-12-31") == "2025-01-01:2025-12-31"
    assert _s2_date_param() is None
