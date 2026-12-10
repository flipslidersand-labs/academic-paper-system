"""openalex_collect.main --dry-run lists papers but never ingests or writes a summary (#939)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import openalex_collect  # noqa: E402

PAPERS = [
    {
        "id": "https://openalex.org/W1111111111",
        "title": "Paper with arXiv ID",
        "publication_date": "2025-03-01",
        "ids": {"arxiv": "https://arxiv.org/abs/2503.01234"},
        "_pdf_url": "https://arxiv.org/pdf/2503.01234.pdf",
    },
    {
        "id": "https://openalex.org/W2222222222",
        "title": "Paper without arXiv ID",
        "publication_date": "2025-04-15",
        "open_access": {"oa_url": "https://example.org/a.pdf"},
        "_pdf_url": "https://example.org/a.pdf",
    },
]


@pytest.fixture
def calls(monkeypatch):
    """Stub fetch_papers / run_collect; record run_collect calls."""
    recorded: list[tuple] = []
    monkeypatch.setattr(openalex_collect, "fetch_papers", lambda **kwargs: (list(PAPERS), None))
    monkeypatch.setattr(openalex_collect, "run_collect", lambda *args, **kwargs: recorded.append((args, kwargs)))
    return recorded


def test_main_dry_run_lists_papers_without_ingesting(calls, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["openalex_collect.py", "--dry-run"])

    openalex_collect.main()

    assert calls == []
    out = capsys.readouterr().out
    assert "2025-03-01  arXiv:2503.01234  Paper with arXiv ID" in out
    # no arXiv ID -> the tail of the work ID is the label
    assert "2025-04-15  W2222222222  Paper without arXiv ID" in out


def test_main_dry_run_does_not_write_summary(calls, monkeypatch, tmp_path):
    summary = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["openalex_collect.py", "--dry-run", "--summary-file", str(summary)])

    openalex_collect.main()

    assert calls == []
    assert not summary.exists()


def test_main_without_dry_run_calls_run_collect(calls, monkeypatch, tmp_path):
    """Control: the stubs are effective, so the dry-run assertions above are meaningful."""
    summary = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["openalex_collect.py", "--summary-file", str(summary)])

    openalex_collect.main()

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[1] == PAPERS
    assert args[3] == str(summary)
