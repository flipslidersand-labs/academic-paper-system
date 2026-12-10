"""author filter with non-ASCII names, across old and new storage formats (#933)."""

import json

from academic_paper.db import get_connection, list_papers_filtered, save_paper


def _stored_authors(conn, paper_id):
    return conn.execute("SELECT authors FROM papers WHERE id = ?", (paper_id,)).fetchone()[0]


def test_list_papers_author_filter_matches_non_ascii(temp_db):
    conn = get_connection(temp_db)
    save_paper(conn, "a.pdf", "h1", authors=["山田太郎", "Alice"])
    save_paper(conn, "b.pdf", "h2", authors=["Bob"])

    total, papers = list_papers_filtered(conn, author="山田")
    conn.close()

    assert total == 1
    assert [p["file_name"] for p in papers] == ["a.pdf"]
    assert papers[0]["authors"] == ["山田太郎", "Alice"]


def test_save_paper_stores_non_ascii_as_utf8(temp_db):
    conn = get_connection(temp_db)
    pid = save_paper(conn, "a.pdf", "h1", authors=["山田太郎"], categories=["情報"])
    stored_authors = _stored_authors(conn, pid)
    stored_categories = conn.execute("SELECT categories FROM papers WHERE id = ?", (pid,)).fetchone()[0]
    conn.close()

    assert stored_authors == '["山田太郎"]'
    assert stored_categories == '["情報"]'


def test_author_filter_matches_rows_stored_with_ascii_escapes(temp_db):
    """Rows written before the fix hold \\uXXXX escapes; they must still match."""
    conn = get_connection(temp_db)
    pid = save_paper(conn, "old.pdf", "h1", authors=["placeholder"])
    conn.execute("UPDATE papers SET authors = ? WHERE id = ?", (json.dumps(["山田太郎"]), pid))
    conn.commit()
    assert "\\u" in _stored_authors(conn, pid)  # confirm the legacy format really is stored
    save_paper(conn, "new.pdf", "h2", authors=["山田花子"])
    save_paper(conn, "other.pdf", "h3", authors=["鈴木一郎"])

    total, papers = list_papers_filtered(conn, author="山田")
    conn.close()

    assert total == 2
    assert {p["file_name"] for p in papers} == {"old.pdf", "new.pdf"}


def test_author_filter_non_ascii_treats_like_wildcards_literally(temp_db):
    conn = get_connection(temp_db)
    save_paper(conn, "a.pdf", "h1", authors=["山田太郎"])
    save_paper(conn, "b.pdf", "h2", authors=["山_太郎"])

    total_us, papers_us = list_papers_filtered(conn, author="山_太")
    total_pct, _ = list_papers_filtered(conn, author="山%郎")
    conn.close()

    assert total_us == 1
    assert papers_us[0]["file_name"] == "b.pdf"
    assert total_pct == 0


def test_author_filter_does_not_match_json_syntax(temp_db):
    """The query is matched against author names, not the JSON text around them."""
    conn = get_connection(temp_db)
    save_paper(conn, "a.pdf", "h1", authors=["Alice", "Bob"])

    total_quote, _ = list_papers_filtered(conn, author='"')
    total_bracket, _ = list_papers_filtered(conn, author="[")
    conn.close()

    assert total_quote == 0
    assert total_bracket == 0


def test_author_filter_skips_rows_without_authors(temp_db):
    conn = get_connection(temp_db)
    save_paper(conn, "none.pdf", "h1")
    save_paper(conn, "a.pdf", "h2", authors=["山田太郎"])

    total, papers = list_papers_filtered(conn, author="山田")
    conn.close()

    assert total == 1
    assert papers[0]["file_name"] == "a.pdf"
