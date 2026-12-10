"""Tests for academic_paper.db module."""

import json
import sqlite3

import pytest

from academic_paper.db import (
    _migrate_add_columns,
    arxiv_id_from_file_name,
    count_rows,
    get_chunks,
    get_connection,
    get_paper_by_hash,
    init_db,
    list_paper_ids_by_status,
    list_papers_filtered,
    save_chunks,
    save_paper,
    save_summary,
    search_fts,
    update_paper_status,
    upsert_job,
)
from academic_paper.jobs import Job


def test_migrate_add_columns_ignores_duplicate_column(temp_db):
    """Re-adding an existing column should be silently ignored (idempotent migration)."""
    conn = get_connection(temp_db)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")

    # Should not raise even though "name" already exists.
    _migrate_add_columns(cursor, "t", [("name", "TEXT")])
    conn.close()


def test_migrate_add_columns_reraises_real_errors(temp_db):
    """A genuine OperationalError (e.g. missing table) must not be swallowed."""
    conn = get_connection(temp_db)
    cursor = conn.cursor()

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        _migrate_add_columns(cursor, "nonexistent_table", [("col", "TEXT")])
    conn.close()


def test_init_db_creates_tables(temp_db):
    """Test that init_db creates all required tables."""
    init_db(temp_db)

    conn = get_connection(temp_db)
    cursor = conn.cursor()

    # Check papers table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='papers'")
    assert cursor.fetchone() is not None

    # Check chunks table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'")
    assert cursor.fetchone() is not None

    # Check summaries table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='summaries'")
    assert cursor.fetchone() is not None

    # Check chunks_fts virtual table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks_fts'")
    assert cursor.fetchone() is not None

    conn.close()


def test_save_paper_returns_id(temp_db):
    """Test that save_paper returns a valid paper_id."""
    init_db(temp_db)
    conn = get_connection(temp_db)

    paper_id = save_paper(
        conn,
        file_name="test.pdf",
        file_hash="abc123",
        title="Test Paper",
        authors=["Author 1", "Author 2"],
        year=2023,
        pages=10,
    )

    assert isinstance(paper_id, int)
    assert paper_id > 0

    # Verify paper was saved
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM papers WHERE id = ?", (paper_id,))
    row = cursor.fetchone()
    assert row is not None
    assert row["file_name"] == "test.pdf"
    assert row["title"] == "Test Paper"
    assert row["status"] == "pending"

    # Verify authors were serialized correctly
    authors = json.loads(row["authors"])
    assert authors == ["Author 1", "Author 2"]

    conn.close()


def test_save_chunks_and_get_chunks(temp_db):
    """Test saving and retrieving chunks."""
    init_db(temp_db)
    conn = get_connection(temp_db)

    # Create a paper
    paper_id = save_paper(
        conn,
        file_name="test.pdf",
        file_hash="abc123",
        title="Test Paper",
    )

    # Create chunks
    chunks = [
        {
            "text": "This is the first chunk",
            "page_start": 1,
            "page_end": 1,
            "chunk_index": 0,
            "qdrant_id": "q-001",
            "token_count": 5,
        },
        {
            "text": "This is the second chunk",
            "page_start": 2,
            "page_end": 2,
            "chunk_index": 1,
            "qdrant_id": "q-002",
            "token_count": 5,
        },
    ]

    # Save chunks
    save_chunks(conn, paper_id, chunks)

    # Retrieve chunks
    retrieved_chunks = get_chunks(conn, paper_id)

    assert len(retrieved_chunks) == 2
    assert retrieved_chunks[0]["text"] == "This is the first chunk"
    assert retrieved_chunks[0]["qdrant_id"] == "q-001"
    assert retrieved_chunks[1]["text"] == "This is the second chunk"
    assert retrieved_chunks[1]["chunk_index"] == 1

    conn.close()


def test_search_fts(temp_db):
    """Test FTS5 search functionality."""
    init_db(temp_db)
    conn = get_connection(temp_db)

    # Create a paper
    paper_id = save_paper(
        conn,
        file_name="test.pdf",
        file_hash="abc123",
        title="Machine Learning Paper",
    )
    update_paper_status(conn, paper_id, "indexed")

    # Create chunks with searchable content
    chunks = [
        {
            "text": "Machine learning is a subset of artificial intelligence",
            "page_start": 1,
            "page_end": 1,
            "chunk_index": 0,
            "qdrant_id": "q-001",
            "token_count": 10,
        },
        {
            "text": "Deep learning uses neural networks",
            "page_start": 2,
            "page_end": 2,
            "chunk_index": 1,
            "qdrant_id": "q-002",
            "token_count": 6,
        },
        {
            "text": "Supervised learning requires labeled data",
            "page_start": 3,
            "page_end": 3,
            "chunk_index": 2,
            "qdrant_id": "q-003",
            "token_count": 6,
        },
    ]

    # Save chunks
    save_chunks(conn, paper_id, chunks)

    # Search for "machine learning"
    results = search_fts(conn, "machine learning", limit=10)

    assert len(results) > 0
    # The first result should contain the search terms
    assert any("machine" in r["text"].lower() for r in results)

    # Search for "neural"
    results_neural = search_fts(conn, "neural", limit=10)
    assert len(results_neural) > 0
    assert any("neural" in r["text"].lower() for r in results_neural)

    # Search with paper_id filter
    results_filtered = search_fts(conn, "learning", limit=10, paper_id=paper_id)
    assert len(results_filtered) > 0
    assert all(r["paper_id"] == paper_id for r in results_filtered)

    conn.close()


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        ("arxiv_2410.10071v1.pdf", "2410.10071"),
        ("arxiv_2005.11401v4.pdf", "2005.11401"),
        ("arxiv_2608.27417.pdf", "2608.27417"),
        ("2410.10071.pdf", None),
        ("regular-paper.pdf", None),
        ("arxiv_notanid.pdf", None),
    ],
)
def test_arxiv_id_from_file_name(file_name, expected):
    assert arxiv_id_from_file_name(file_name) == expected


def test_save_paper_derives_arxiv_id(temp_db):
    """save_paper fills arxiv_id from an arxiv_*.pdf file name (#163)."""
    init_db(temp_db)
    conn = get_connection(temp_db)

    arxiv_paper = save_paper(conn, file_name="arxiv_2005.11401v4.pdf", file_hash="h-arxiv")
    other_paper = save_paper(conn, file_name="uploaded.pdf", file_hash="h-other")

    rows = dict(conn.execute("SELECT id, arxiv_id FROM papers").fetchall())
    assert rows[arxiv_paper] == "2005.11401"
    assert rows[other_paper] is None
    conn.close()


def test_init_db_backfills_arxiv_id(temp_db):
    """Re-running init_db backfills arxiv_id for legacy rows (#163)."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    conn.execute(
        "INSERT INTO papers (file_name, file_hash, ingested_at, status, source) "
        "VALUES ('arxiv_2410.10071v1.pdf', 'h-legacy', '2026-01-01T00:00:00', 'indexed', 'arxiv')"
    )
    conn.execute("UPDATE papers SET arxiv_id = NULL")
    conn.commit()
    conn.close()

    init_db(temp_db)

    conn = get_connection(temp_db)
    row = conn.execute("SELECT arxiv_id FROM papers WHERE file_hash = 'h-legacy'").fetchone()
    assert row[0] == "2410.10071"
    conn.close()


def _jobs_columns(db_path):
    conn = get_connection(db_path)
    try:
        return {r[1]: r for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    finally:
        conn.close()


def test_init_db_migrates_legacy_jobs_table_without_kind(tmp_path):
    """A pre-kind jobs table gains kind (NOT NULL DEFAULT '') and result (#476)."""
    temp_db = str(tmp_path / "legacy.db")
    conn = get_connection(temp_db)
    conn.execute(
        "CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending', "
        "total INTEGER NOT NULL DEFAULT 0, processed INTEGER NOT NULL DEFAULT 0, "
        "failed INTEGER NOT NULL DEFAULT 0, errors TEXT NOT NULL DEFAULT '[]', "
        "started_at REAL NOT NULL, finished_at REAL)"
    )
    conn.execute("INSERT INTO jobs (id, started_at) VALUES ('old', 1.0)")
    conn.commit()
    conn.close()

    init_db(temp_db)

    cols = _jobs_columns(temp_db)
    assert "kind" in cols and "result" in cols
    conn = get_connection(temp_db)
    assert conn.execute("SELECT kind FROM jobs WHERE id='old'").fetchone()[0] == ""
    conn.close()


def test_init_db_keeps_existing_jobs_kind_column_idempotent(temp_db):
    """init_db twice on a DB that already has kind must not fail or duplicate (#476)."""
    init_db(temp_db)
    init_db(temp_db)
    assert {"kind", "result"} <= set(_jobs_columns(temp_db))


# --- #309: failed writes must not leave an open transaction -----------------


def _chunk(idx: int, qdrant_id: str) -> dict:
    return {
        "chunk_index": idx,
        "page_start": 1,
        "page_end": 1,
        "text": f"text {idx}",
        "token_count": 2,
        "qdrant_id": qdrant_id,
    }


def _fail_save_chunks(conn):
    pid = save_paper(conn, "a.pdf", "hash-a")
    with pytest.raises(sqlite3.IntegrityError):
        # Second chunk violates UNIQUE(qdrant_id) after the first was inserted.
        save_chunks(conn, pid, [_chunk(0, "same"), _chunk(1, "same")])
    return pid


def _fail_save_paper(conn):
    save_paper(conn, "a.pdf", "dup-hash")
    with pytest.raises(sqlite3.IntegrityError):
        save_paper(conn, "b.pdf", "dup-hash")


def _fail_save_summary(conn):
    with pytest.raises(sqlite3.IntegrityError):
        save_summary(conn, 9999, "m", {"objective": "x"})  # FK violation


def _fail_upsert_job(conn):
    with pytest.raises(sqlite3.IntegrityError):
        upsert_job(conn, Job(id="j1", status=None, started_at=0.0))  # status NOT NULL


@pytest.mark.parametrize("fail", [_fail_save_chunks, _fail_save_paper, _fail_save_summary, _fail_upsert_job])
def test_failed_write_rolls_back_open_transaction(temp_db, fail):
    conn = get_connection(temp_db)
    try:
        fail(conn)
        assert not conn.in_transaction
    finally:
        conn.close()


def test_failed_save_chunks_leaves_no_partial_rows(temp_db):
    conn = get_connection(temp_db)
    try:
        pid = _fail_save_chunks(conn)
        assert get_chunks(conn, pid) == []
    finally:
        conn.close()


def test_failed_write_does_not_hold_write_lock_for_other_connections(temp_db):
    """A failed save_* followed by list_papers_filtered must not pin the write lock."""
    conn = get_connection(temp_db)
    other = get_connection(temp_db)
    other.execute("PRAGMA busy_timeout = 100")
    try:
        _fail_save_chunks(conn)
        list_papers_filtered(conn)
        # Would raise "database is locked" if conn kept its failed transaction.
        save_paper(other, "c.pdf", "hash-c")
    finally:
        conn.close()
        other.close()


def test_list_papers_filtered_inside_transaction_warns_and_keeps_it(temp_db, caplog):
    """Inside a caller-managed transaction: one warning, and the caller's work is not rolled back."""
    conn = get_connection(temp_db)
    other = get_connection(temp_db)
    try:
        save_paper(conn, "a.pdf", "hash-a")  # committed
        conn.execute("INSERT INTO papers (file_name, file_hash, ingested_at) VALUES ('b.pdf', 'hash-b', 'now')")
        assert conn.in_transaction

        with caplog.at_level("WARNING", logger="academic_paper.db"):
            total, papers = list_papers_filtered(conn)

        warnings = [r for r in caplog.records if "called inside an existing transaction" in r.getMessage()]
        assert len(warnings) == 1
        assert warnings[0].levelname == "WARNING"
        # The caller's transaction survives and still sees its own uncommitted row.
        assert conn.in_transaction
        assert total == 2
        assert {p["file_name"] for p in papers} == {"a.pdf", "b.pdf"}
        assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 2
        # Not visible to others until the caller commits, and then it persists.
        assert other.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
        conn.commit()
        assert other.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 2
    finally:
        conn.close()
        other.close()


def test_list_papers_filtered_inside_explicit_begin_keeps_it(temp_db, caplog):
    """An explicit BEGIN held by the caller is likewise left open."""
    conn = get_connection(temp_db)
    try:
        conn.execute("BEGIN")
        with caplog.at_level("WARNING", logger="academic_paper.db"):
            list_papers_filtered(conn)
        assert "called inside an existing transaction" in caplog.text
        assert conn.in_transaction
    finally:
        conn.close()


def test_list_papers_filtered_outside_transaction_leaves_none_open(temp_db, caplog):
    conn = get_connection(temp_db)
    try:
        save_paper(conn, "a.pdf", "hash-a")
        assert not conn.in_transaction
        with caplog.at_level("WARNING", logger="academic_paper.db"):
            total, papers = list_papers_filtered(conn)
        assert total == 1 and len(papers) == 1
        assert "called inside an existing transaction" not in caplog.text
        assert not [r for r in caplog.records if r.levelname == "WARNING"]
        assert not conn.in_transaction
    finally:
        conn.close()


# --- summaries columns derived from PaperSummary (#530) ---


def test_summaries_ddl_matches_paper_summary_fields(temp_db):
    """DDL is hand-written; fail loudly if it drifts from PaperSummary.model_fields."""
    from academic_paper.db import SUMMARY_COLUMNS

    init_db(temp_db)
    conn = get_connection(temp_db)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(summaries)")}
    conn.close()
    assert set(SUMMARY_COLUMNS) <= cols
    assert cols == set(SUMMARY_COLUMNS) | {"id", "paper_id", "model"}


def test_save_summary_roundtrip_get_and_list(temp_db):
    from academic_paper.db import get_summary, list_summaries, save_summary

    init_db(temp_db)
    conn = get_connection(temp_db)
    paper_id = save_paper(conn, "a.pdf", "hash-a", title="T")
    s1 = {"objective": "o", "method": "m", "results": "r", "limitations": "l", "keywords": ["k1", "k2"]}
    save_summary(conn, paper_id, "mdl", s1)

    got = get_summary(conn, paper_id)
    assert got["model"] == "mdl"
    assert (got["objective"], got["method"], got["results"], got["limitations"]) == ("o", "m", "r", "l")
    assert got["keywords"] == ["k1", "k2"]
    assert got["raw_json"] == s1

    total, items = list_summaries(conn)
    assert total == 1
    assert items[0]["objective"] == "o" and items[0]["keywords"] == ["k1", "k2"]
    assert items[0]["title"] == "T"

    # upsert overwrites; missing fields default to ""
    save_summary(conn, paper_id, "mdl2", {"objective": "new"})
    got = get_summary(conn, paper_id)
    assert got["model"] == "mdl2" and got["objective"] == "new" and got["method"] == ""
    assert got["keywords"] is not None
    conn.close()


def _corrupt(conn, table, column, key_col, key, junk="{not-json-SECRET"):
    conn.execute(f"UPDATE {table} SET {column} = ? WHERE {key_col} = ?", (junk, key))  # noqa: S608
    conn.commit()


def test_list_papers_survives_corrupt_authors_json(temp_db, caplog):
    """#931: one row with broken authors JSON must not fail the whole listing."""
    from academic_paper.db import get_all_papers_for_scoring, get_paper

    conn = get_connection(temp_db)
    good = save_paper(conn, "a.pdf", "ha", authors=["Alice"], categories=["cs.AI"])
    bad = save_paper(conn, "b.pdf", "hb", authors=["Bob"], categories=["cs.LG"])
    _corrupt(conn, "papers", "authors", "id", bad)
    _corrupt(conn, "papers", "categories", "id", bad)

    with caplog.at_level("WARNING", logger="academic_paper.db"):
        total, papers = list_papers_filtered(conn)
        by_id = {p["id"]: p for p in papers}
        assert total == 2
        assert by_id[good]["authors"] == ["Alice"] and by_id[good]["categories"] == ["cs.AI"]
        assert by_id[bad]["authors"] is None and by_id[bad]["categories"] is None

        assert get_paper(conn, bad)["authors"] is None
        scoring = {p["id"]: p for p in get_all_papers_for_scoring(conn)}
        assert scoring[good]["categories"] == ["cs.AI"] and scoring[bad]["categories"] is None

    # the log names the column and row id but never the corrupt value
    assert "authors" in caplog.text and str(bad) in caplog.text
    assert "SECRET" not in caplog.text
    conn.close()


def test_summaries_survive_corrupt_json_columns(temp_db):
    from academic_paper.db import get_summary, list_summaries, save_summary

    conn = get_connection(temp_db)
    good = save_paper(conn, "a.pdf", "ha", authors=["Alice"])
    bad = save_paper(conn, "b.pdf", "hb", authors=["Bob"])
    for pid in (good, bad):
        save_summary(conn, pid, "m", {"objective": "o", "keywords": ["k"]})
    _corrupt(conn, "summaries", "keywords", "paper_id", bad)
    _corrupt(conn, "summaries", "raw_json", "paper_id", bad)
    _corrupt(conn, "papers", "authors", "id", bad)

    got = get_summary(conn, bad)
    assert got["keywords"] == [] and got["raw_json"] is None and got["objective"] == "o"
    assert get_summary(conn, good)["keywords"] == ["k"]

    total, items = list_summaries(conn)
    by_id = {i["paper_id"]: i for i in items}
    assert total == 2
    assert by_id[good]["keywords"] == ["k"] and by_id[good]["authors"] == ["Alice"]
    assert by_id[bad]["keywords"] == [] and by_id[bad]["authors"] is None
    conn.close()


def test_load_all_jobs_survives_corrupt_json_columns(temp_db, caplog):
    from academic_paper.db import load_all_jobs, load_job

    conn = get_connection(temp_db)
    upsert_job(conn, Job(id="good", status="done", errors=["e1"], result={"k": 1}))
    upsert_job(conn, Job(id="bad", status="done", errors=["e"], result={"k": 1}))
    _corrupt(conn, "jobs", "errors", "id", "bad")
    _corrupt(conn, "jobs", "result", "id", "bad")

    with caplog.at_level("WARNING", logger="academic_paper.db"):
        rows = {r["id"]: r for r in load_all_jobs(conn)}
        assert load_job(conn, "bad")["errors"] == []
    assert rows["good"]["errors"] == ["e1"] and rows["good"]["result"] == {"k": 1}
    assert rows["bad"]["errors"] == [] and rows["bad"]["result"] is None
    assert "SECRET" not in caplog.text
    conn.close()


def test_list_paper_ids_by_status(temp_db):
    conn = get_connection(temp_db)
    a = save_paper(conn, "a.pdf", "ha")
    b = save_paper(conn, "b.pdf", "hb")
    conn.execute("UPDATE papers SET status = 'indexed' WHERE id = ?", (b,))
    conn.commit()
    assert list_paper_ids_by_status(conn, "pending") == [a]
    assert list_paper_ids_by_status(conn, "indexed") == [b]
    assert list_paper_ids_by_status(conn, "failed") == []


def test_get_paper_by_hash(temp_db):
    conn = get_connection(temp_db)
    pid = save_paper(conn, "a.pdf", "ha")
    assert get_paper_by_hash(conn, "ha") == {"id": pid, "status": "pending"}
    assert get_paper_by_hash(conn, "missing") is None


def test_count_rows(temp_db):
    conn = get_connection(temp_db)
    assert count_rows(conn) == {"papers": 0, "chunks": 0}
    pid = save_paper(conn, "a.pdf", "ha")
    save_chunks(
        conn,
        pid,
        [{"chunk_index": 0, "page_start": 1, "page_end": 1, "text": "x", "token_count": 1, "qdrant_id": "q0"}],
    )
    assert count_rows(conn) == {"papers": 1, "chunks": 1}


# --- migrations decide from PRAGMA table_info, not from error text (#679) -------------


def test_migrate_add_columns_never_alters_when_columns_exist():
    """Present columns are skipped up front; the 'duplicate column' message is no longer relied on."""

    class FakeCursor:
        def __init__(self):
            self.alters = []

        def execute(self, sql):
            if sql.startswith("PRAGMA table_info"):
                return [(0, "id"), (1, "name")]  # (cid, name, ...) rows
            self.alters.append(sql)
            raise AssertionError("ALTER must not run for an existing column")

    cur = FakeCursor()
    _migrate_add_columns(cur, "t", [("name", "TEXT")])
    assert cur.alters == []


def test_migrate_add_columns_adds_only_the_missing_ones(temp_db):
    conn = get_connection(temp_db)
    conn.execute("CREATE TABLE t2 (id INTEGER PRIMARY KEY, a TEXT)")
    _migrate_add_columns(conn.cursor(), "t2", [("a", "TEXT"), ("b", "TEXT"), ("c", "TEXT DEFAULT 'x'")])
    cols = [r[1] for r in conn.execute("PRAGMA table_info(t2)")]
    conn.close()
    assert cols == ["id", "a", "b", "c"]


def test_init_db_upgrades_legacy_papers_table_and_keeps_rows(tmp_path):
    """A papers table from before the metadata columns gains them without losing data; reruns are no-ops."""
    path = str(tmp_path / "legacy_papers.db")
    conn = get_connection(path)
    conn.execute(
        "CREATE TABLE papers (id INTEGER PRIMARY KEY AUTOINCREMENT, file_name TEXT NOT NULL, "
        "file_hash TEXT NOT NULL UNIQUE, status TEXT NOT NULL DEFAULT 'pending')"
    )
    conn.execute("INSERT INTO papers (file_name, file_hash) VALUES ('old.pdf', 'h-old')")
    conn.commit()
    conn.close()

    init_db(path)
    init_db(path)  # idempotent

    conn = get_connection(path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(papers)")}
    row = conn.execute("SELECT file_name, categories, published_date FROM papers WHERE file_hash='h-old'").fetchone()
    conn.close()
    assert {"categories", "published_date"} <= cols
    assert (row["file_name"], row["categories"], row["published_date"]) == ("old.pdf", None, None)


def test_commit_false_defers_chunks_and_status_until_caller_commits(temp_db):
    """commit=False writes stay invisible to other connections until the caller commits (#927)."""
    from academic_paper.db import db_connection, get_paper, save_chunks, save_paper, update_paper_status

    chunk = {"text": "t", "chunk_index": 0, "page_start": 1, "page_end": 1, "token_count": 1, "qdrant_id": "q"}
    with db_connection(temp_db) as writer, db_connection(temp_db) as reader:
        paper_id = save_paper(writer, "a.pdf", "h-defer", title="A")
        save_chunks(writer, paper_id, [chunk], commit=False)
        update_paper_status(writer, paper_id, "indexed", commit=False)
        assert reader.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert get_paper(reader, paper_id)["status"] != "indexed"
        writer.commit()
        assert reader.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
        assert get_paper(reader, paper_id)["status"] == "indexed"
