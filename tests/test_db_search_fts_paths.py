"""search_fts: paper_id-filtered and unfiltered paths return the same shape (#745)."""

from academic_paper.db import (
    get_connection,
    init_db,
    save_chunks,
    save_paper,
    search_fts,
    update_paper_status,
)


def test_search_fts_both_paths_return_same_columns_and_filter(temp_db):
    init_db(temp_db)
    conn = get_connection(temp_db)
    paper_a = save_paper(conn, file_name="a.pdf", file_hash="hash-a", title="A")
    paper_b = save_paper(conn, file_name="b.pdf", file_hash="hash-b", title="B")
    update_paper_status(conn, paper_a, "indexed")
    update_paper_status(conn, paper_b, "indexed")
    base = {"page_start": 1, "page_end": 1, "token_count": 5}
    save_chunks(conn, paper_a, [{**base, "text": "machine learning alpha", "chunk_index": 0, "qdrant_id": "qa-0"}])
    save_chunks(conn, paper_b, [{**base, "text": "machine learning beta", "chunk_index": 0, "qdrant_id": "qb-0"}])

    unfiltered = search_fts(conn, "machine", limit=10)
    filtered = search_fts(conn, "machine", limit=10, paper_id=paper_b)

    expected_keys = {"chunk_id", "paper_id", "chunk_index", "page_start", "text", "rank"}
    assert len(unfiltered) == 2
    assert {tuple(sorted(r.keys())) for r in unfiltered} == {tuple(sorted(expected_keys))}
    assert len(filtered) == 1
    assert set(filtered[0].keys()) == expected_keys
    assert filtered[0]["paper_id"] == paper_b
    assert filtered[0]["text"] == "machine learning beta"


def _paper_with_chunk(conn, name, status, text="zebra crossing"):
    paper_id = save_paper(conn, file_name=f"{name}.pdf", file_hash=f"hash-{name}", title=name)
    update_paper_status(conn, paper_id, status)
    save_chunks(
        conn,
        paper_id,
        [{"page_start": 1, "page_end": 1, "token_count": 5, "text": text, "chunk_index": 0, "qdrant_id": f"q-{name}"}],
    )
    return paper_id


def test_search_fts_excludes_non_indexed_papers(temp_db):
    """failed / pending papers keep chunks (partial ingest) but must not surface in FTS (#926)."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    indexed = _paper_with_chunk(conn, "ok", "indexed")
    failed = _paper_with_chunk(conn, "ng", "failed")
    pending = _paper_with_chunk(conn, "wait", "pending")

    assert {r["paper_id"] for r in search_fts(conn, "zebra", limit=10)} == {indexed}
    assert [r["paper_id"] for r in search_fts(conn, "zebra", limit=10, paper_id=indexed)] == [indexed]
    assert search_fts(conn, "zebra", limit=10, paper_id=failed) == []
    assert search_fts(conn, "zebra", limit=10, paper_id=pending) == []


def test_search_fts_indexed_ranking_unchanged_by_non_indexed_papers(temp_db):
    """Hidden papers do not displace or reorder indexed hits (#926)."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    strong = _paper_with_chunk(conn, "strong", "indexed", "zebra zebra zebra stripes")
    weak = _paper_with_chunk(conn, "weak", "indexed", "zebra and many other unrelated words in this chunk of text")
    _paper_with_chunk(conn, "hidden", "failed", "zebra zebra zebra zebra zebra")

    hits = search_fts(conn, "zebra", limit=2)

    assert [h["paper_id"] for h in hits] == [strong, weak]
