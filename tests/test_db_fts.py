"""FTS5 keyword search tests for academic_paper.db module."""

import pytest

from academic_paper.db import (
    escape_fts5_query,
    get_connection,
    init_db,
    save_chunks,
    save_paper,
    search_fts,
    update_paper_status,
)


def test_fts_search_returns_results(temp_db):
    """Test that FTS5 search returns results when query matches."""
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
            "text": "Machine learning is a field of artificial intelligence",
            "page_start": 1,
            "page_end": 1,
            "chunk_index": 0,
            "qdrant_id": "q-001",
            "token_count": 10,
        },
        {
            "text": "Deep learning involves neural networks",
            "page_start": 2,
            "page_end": 2,
            "chunk_index": 1,
            "qdrant_id": "q-002",
            "token_count": 6,
        },
    ]

    # Save chunks
    save_chunks(conn, paper_id, chunks)

    # Search for "machine"
    results = search_fts(conn, "machine", limit=10)

    assert len(results) > 0
    assert "chunk_id" in results[0]
    assert "paper_id" in results[0]
    assert "text" in results[0]
    assert "rank" in results[0]
    assert any("machine" in r["text"].lower() for r in results)
    # #508: chunk_index / page_start come straight from the JOINed chunks row
    ml = next(r for r in results if "machine" in r["text"].lower())
    assert ml["chunk_index"] == 0
    assert ml["page_start"] == 1

    conn.close()


def test_fts_search_with_paper_id_filter(temp_db):
    """Test that FTS5 search correctly filters by paper_id."""
    init_db(temp_db)
    conn = get_connection(temp_db)

    # Create two papers
    paper_id_1 = save_paper(
        conn,
        file_name="paper1.pdf",
        file_hash="hash1",
        title="Machine Learning Paper",
    )
    update_paper_status(conn, paper_id_1, "indexed")

    paper_id_2 = save_paper(
        conn,
        file_name="paper2.pdf",
        file_hash="hash2",
        title="Deep Learning Paper",
    )
    update_paper_status(conn, paper_id_2, "indexed")

    # Create chunks for paper 1
    chunks_1 = [
        {
            "text": "Machine learning is about training algorithms",
            "page_start": 1,
            "page_end": 1,
            "chunk_index": 0,
            "qdrant_id": "q-001",
            "token_count": 7,
        },
    ]

    # Create chunks for paper 2
    chunks_2 = [
        {
            "text": "Deep learning uses multiple layers",
            "page_start": 1,
            "page_end": 1,
            "chunk_index": 0,
            "qdrant_id": "q-002",
            "token_count": 6,
        },
        {
            "text": "Machine learning and deep learning are related",
            "page_start": 2,
            "page_end": 2,
            "chunk_index": 1,
            "qdrant_id": "q-003",
            "token_count": 8,
        },
    ]

    # Save chunks
    save_chunks(conn, paper_id_1, chunks_1)
    save_chunks(conn, paper_id_2, chunks_2)

    # Search for "machine" in both papers
    results_all = search_fts(conn, "machine", limit=10)
    assert len(results_all) >= 2

    # Search for "machine" in paper 1 only
    results_filtered = search_fts(conn, "machine", limit=10, paper_id=paper_id_1)
    assert len(results_filtered) > 0
    assert all(r["paper_id"] == paper_id_1 for r in results_filtered)

    # Search for "machine" in paper 2 only
    results_filtered_2 = search_fts(conn, "machine", limit=10, paper_id=paper_id_2)
    assert len(results_filtered_2) > 0
    assert all(r["paper_id"] == paper_id_2 for r in results_filtered_2)

    conn.close()


def test_fts_search_no_match(temp_db):
    """Test that FTS5 search returns empty list when query doesn't match."""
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

    # Create chunks with specific content
    chunks = [
        {
            "text": "This chunk talks about computer science",
            "page_start": 1,
            "page_end": 1,
            "chunk_index": 0,
            "qdrant_id": "q-001",
            "token_count": 7,
        },
    ]

    # Save chunks
    save_chunks(conn, paper_id, chunks)

    # Search for something that doesn't exist
    results = search_fts(conn, "nonexistentword12345", limit=10)

    assert len(results) == 0
    assert isinstance(results, list)

    conn.close()


def test_escape_fts5_query_quotes_tokens():
    """Each token is wrapped as an FTS5 string literal; internal quotes doubled."""
    assert escape_fts5_query("machine learning") == '"machine" "learning"'
    assert escape_fts5_query('say "hi"') == '"say" """hi"""'
    assert escape_fts5_query("   ") == '""'


@pytest.mark.parametrize(
    "bad_query",
    [
        'unbalanced "quote',
        "NEAR(term",
        "text:column",
        "*leadingstar",
        "a AND b OR c",
        "foo^bar (baz",
    ],
)
def test_fts_search_handles_special_chars_without_error(temp_db, bad_query):
    """FTS5-special input must not raise a syntax error; it is treated literally."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    paper_id = save_paper(conn, file_name="t.pdf", file_hash="h-special", title="T")
    update_paper_status(conn, paper_id, "indexed")
    save_chunks(
        conn,
        paper_id,
        [
            {
                "text": "ordinary machine learning content",
                "page_start": 1,
                "page_end": 1,
                "chunk_index": 0,
                "qdrant_id": "q-sp-0",
                "token_count": 4,
            }
        ],
    )

    # Must not raise sqlite3.OperationalError (fts5 syntax error)
    results = search_fts(conn, bad_query, limit=10)
    assert isinstance(results, list)
    conn.close()


def test_fts_operator_injection_is_neutralized(temp_db):
    """'a OR b' is matched as literal tokens, not an FTS OR, so a doc with only 'b' misses."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    paper_id = save_paper(conn, file_name="t.pdf", file_hash="h-or", title="T")
    update_paper_status(conn, paper_id, "indexed")
    save_chunks(
        conn,
        paper_id,
        [
            {
                "text": "alpha content only",
                "page_start": 1,
                "page_end": 1,
                "chunk_index": 0,
                "qdrant_id": "q-or-0",
                "token_count": 3,
            }
        ],
    )

    # As a real FTS OR this would match (doc has 'alpha'); escaped it needs BOTH literals.
    results = search_fts(conn, "alpha OR zzzmissing", limit=10)
    assert results == []
    conn.close()


def _save_indexed_paper(conn, file_hash, texts):
    """Save an indexed paper with one chunk per text; return the paper id."""
    paper_id = save_paper(conn, file_name=f"{file_hash}.pdf", file_hash=file_hash, title="T")
    update_paper_status(conn, paper_id, "indexed")
    save_chunks(
        conn,
        paper_id,
        [
            {
                "text": text,
                "page_start": 1,
                "page_end": 1,
                "chunk_index": index,
                "qdrant_id": f"q-{file_hash}-{index}",
                "token_count": len(text.split()),
            }
            for index, text in enumerate(texts)
        ],
    )
    return paper_id


@pytest.mark.parametrize(
    ("nul_query", "spaced_query"),
    [
        ("alpha\x00beta", "alpha beta"),
        ("alpha\x00", "alpha"),
        ("alpha\x00\x00beta", "alpha beta"),
    ],
)
def test_escape_fts5_query_treats_nul_as_token_separator(nul_query, spaced_query):
    """NUL separates tokens exactly like whitespace does (it is not dropped or kept)."""
    assert escape_fts5_query(nul_query) == escape_fts5_query(spaced_query)


def test_escape_fts5_query_output_has_no_nul():
    """The MATCH expression never carries a NUL, wherever it sits in the input."""
    assert "\x00" not in escape_fts5_query('\x00say\x00"hi"\x00')


def test_escape_fts5_query_nul_only_is_blank():
    """A query made only of NUL is blank input: the match-nothing literal."""
    assert escape_fts5_query("\x00") == '""'


def test_escape_fts5_query_keeps_other_control_chars_in_token():
    """Only NUL becomes a separator: other non-whitespace control chars stay in the token."""
    assert escape_fts5_query("a\x01b") == '"a\x01b"'


@pytest.mark.parametrize("nul_query", ["machine\x00learning", "\x00", "machine\x00"])
def test_fts_search_handles_nul_without_error(temp_db, nul_query):
    """A NUL in the query must not raise: FTS5 reads the MATCH expression as a C string."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    _save_indexed_paper(conn, "h-nul-err", ["ordinary machine learning content"])

    # Must not raise sqlite3.OperationalError (unterminated string)
    results = search_fts(conn, nul_query, limit=10)
    assert isinstance(results, list)
    conn.close()


def test_fts_search_nul_only_query_returns_empty(temp_db):
    """A NUL-only query matches nothing, like a blank query."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    _save_indexed_paper(conn, "h-nul-only", ["ordinary machine learning content"])

    assert search_fts(conn, "\x00", limit=10) == []
    conn.close()


def test_fts_search_nul_joined_terms_match_like_space_joined(temp_db):
    """Two terms joined by NUL are ANDed: same hits as the space-joined query."""
    init_db(temp_db)
    conn = get_connection(temp_db)
    both = "retrieval quality depends on the neural encoder"
    _save_indexed_paper(conn, "h-nul-and", [both, "neural networks only", "retrieval pipelines only"])

    nul_hits = search_fts(conn, "neural\x00retrieval", limit=10)
    spaced_hits = search_fts(conn, "neural retrieval", limit=10)

    # The two terms are neither adjacent nor in query order in the matching chunk,
    # so only an AND of two separate terms (not one phrase) can hit it.
    assert [r["text"] for r in nul_hits] == [both]
    assert [r["chunk_id"] for r in nul_hits] == [r["chunk_id"] for r in spaced_hits]
    conn.close()
