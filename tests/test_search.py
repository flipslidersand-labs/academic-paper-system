"""Tests for GET /search endpoint."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from academic_paper.config import get_settings
from academic_paper.server import app


@pytest.fixture
def client(temp_db):
    """Create a test client with patched settings and mocked services."""
    with patch.object(get_settings(), "academic_db", temp_db):
        # Create mock instances for EmbedderClient and QdrantStore
        mock_embedder = MagicMock()
        mock_embedder.embed = AsyncMock(return_value=[[0.1] * 768])  # 768-dim vector
        mock_embedder.embed_single = AsyncMock(return_value=[0.2] * 768)  # Query embedding

        mock_qdrant = MagicMock()
        mock_qdrant.aupsert = AsyncMock(return_value=None)
        mock_qdrant.asearch = AsyncMock(return_value=[])
        mock_qdrant.adelete_by_paper_id = AsyncMock(return_value=None)
        mock_qdrant.aensure_collection = AsyncMock(return_value=None)

        # Patch and create client
        with (
            patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
            patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
        ):
            client = TestClient(app)
            # Manually set the mocked services since lifespan is patched
            client.app.state.embedder = mock_embedder
            client.app.state.vector_store = mock_qdrant
            yield client


def test_search_returns_results(client):
    """Test GET /search returns results list."""
    # Mock search results from Qdrant
    mock_search_results = [
        {
            "id": "qdrant-id-1",
            "score": 0.95,
            "payload": {
                "paper_id": 1,
                "chunk_index": 0,
                "text": "This is a test document about machine learning and AI systems.",
            },
        },
        {
            "id": "qdrant-id-2",
            "score": 0.85,
            "payload": {
                "paper_id": 1,
                "chunk_index": 1,
                "text": "Deep learning models require significant computational resources.",
            },
        },
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_search_results)

    # Mock database query for page_start
    with patch("academic_paper.services.search_service.db_connection") as mock_get_conn:
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        # Batch IN-clause query returns all page_start rows at once
        mock_cursor.execute.return_value.fetchall.return_value = [
            {"id": 11, "qdrant_id": "qdrant-id-1", "page_start": 1},
            {"id": 12, "qdrant_id": "qdrant-id-2", "page_start": 2},
        ]

        response = client.get("/search?q=machine learning&mode=vector")

        assert response.status_code == 200
        data = response.json()
        assert data["mode"] == "vector"
        assert data["query"] == "machine learning"
        assert len(data["results"]) == 2
        assert data["results"][0]["rank"] == 1
        assert data["results"][0]["score"] == 0.95
        assert data["results"][0]["paper_id"] == 1
        assert data["results"][0]["chunk_index"] == 0
        assert data["results"][0]["page_start"] == 1
        assert "machine learning and AI" in data["results"][0]["snippet"]


def test_search_vector_mode(client):
    """Test GET /search with vector mode calls embed_single."""
    # Mock search results from Qdrant
    mock_search_results = [
        {
            "id": "qdrant-id-1",
            "score": 0.95,
            "payload": {
                "paper_id": 1,
                "chunk_index": 0,
                "text": "This is a test document.",
            },
        }
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_search_results)

    with patch("academic_paper.services.search_service.db_connection") as mock_get_conn:
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn
        mock_cursor.fetchone.return_value = {"page_start": 1}

        response = client.get("/search?q=test&mode=vector")

        assert response.status_code == 200
        # Verify embed_single was called with search mode
        client.app.state.embedder.embed_single.assert_called_once_with("test", mode="search")
        data = response.json()
        assert data["mode"] == "vector"


def test_search_vector_mode_skips_orphan_payload_instead_of_500(client):
    """Points with incomplete payloads (partial ingest) must be skipped, not raise KeyError -> 500."""
    mock_search_results = [
        {"id": "orphan-no-payload", "score": 0.99, "payload": None},
        {"id": "orphan-no-paper-id", "score": 0.97, "payload": {"text": "dangling"}},
        {"id": "ok-missing-optional", "score": 0.95, "payload": {"paper_id": 1}},
        {
            "id": "ok-full",
            "score": 0.90,
            "payload": {"paper_id": 1, "chunk_index": 3, "text": "complete point"},
        },
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_search_results)

    with patch("academic_paper.services.search_service.db_connection") as mock_get_conn:
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn
        # Every point has a chunks row here; only the payload is incomplete.
        mock_cursor.execute.return_value.fetchall.return_value = [
            {"id": i, "qdrant_id": r["id"], "page_start": None} for i, r in enumerate(mock_search_results, start=1)
        ]

        response = client.get("/search?q=test&mode=vector")

        assert response.status_code == 200
        results = response.json()["results"]
        assert [r["rank"] for r in results] == [1, 2]
        assert results[0] == {
            "rank": 1,
            "score": 0.95,
            "paper_id": 1,
            "chunk_index": 0,
            "page_start": None,
            "snippet": "",
        }
        assert results[1]["chunk_index"] == 3
        assert results[1]["snippet"] == "complete point"


def test_search_with_paper_id_filter(client):
    """Test GET /search with paper_id filter."""
    # Mock search results from Qdrant
    mock_search_results = [
        {
            "id": "qdrant-id-1",
            "score": 0.95,
            "payload": {
                "paper_id": 1,
                "chunk_index": 0,
                "text": "This is a test document.",
            },
        }
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_search_results)

    with patch("academic_paper.services.search_service.db_connection") as mock_get_conn:
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn
        mock_cursor.fetchone.return_value = {"page_start": 1}

        response = client.get("/search?q=test&paper_id=1&limit=5&mode=vector")

        assert response.status_code == 200
        # Verify asearch was called with paper_id_filter (#149)
        client.app.state.vector_store.asearch.assert_called_once_with(
            query_vector=[0.2] * 768,
            limit=5,
            paper_id_filter=1,
        )


def test_search_hybrid_mode(client):
    """Test GET /search with hybrid mode calls both FTS and vector search."""
    # Mock FTS results
    mock_fts_results = [
        {
            "chunk_id": 1,
            "paper_id": 1,
            "text": "Machine learning basics",
            "rank": -5.0,
            "chunk_index": 0,
            "page_start": 1,
        },
        {"chunk_id": 2, "paper_id": 1, "text": "Neural networks", "rank": -3.0, "chunk_index": 1, "page_start": 2},
    ]

    # Mock vector results
    mock_vector_results = [
        {
            "id": "qdrant-id-2",
            "score": 0.95,
            "payload": {
                "paper_id": 1,
                "chunk_index": 1,
                "text": "Neural networks",
            },
        },
        {
            "id": "qdrant-id-3",
            "score": 0.80,
            "payload": {
                "paper_id": 1,
                "chunk_index": 2,
                "text": "Deep learning",
            },
        },
    ]

    # Mock vector store search
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_vector_results)

    with (
        patch("academic_paper.services.search_service.search_fts") as mock_search_fts,
        patch("academic_paper.services.search_service.db_connection") as mock_get_conn,
    ):
        mock_search_fts.return_value = mock_fts_results

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        # fetchall: qdrant_id -> chunk_id map, then page_start lookup for merged results
        mock_cursor.execute.return_value.fetchall.side_effect = [
            [{"id": 2, "qdrant_id": "qdrant-id-2"}, {"id": 3, "qdrant_id": "qdrant-id-3"}],
            [{"id": 1, "page_start": 1}, {"id": 2, "page_start": 2}, {"id": 3, "page_start": 3}],
        ]

        response = client.get("/search?q=machine learning&mode=hybrid")

        assert response.status_code == 200
        data = response.json()
        assert data["mode"] == "hybrid"
        assert data["query"] == "machine learning"
        assert len(data["results"]) > 0


def test_search_keyword_mode(client):
    """Test GET /search with keyword mode calls FTS5 only."""
    # Mock FTS results
    mock_fts_results = [
        {
            "chunk_id": 1,
            "paper_id": 1,
            "text": "Machine learning basics",
            "rank": -5.0,
            "chunk_index": 0,
            "page_start": 1,
        },
        {"chunk_id": 2, "paper_id": 1, "text": "Neural networks", "rank": -3.0, "chunk_index": 1, "page_start": 2},
    ]

    with (
        patch("academic_paper.services.search_service.search_fts") as mock_search_fts,
        patch("academic_paper.services.search_service.db_connection") as mock_get_conn,
    ):
        mock_search_fts.return_value = mock_fts_results

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        response = client.get("/search?q=machine learning&mode=keyword")

        assert response.status_code == 200
        # Verify FTS search was called
        mock_search_fts.assert_called_once_with(
            mock_conn,
            query="machine learning",
            limit=10,
            paper_id=None,
        )
        # Verify vector store asearch was NOT called (#149)
        client.app.state.vector_store.asearch.assert_not_called()

        data = response.json()
        assert data["mode"] == "keyword"
        assert data["query"] == "machine learning"
        assert len(data["results"]) == 2


def test_search_nugget_mode_returns_results(client):
    """nugget mode returns results with mode='nugget' (#201)."""
    mock_fts_results = [
        {
            "chunk_id": 1,
            "paper_id": 1,
            "text": "Deep learning is a subset of machine learning. It uses neural networks. Results are impressive.",
            "rank": -5.0,
            "chunk_index": 0,
            "page_start": 1,
        }
    ]
    mock_vector_results = [
        {
            "id": "qdrant-id-1",
            "score": 0.90,
            "payload": {
                "paper_id": 1,
                "chunk_index": 0,
                "text": "Deep learning is a subset of machine learning. It uses neural networks. Results are impressive.",
            },
        }
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_vector_results)
    # embed returns vectors for each sentence (3 sentences in chunk)
    client.app.state.embedder.embed = AsyncMock(return_value=[[0.1] * 768, [0.2] * 768, [0.3] * 768])

    with (
        patch("academic_paper.services.search_service.search_fts") as mock_search_fts,
        patch("academic_paper.services.search_service.db_connection") as mock_get_conn,
    ):
        mock_search_fts.return_value = mock_fts_results

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn
        # fetchall is called twice: qdrant_id -> chunk_id map, then page_start lookup
        mock_cursor.execute.return_value.fetchall.side_effect = [
            [{"id": 1, "qdrant_id": "qdrant-id-1"}],  # qdrant_id → chunk_id map
            [{"id": 1, "page_start": 2}],  # page_start lookup for merged results
        ]

        response = client.get("/search?q=deep learning&mode=nugget")

        assert response.status_code == 200
        data = response.json()
        assert data["mode"] == "nugget"
        assert data["query"] == "deep learning"
        assert len(data["results"]) > 0
        # snippet is a nugget-extracted string, not the full chunk
        assert isinstance(data["results"][0]["snippet"], str)


def test_search_nugget_mode_calls_embed_single_and_embed(client):
    """nugget mode calls both embed_single (query) and embed (sentences) (#201)."""
    mock_fts_results = [
        {
            "chunk_id": 1,
            "paper_id": 1,
            "text": "Sentence one. Sentence two. Sentence three.",
            "rank": -4.0,
            "chunk_index": 0,
            "page_start": 1,
        }
    ]
    mock_vector_results = [
        {
            "id": "qdrant-id-1",
            "score": 0.88,
            "payload": {
                "paper_id": 1,
                "chunk_index": 0,
                "text": "Sentence one. Sentence two. Sentence three.",
            },
        }
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_vector_results)
    client.app.state.embedder.embed = AsyncMock(return_value=[[0.1] * 768, [0.2] * 768, [0.3] * 768])

    with (
        patch("academic_paper.services.search_service.search_fts") as mock_search_fts,
        patch("academic_paper.services.search_service.db_connection") as mock_get_conn,
    ):
        mock_search_fts.return_value = mock_fts_results

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn
        mock_cursor.execute.return_value.fetchall.side_effect = [
            [{"id": 1, "qdrant_id": "qdrant-id-1"}],
            [{"id": 1, "page_start": 1}],
        ]

        response = client.get("/search?q=sentence&mode=nugget&nugget_embed_weight=0.7")

        assert response.status_code == 200
        # embed_single called for query vector
        client.app.state.embedder.embed_single.assert_called_once_with("sentence", mode="search")
        # embed called for sentence batch
        client.app.state.embedder.embed.assert_called_once()


def test_search_nugget_mode_embed_weight_zero_skips_batch_embed(client):
    """nugget mode with embed_weight=0.0 does NOT call batch embed (#201)."""
    mock_fts_results = [
        {
            "chunk_id": 1,
            "paper_id": 1,
            "text": "Sentence one. Sentence two.",
            "rank": -4.0,
            "chunk_index": 0,
            "page_start": 1,
        }
    ]
    mock_vector_results = [
        {
            "id": "qdrant-id-1",
            "score": 0.88,
            "payload": {
                "paper_id": 1,
                "chunk_index": 0,
                "text": "Sentence one. Sentence two.",
            },
        }
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_vector_results)
    client.app.state.embedder.embed = AsyncMock(return_value=[])

    with (
        patch("academic_paper.services.search_service.search_fts") as mock_search_fts,
        patch("academic_paper.services.search_service.db_connection") as mock_get_conn,
    ):
        mock_search_fts.return_value = mock_fts_results

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn
        mock_cursor.execute.return_value.fetchall.side_effect = [
            [{"id": 1, "qdrant_id": "qdrant-id-1"}],
            [{"id": 1, "page_start": 1}],
        ]

        response = client.get("/search?q=sentence&mode=nugget&nugget_embed_weight=0.0")

        assert response.status_code == 200
        # embed (batch) must NOT be called when embed_weight=0.0
        client.app.state.embedder.embed.assert_not_called()


@pytest.mark.parametrize("mode", ["hybrid", "nugget"])
def test_search_hybrid_nugget_tolerate_none_payload_and_orphan_points(client, mode, caplog):
    """payload=None and points absent from chunks must not 500; orphans are dropped with a warning (#497)."""
    mock_fts_results = [
        {
            "chunk_id": 1,
            "paper_id": 1,
            "text": "Machine learning basics.",
            "rank": -5.0,
            "chunk_index": 0,
            "page_start": 1,
        },
    ]
    # Real ingest payloads carry no chunk_id; one point has no payload at all.
    mock_vector_results = [
        {"id": "q-none", "score": 0.9, "payload": None},
        {"id": "q-orphan", "score": 0.8, "payload": {"paper_id": 1, "chunk_index": 7, "text": "orphan"}},
        {
            "id": "q-ok",
            "score": 0.7,
            "payload": {"paper_id": 1, "chunk_index": 1, "text": "Neural networks.", "file_name": "a.pdf"},
        },
    ]
    client.app.state.vector_store.asearch = AsyncMock(return_value=mock_vector_results)
    client.app.state.embedder.embed = AsyncMock(return_value=[[0.1] * 768])

    with (
        patch("academic_paper.services.search_service.search_fts") as mock_search_fts,
        patch("academic_paper.services.search_service.db_connection") as mock_get_conn,
        caplog.at_level("WARNING"),
    ):
        mock_search_fts.return_value = mock_fts_results
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn
        mock_cursor.execute.return_value.fetchall.side_effect = [
            [{"id": 2, "qdrant_id": "q-ok"}],  # qdrant_id -> chunk_id map (q-none/q-orphan absent)
            [{"id": 1, "page_start": 1}, {"id": 2, "page_start": 2}],  # page_start lookup
        ]

        response = client.get(f"/search?q=machine&mode={mode}")

    assert response.status_code == 200
    results = response.json()["results"]
    assert [r["chunk_index"] for r in results] == [0, 1]  # FTS hit + the resolvable vector point only
    assert "q-none" in caplog.text
    assert "q-orphan" in caplog.text


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_search_endpoint_hides_non_indexed_papers(client, temp_db, mode):
    """Chunks left behind by a failed / pending paper must not appear in /search (#926)."""
    from academic_paper.db import get_connection, init_db, save_chunks, save_paper, update_paper_status

    init_db(temp_db)
    conn = get_connection(temp_db)
    ids = {}
    for name, status in (("ok", "indexed"), ("ng", "failed"), ("wait", "pending")):
        pid = save_paper(conn, file_name=f"{name}.pdf", file_hash=f"hash-{name}", title=name)
        update_paper_status(conn, pid, status)
        chunk = {"page_start": 1, "page_end": 1, "token_count": 5, "chunk_index": 0, "qdrant_id": f"q-{name}"}
        save_chunks(conn, pid, [{**chunk, "text": "zebra crossing"}])
        ids[name] = pid
    conn.close()

    response = client.get(f"/search?q=zebra&mode={mode}")

    assert response.status_code == 200
    assert {r["paper_id"] for r in response.json()["results"]} == {ids["ok"]}
