"""Tests for FastAPI server endpoints."""

import asyncio
import logging
import sqlite3
import tempfile
import time
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import anyio.from_thread
import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from academic_paper.config import get_settings
from academic_paper.db import get_chunks, get_connection, save_chunks, save_paper, update_paper_status
from academic_paper.embedder import EmbedderClient
from academic_paper.jobs import job_store
from academic_paper.server import _cleanup_orphaned_ingests, app
from tests.conftest import _wait_for_job, _wait_until


@pytest.fixture
def client(temp_db):
    """Create a test client with patched settings and mocked services."""
    with patch.object(get_settings(), "academic_db", temp_db):
        # Create mock instances for EmbedderClient and QdrantStore
        mock_embedder = MagicMock()
        mock_embedder.embed = AsyncMock(return_value=[[0.1] * 768])  # 768-dim vector

        mock_qdrant = MagicMock()
        # Async methods on QdrantStore must be AsyncMock so they can be awaited (#149).
        mock_qdrant.aupsert = AsyncMock(return_value=None)
        mock_qdrant.asearch = AsyncMock(return_value=[])
        mock_qdrant.adelete_by_paper_id = AsyncMock(return_value=None)
        mock_qdrant.aensure_collection = AsyncMock(return_value=None)

        # Patch and create client
        with (
            patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
            patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
            # A persistent portal (rather than TestClient's default: a fresh portal
            # per request) matches the real ASGI server's long-lived event loop.
            # /papers/ingest's background job now hops to a worker thread for its
            # SQLite writes (#277); without this, TestClient tears down the event
            # loop right after each response, leaving that hand-off's completion
            # callback stranded and the job stuck "running" forever.
            anyio.from_thread.start_blocking_portal() as portal,
        ):
            client = TestClient(app)
            client.portal = portal
            # Manually set the mocked services since lifespan is patched
            client.app.state.embedder = mock_embedder
            client.app.state.vector_store = mock_qdrant
            # The real lifespan always sets llm / summarizer (None when no LLM is configured).
            # Set them here too: `app` is shared by every test module, and the summary routes
            # resolve both through Depends, so without this a test reads whatever an earlier
            # module left behind and fails with AttributeError when run on its own.
            client.app.state.llm = None
            client.app.state.summarizer = None
            # Lifespan (which awaits job_store.init) is patched out too (#477).
            job_store._db_path = temp_db
            yield client


def create_minimal_pdf() -> bytes:
    """Create minimal PDF bytes for testing."""
    # Minimal PDF structure
    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog /Pages 2 0 R >>\n"
        b"endobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n"
        b"endobj\n"
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>\n"
        b"endobj\n"
        b"4 0 obj\n"
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
        b"endobj\n"
        b"5 0 obj\n"
        b"<< >>\n"
        b"stream\n"
        b"BT /F1 12 Tf 100 700 Td (Test Document) Tj ET\n"
        b"endstream\n"
        b"endobj\n"
        b"xref\n"
        b"0 6\n"
        b"0000000000 65535 f\n"
        b"0000000009 00000 n\n"
        b"0000000058 00000 n\n"
        b"0000000115 00000 n\n"
        b"0000000260 00000 n\n"
        b"0000000341 00000 n\n"
        b"trailer\n"
        b"<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n"
        b"472\n"
        b"%%EOF\n"
    )
    return pdf


def test_list_papers_empty(client):
    """Test GET /papers returns empty list initially."""
    response = client.get("/papers")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 0
    assert data["papers"] == []


def test_ingest_valid_pdf(client):
    """Test POST /papers/ingest with valid PDF."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [
            {"page": 1, "text": "Test Document content"},
        ]

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )

        assert response.status_code == 200
        data = response.json()
        assert "paper_id" in data
        assert data["file_name"] == "test.pdf"
        assert data["status"] == "indexed"
        assert data["chunks"] > 0


def test_ingest_cleans_up_tmpfile(client):
    """Temp file must be deleted after successful ingest."""
    pdf_content = create_minimal_pdf()
    captured = {}

    original_mkstemp_ctx = tempfile.NamedTemporaryFile

    def fake_ntf(**kwargs):
        ctx = original_mkstemp_ctx(**kwargs)
        captured["path"] = ctx.name
        return ctx

    with (
        patch("academic_paper.services.ingest_service.tempfile.NamedTemporaryFile", side_effect=fake_ntf),
        patch("academic_paper.services.ingest_service.extract_text") as mock_extract,
    ):
        mock_extract.return_value = [{"page": 1, "text": "Test Document content"}]
        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 200

    import os

    assert "path" in captured
    assert not os.path.exists(captured["path"]), "temp file should be deleted after ingest"


def test_ingest_cleans_up_tmpfile_on_error(client):
    """Temp file must be deleted even when extraction fails."""
    pdf_content = create_minimal_pdf()
    captured = {}

    original_mkstemp_ctx = tempfile.NamedTemporaryFile

    def fake_ntf(**kwargs):
        ctx = original_mkstemp_ctx(**kwargs)
        captured["path"] = ctx.name
        return ctx

    with (
        patch("academic_paper.services.ingest_service.tempfile.NamedTemporaryFile", side_effect=fake_ntf),
        patch("academic_paper.services.ingest_service.extract_text", side_effect=RuntimeError("boom")),
    ):
        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        # Unexpected errors are now 500, not 400 (#148)
        assert response.status_code in (400, 500)

    import os

    assert "path" in captured
    assert not os.path.exists(captured["path"]), "temp file should be deleted even on error"


def test_ingest_extract_timeout_fails_job_and_cleans_tmpfile(client):
    """extract_text() taking longer than pdf_extract_timeout must fail the job, not hang it (#238)."""
    import os
    import time

    pdf_content = create_minimal_pdf()
    captured = {}

    original_ntf = tempfile.NamedTemporaryFile

    def fake_ntf(**kwargs):
        ctx = original_ntf(**kwargs)
        captured["path"] = ctx.name
        return ctx

    def slow_extract(_path):
        # Sleep far longer than pdf_extract_timeout so scheduling jitter on a
        # loaded self-hosted runner can't let this finish before the timeout
        # fires (#343). asyncio.wait_for still returns as soon as the timeout
        # elapses, so this doesn't slow the test down — only the (leaked)
        # background thread keeps sleeping.
        time.sleep(2.0)
        return [{"page": 1, "text": "should never get here"}]

    with (
        patch.object(get_settings(), "pdf_extract_timeout", 0.05),
        patch("academic_paper.services.ingest_service.tempfile.NamedTemporaryFile", side_effect=fake_ntf),
        patch("academic_paper.services.ingest_service.extract_text", side_effect=slow_extract),
    ):
        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 504, response.text

    assert "path" in captured
    assert not os.path.exists(captured["path"]), "temp file should be deleted after a timed-out extraction"


def test_ingest_duplicate_pdf(client):
    """Test POST /papers/ingest with duplicate PDF returns 409."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [
            {"page": 1, "text": "Test Document content"},
        ]

        # Ingest first time
        response1 = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response1.status_code == 200

        # Ingest same PDF again
        response2 = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response2.status_code == 409
        assert "already ingested" in response2.json()["detail"].lower()


def test_list_papers_with_data(client):
    """Test GET /papers returns papers after ingestion."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [
            {"page": 1, "text": "Test Document content"},
        ]

        # Ingest a paper
        response_ingest = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response_ingest.status_code == 200

        # List papers
        response_list = client.get("/papers")
        assert response_list.status_code == 200
        data = response_list.json()
        assert data["total"] == 1
        assert len(data["papers"]) == 1
        assert data["papers"][0]["file_name"] == "test.pdf"


def test_ingest_calls_embedder(client):
    """Test POST /papers/ingest calls EmbedderClient and QdrantStore."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [
            {"page": 1, "text": "Test Document content paragraph one"},
        ]

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )

        assert response.status_code == 200
        # Verify embedder was called
        client.app.state.embedder.embed.assert_called_once()
        # Verify async Qdrant methods were called (#149)
        client.app.state.vector_store.aensure_collection.assert_called_once()
        client.app.state.vector_store.aupsert.assert_called_once()


def test_ingest_stores_qdrant_id(client):
    """Test POST /papers/ingest stores qdrant_id in database."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [
            {"page": 1, "text": "Test Document content paragraph one"},
        ]

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )

        assert response.status_code == 200
        data = response.json()
        paper_id = data["paper_id"]

        # Verify qdrant_id was stored in database
        conn = get_connection(get_settings().academic_db)
        chunks = get_chunks(conn, paper_id)
        conn.close()

        assert len(chunks) > 0
        for chunk in chunks:
            assert "qdrant_id" in chunk
            assert chunk["qdrant_id"] is not None
            assert len(chunk["qdrant_id"]) > 0


def test_health_returns_ok(client):
    """Test GET /health returns ok when all services are healthy."""
    # Mock vector_store to have a working client
    client.app.state.vector_store.aping = AsyncMock(return_value=None)
    client.app.state.embedder = EmbedderClient(base_url="http://embed.test", api_key="k")

    # Mock httpx to return 200 status
    with patch("academic_paper.server.httpx.AsyncClient") as mock_httpx:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_httpx.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_response)

        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["qdrant"] == "ok"
        assert data["embedding_svc"] == "ok"


def test_health_returns_degraded_on_qdrant_error(client):
    """Test GET /health returns 503 degraded when Qdrant is unavailable (#195)."""
    client.app.state.vector_store.aping = AsyncMock(side_effect=Exception("Connection failed"))
    client.app.state.embedder = EmbedderClient(base_url="http://embed.test", api_key="k")

    # Mock httpx to return 200 status
    with patch("academic_paper.server.httpx.AsyncClient") as mock_httpx:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_httpx.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_response)

        response = client.get("/health")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "degraded"
        assert data["qdrant"] == "error"
        assert data["embedding_svc"] == "ok"


def test_stats_returns_counts(client):
    """Test GET /stats returns papers, chunks, and qdrant_points counts."""
    # First ingest a paper to get some data
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [
            {"page": 1, "text": "Test Document content"},
        ]

        response_ingest = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response_ingest.status_code == 200

    client.app.state.vector_store.count_points = MagicMock(return_value=1)

    # Get stats
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "papers" in data
    assert "chunks" in data
    assert "qdrant_points" in data
    # db path is not exposed to callers (#148)
    assert "db" not in data
    assert data["papers"] >= 1
    assert data["chunks"] >= 1
    assert data["qdrant_points"] >= 1


# --- New tests ---


def test_get_paper_by_id_success(client):
    """Test GET /papers/{paper_id} returns paper details."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Test Document content"}]
        resp = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("detail.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert resp.status_code == 200
        paper_id = resp.json()["paper_id"]

    response = client.get(f"/papers/{paper_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == paper_id
    assert data["file_name"] == "detail.pdf"
    assert data["status"] == "indexed"


def test_get_paper_by_id_not_found(client):
    """Test GET /papers/{paper_id} returns 404 for missing paper."""
    response = client.get("/papers/99999")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def _mock_embedding_response(status_code: int) -> MagicMock:
    """Build a mock httpx response whose raise_for_status honors status_code."""
    import httpx as _httpx

    mock_response = MagicMock()
    mock_response.status_code = status_code
    if status_code >= 400:
        mock_response.raise_for_status.side_effect = _httpx.HTTPStatusError(
            f"HTTP {status_code}", request=MagicMock(), response=mock_response
        )
    return mock_response


def test_health_embedding_svc_degraded(client):
    """Test GET /health returns 503 degraded when embedding-svc returns 5xx (#195)."""
    client.app.state.vector_store.aping = AsyncMock(return_value=None)
    client.app.state.embedder = EmbedderClient(base_url="http://embed.test", api_key="k")

    with patch("academic_paper.server.httpx.AsyncClient") as mock_httpx:
        mock_httpx.return_value.__aenter__.return_value.get = AsyncMock(return_value=_mock_embedding_response(503))

        response = client.get("/health")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "degraded"
        assert data["qdrant"] == "ok"
        assert data["embedding_svc"] == "error"


def test_health_embedding_svc_auth_failure_degraded(client):
    """Regression (#142, #195): a 401 from embedding-svc must report degraded with HTTP 503."""
    client.app.state.vector_store.aping = AsyncMock(return_value=None)
    client.app.state.embedder = EmbedderClient(base_url="http://embed.test", api_key="k")

    with patch("academic_paper.server.httpx.AsyncClient") as mock_httpx:
        mock_httpx.return_value.__aenter__.return_value.get = AsyncMock(return_value=_mock_embedding_response(401))

        response = client.get("/health")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "degraded"
        assert data["embedding_svc"] == "error"


def test_search_hybrid_embedding_401_returns_502(client):
    """Regression (#792): embedding-svc 401 must surface as 502 with a cause, not an opaque 500."""
    import httpx as _httpx

    req = _httpx.Request("POST", "http://embed.test/embed/batch")
    resp = _httpx.Response(401, request=req)
    client.app.state.embedder.embed_single = AsyncMock(
        side_effect=_httpx.HTTPStatusError("401", request=req, response=resp)
    )
    response = client.get("/search", params={"q": "x", "mode": "hybrid"})
    assert response.status_code == 502
    assert "authentication" in response.json()["detail"]


@pytest.mark.parametrize(
    "status,reason",
    [(200, "ok"), (401, "unauthorized"), (403, "unauthorized"), (503, "error"), ("connect", "unreachable")],
)
def test_health_embedding_svc_reason(client, caplog, status, reason):
    """/health never exposes the reason to unauthenticated callers (#1037); it is logged instead (#793)."""
    import httpx as _httpx

    client.app.state.vector_store.aping = AsyncMock(return_value=None)
    client.app.state.embedder = EmbedderClient(base_url="http://embed.test", api_key="secret-k")
    get = AsyncMock()
    if status == "connect":
        get.side_effect = _httpx.ConnectError("refused")
    else:
        get.return_value = _mock_embedding_response(status)
    with patch("academic_paper.server.httpx.AsyncClient") as mock_httpx:
        mock_httpx.return_value.__aenter__.return_value.get = get
        with caplog.at_level(logging.WARNING, logger="academic_paper.server"):
            response = client.get("/health")
    data = response.json()
    assert "embedding_svc_reason" not in data
    assert "unauthorized" not in response.text
    assert "unreachable" not in response.text
    assert data["embedding_svc"] == ("ok" if reason == "ok" else "error")
    assert response.status_code == (200 if reason == "ok" else 503)
    assert "secret-k" not in response.text
    logged = " ".join(r.getMessage() for r in caplog.records if r.name == "academic_paper.server")
    assert (reason in logged) == (reason != "ok")


@pytest.fixture
def noauth_client(client):
    """The `client` fixture with no API key configured (AUTH_DISABLED mode)."""
    with (
        patch.object(get_settings(), "api_key", ""),
        patch.object(get_settings(), "api_keys", ""),
        patch.object(get_settings(), "ingest_api_key", ""),
    ):
        yield client


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://testserver:8080"])
def test_no_auth_mode_rejects_cross_origin_write(noauth_client, origin):
    """AUTH_DISABLED: a state-changing request from another Origin is refused with 403 (#1037)."""
    response = noauth_client.post("/papers/ingest", headers={"Origin": origin})
    assert response.status_code == 403
    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("headers", [{}, {"Origin": "http://testserver"}])
def test_no_auth_mode_allows_same_origin_or_non_browser_write(noauth_client, headers):
    """No Origin (curl, scripts) or a same-origin Origin is not blocked by the Origin check (#1037)."""
    assert noauth_client.post("/papers/ingest", headers=headers).status_code != 403


def test_no_auth_mode_cross_origin_read_not_blocked(noauth_client):
    """Only state-changing methods are checked; a cross-origin GET is untouched (#1037)."""
    assert noauth_client.get("/stats", headers={"Origin": "http://evil.example"}).status_code == 200


def test_auth_enabled_does_not_apply_origin_check(client):
    """With an API key configured the key is the credential; the Origin check is not applied (#1037)."""
    with patch.object(get_settings(), "api_key", "secret-key"):
        response = client.post("/papers/ingest", headers={"Origin": "http://evil.example", "X-API-Key": "secret-key"})
    assert response.status_code != 403


def test_stats_qdrant_error(client):
    """Test GET /stats returns qdrant_points=-1 when Qdrant collection is unavailable."""
    client.app.state.vector_store.count_points = MagicMock(side_effect=Exception("Connection failed"))

    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert data["qdrant_points"] == -1


def test_ingest_empty_pages(client):
    """Test POST /papers/ingest returns 400 when no text extracted from PDF."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = []

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("empty.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 400


def test_ingest_no_chunks(client):
    """Test POST /papers/ingest returns 400 when chunker produces no chunks."""
    pdf_content = create_minimal_pdf()

    with (
        patch("academic_paper.services.ingest_service.extract_text") as mock_extract,
        patch("academic_paper.services.ingest_service.chunk_pages") as mock_chunk,
    ):
        mock_extract.return_value = [{"page": 1, "text": "Some text"}]
        mock_chunk.return_value = []

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("nochunk.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 400


def test_ingest_embedding_connect_error_returns_503(client):
    """Embedding service connect failure → 503 (upstream unavailable), not 400 (#148)."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Test Document content"}]
        client.app.state.embedder.embed = AsyncMock(side_effect=httpx.ConnectError("refused"))

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("fail.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 503


def test_ingest_extract_value_error_returns_400(client):
    """ValueError from extraction (no text / no chunks) → 400, not 500 (#148)."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Test Document content"}]
        client.app.state.embedder.embed = AsyncMock(side_effect=ValueError("No chunks generated"))

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("fail.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 400


def test_ingest_embedding_count_mismatch_returns_502(client):
    """embedding-svc returns a mismatched vector count (#227/#336): EmbedderClient.embed
    raises EmbeddingCountMismatchError, which maps to 502 (upstream failure), not 400."""
    from academic_paper.embedder import EmbeddingCountMismatchError

    pdf_content = create_minimal_pdf()

    with (
        patch("academic_paper.services.ingest_service.extract_text") as mock_extract,
        patch("academic_paper.services.ingest_service.chunk_pages") as mock_chunk,
    ):
        mock_extract.return_value = [{"page": 1, "text": "Some text"}]
        mock_chunk.return_value = [
            {"text": "chunk one", "page_start": 1},
            {"text": "chunk two", "page_start": 1},
        ]
        client.app.state.embedder.embed = AsyncMock(
            side_effect=EmbeddingCountMismatchError("embedding-svc returned 1 vectors for 2 input texts")
        )

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("mismatch.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 502


def test_ingest_async_returns_202_and_completes_job(client):
    """Default ingest is async: returns 202 + job_id, job completes to done."""
    pdf_content = create_minimal_pdf()

    # extract_text() now runs on the background job's worker thread (#277) rather
    # than inline before the response is returned, so the mock must stay active
    # through _wait_for_job() too — not just through the POST — or the real
    # extract_text() can run once this patch is torn down.
    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Async ingest content"}]

        response = client.post(
            "/papers/ingest",
            files={"file": ("async.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "pending"
        assert "job_id" in body
        paper_id = body["paper_id"]

        job = _wait_for_job(client, body["job_id"])

    assert job["status"] == "done"
    assert job["result"]["paper_id"] == paper_id
    assert job["result"]["chunks"] > 0

    paper = client.get(f"/papers/{paper_id}").json()
    assert paper["status"] == "indexed"


def test_ingest_async_duplicate_returns_409(client):
    """Async ingest of an already-ingested file returns 409 synchronously."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Dup content"}]
        first = client.post(
            "/papers/ingest",
            files={"file": ("dup.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert first.status_code == 202
        # The 409 check only fires once the paper's status is "indexed", which the
        # background job now sets via a worker-thread SQLite write (#277) — wait
        # for that first job to finish before re-uploading the same file.
        first_job = _wait_for_job(client, first.json()["job_id"])
        assert first_job["status"] == "done"

        second = client.post(
            "/papers/ingest",
            files={"file": ("dup.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert second.status_code == 409
        assert "already ingested" in second.json()["detail"].lower()


def test_ingest_async_job_failed_on_no_text(client):
    """When extraction yields no text, the async job ends 'failed' and paper is 'failed'."""
    pdf_content = create_minimal_pdf()

    # Keep the mock active through _wait_for_job(), same reasoning as
    # test_ingest_async_returns_202_and_completes_job above (#277).
    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = []
        response = client.post(
            "/papers/ingest",
            files={"file": ("notext.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 202
        body = response.json()
        job = _wait_for_job(client, body["job_id"])

    assert job["status"] == "failed"
    assert job["errors"]

    # The job turns failed before mark_paper_failed finishes (#903): wait for the paper (#911).
    def _paper_status():
        return client.get(f"/papers/{body['paper_id']}").json()["status"]

    _wait_until(lambda: _paper_status() == "failed")
    assert _paper_status() == "failed"


def test_ingest_async_upsert_failure_compensates_qdrant(client):
    """Regression (#471): a mid-way upsert failure in the background job deletes the
    partially-upserted vectors, even when the compensation delete itself fails."""
    pdf_content = create_minimal_pdf()

    for delete_mock in (AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError("qdrant down"))):
        client.app.state.vector_store.aupsert = AsyncMock(side_effect=RuntimeError("batch 2 failed"))
        client.app.state.vector_store.adelete_by_paper_id = delete_mock
        with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
            mock_extract.return_value = [{"page": 1, "text": f"Doc {id(delete_mock)}"}]
            response = client.post(
                "/papers/ingest",
                files={
                    "file": (
                        f"u{id(delete_mock)}.pdf",
                        BytesIO(pdf_content + str(id(delete_mock)).encode()),
                        "application/pdf",
                    )
                },
            )
            assert response.status_code == 202
            body = response.json()
            job = _wait_for_job(client, body["job_id"])

        assert job["status"] == "failed"
        # The job turns failed before mark_paper_failed / compensate_qdrant finish (#903):
        # wait for both side effects before asserting on them (#911).
        _wait_until(
            lambda: (
                delete_mock.await_count >= 1 and client.get(f"/papers/{body['paper_id']}").json()["status"] == "failed"
            )
        )
        delete_mock.assert_awaited_once_with(body["paper_id"])
        assert client.get(f"/papers/{body['paper_id']}").json()["status"] == "failed"


def test_ingest_async_job_failed_when_paper_status_update_raises(client):
    """Regression (#421): if update_paper_status raises (e.g. 'database is locked')
    while handling an ingest failure, the job must still end up 'failed' with
    finished_at set — not stuck at 'running' forever."""
    pdf_content = create_minimal_pdf()

    with (
        patch("academic_paper.services.ingest_service.extract_text") as mock_extract,
        patch(
            "academic_paper.services.ingest_service.update_paper_status",
            side_effect=sqlite3.OperationalError("database is locked"),
        ),
    ):
        mock_extract.return_value = []  # triggers the "No text extracted" failure path
        response = client.post(
            "/papers/ingest",
            files={"file": ("locked.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 202
        body = response.json()
        job = _wait_for_job(client, body["job_id"])

    assert job["status"] == "failed"
    assert job["finished_at"] is not None
    assert job["errors"]


def test_safe_error_message_hides_internal_url_and_names_timeouts():
    """Regression (#474): job/score errors must not carry str(exc) (internal URLs),
    and an empty-str TimeoutError is still reported by name."""
    from academic_paper.errors import _safe_error_message

    req = httpx.Request("POST", "http://10.0.0.5:9092/embed/batch")
    http_err = httpx.HTTPStatusError(
        "500 for url 'http://10.0.0.5:9092/embed/batch'", request=req, response=httpx.Response(500, request=req)
    )
    # HTTPStatusError is not a connect/timeout error → unclassified, opaque error-id
    msg = _safe_error_message(http_err)
    assert "10.0.0.5" not in msg and "9092" not in msg and "http" not in msg
    conn_msg = _safe_error_message(httpx.ConnectError("conn refused http://10.0.0.5:9092"))
    assert "10.0.0.5" not in conn_msg and conn_msg
    assert _safe_error_message(TimeoutError()) == "TimeoutError"
    assert _safe_error_message(ValueError("secret http://10.0.0.5")) == "ValueError"


def test_ingest_async_job_errors_do_not_leak_internal_url(client):
    """Regression (#474): GET /jobs errors for a failed background ingest omit the upstream URL."""
    pdf_content = create_minimal_pdf()
    client.app.state.embedder.embed = AsyncMock(
        side_effect=httpx.ConnectError("All connection attempts failed for http://10.0.0.5:9092/embed/batch")
    )
    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Some text"}]
        response = client.post(
            "/papers/ingest",
            files={"file": ("leak.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert response.status_code == 202
        job = _wait_for_job(client, response.json()["job_id"])

    assert job["status"] == "failed"
    assert job["errors"]
    assert all("10.0.0.5" not in err and "9092" not in err for err in job["errors"])


def test_list_papers_pagination(client, temp_db):
    """Test GET /papers pagination with limit and offset."""
    conn = get_connection(temp_db)
    save_paper(conn, "paper1.pdf", "hash_pg_1")
    save_paper(conn, "paper2.pdf", "hash_pg_2")
    save_paper(conn, "paper3.pdf", "hash_pg_3")
    conn.close()

    response = client.get("/papers?limit=2&offset=0")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3
    assert len(data["papers"]) == 2

    response2 = client.get("/papers?limit=2&offset=2")
    assert response2.status_code == 200
    data2 = response2.json()
    assert data2["total"] == 3
    assert len(data2["papers"]) == 1
    assert data2["papers"][0]["id"] != data["papers"][0]["id"]


def test_parse_list_field_comma_separated(client):
    """_parse_list_field handles comma-separated strings and JSON decode errors."""
    from academic_paper.validators import _parse_list_field

    assert _parse_list_field(None) is None
    assert _parse_list_field('["a", "b"]') == ["a", "b"]
    assert _parse_list_field("a,b,c") == ["a", "b", "c"]
    assert _parse_list_field("not json {[") == ["not json {["]


def test_parse_list_field_rejects_non_array_json(client):
    """Valid JSON that isn't an array of strings must be rejected, not silently
    CSV-split into corrupted fragments (#231)."""
    from academic_paper.validators import _parse_list_field

    for value in ('{"name": "Alice"}', "42", "true", '"just a string"', "[1, 2, 3]"):
        with pytest.raises(HTTPException) as exc_info:
            _parse_list_field(value, "authors")
        assert exc_info.value.status_code == 422


def test_validate_published_date_rejects_out_of_range():
    """_validate_published_date rejects future dates and unreasonably old ones,
    even when they are formally valid ISO dates (#271)."""
    from academic_paper.validators import _validate_published_date

    _validate_published_date(None)
    _validate_published_date("2024-01-15")

    with pytest.raises(HTTPException) as exc_info:
        _validate_published_date("9999-12-31")
    assert exc_info.value.status_code == 422

    with pytest.raises(HTTPException) as exc_info:
        _validate_published_date("0001-01-01")
    assert exc_info.value.status_code == 422

    from datetime import UTC, datetime, timedelta

    future = (datetime.now(UTC).date() + timedelta(days=1)).isoformat()
    with pytest.raises(HTTPException) as exc_info:
        _validate_published_date(future)
    assert exc_info.value.status_code == 422


@pytest.mark.parametrize(
    "value",
    [
        # True regressions: accepted by date.fromisoformat before the fix.
        "20260101",
        "2026-W01-1",
        "2026W011",
        # Already 422 before the fix; kept as guards for the regex itself.
        "2026-01-01\n",
        "２０２６-01-01",
        "2026-1-1",
        "2026-01-01T00",
    ],
)
def test_validate_published_date_rejects_non_canonical_format(value):
    """Only canonical YYYY-MM-DD is accepted; fromisoformat's looser forms
    (basic format, ISO week dates) would be stored verbatim (#851)."""
    from academic_paper.validators import _validate_published_date

    with pytest.raises(HTTPException) as exc_info:
        _validate_published_date(value)
    assert exc_info.value.status_code == 422
    assert "YYYY-MM-DD" in exc_info.value.detail


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("2024-02-29", True),
        ("1900-01-01", True),
        (__import__("datetime").datetime.now(__import__("datetime").UTC).date().isoformat(), True),
        ("2023-02-29", False),
    ],
)
def test_validate_published_date_boundaries(value, ok):
    """Accepted boundary values pass; impossible calendar dates are 422 (#851)."""
    from academic_paper.validators import _validate_published_date

    if ok:
        _validate_published_date(value)
        return
    with pytest.raises(HTTPException) as exc_info:
        _validate_published_date(value)
    assert exc_info.value.status_code == 422


def test_sanitize_text_strips_control_chars():
    """_sanitize_text removes control chars (incl. newlines) from external metadata (#233)."""
    from academic_paper.validators import _sanitize_text

    assert _sanitize_text(None) is None
    assert _sanitize_text("Normal Title") == "Normal Title"
    assert _sanitize_text("Evil\ntitle\r\nOK  1.0.0 [x] fake-log-line") == "Evil title  OK  1.0.0 [x] fake-log-line"
    assert _sanitize_text("<script>alert(1)</script>\x00\x1f") == "<script>alert(1)</script>"
    assert _sanitize_text("\n\r\t") is None


def test_parse_list_field_strips_control_chars():
    """_parse_list_field sanitizes each item of authors/categories (#233)."""
    from academic_paper.validators import _parse_list_field

    assert _parse_list_field('["A\\nlice", "Bob"]') == ["A lice", "Bob"]
    assert _parse_list_field("A\nlice,Bob\r\n") == ["A lice", "Bob"]


def test_ingest_sanitizes_title_and_source(client):
    """title/source with control chars are sanitized before being stored (#233)."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Test Document content"}]

        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("sanitize.pdf", BytesIO(pdf_content), "application/pdf")},
            data={
                "title": "Evil\ntitle  OK  1.0.0 [x] fake-log-line",
                "authors": "A\nlice,Bob",
                "source": "arxiv\r\n",
            },
        )

        assert response.status_code == 200
        paper_id = response.json()["paper_id"]

    detail = client.get(f"/papers/{paper_id}").json()
    assert "\n" not in detail["title"]
    assert "\r" not in detail["title"]
    assert detail["title"] == "Evil title  OK  1.0.0 [x] fake-log-line"
    assert detail["authors"] == ["A lice", "Bob"]
    assert detail["source"] == "arxiv"


def test_score_all_endpoint(client, temp_db):
    """POST /papers/score-all computes scores for all papers."""
    conn = get_connection(temp_db)
    save_paper(conn, "paper1.pdf", "hash_score1")
    save_paper(conn, "paper2.pdf", "hash_score2")
    conn.close()

    response = client.post("/papers/score-all")
    assert response.status_code == 200
    data = response.json()
    assert "scored" in data
    assert data["scored"] == 2


def test_score_paper_success(client, temp_db):
    """POST /papers/{paper_id}/score returns score for a valid paper."""
    conn = get_connection(temp_db)
    paper_id = save_paper(conn, "paper.pdf", "hash_sc1")
    conn.close()

    response = client.post(f"/papers/{paper_id}/score")
    assert response.status_code == 200
    data = response.json()
    assert data["paper_id"] == paper_id
    assert "score" in data


def test_score_paper_not_found(client):
    """POST /papers/{paper_id}/score returns 404 for missing paper."""
    response = client.post("/papers/9999/score")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_score_all_partial_failure_continues(client, temp_db):
    """POST /papers/score-all: one paper's compute_score failing must not abort
    the whole run (#276) — the other papers are still scored, and the failure
    is reported via failed/errors instead of a raw 500.
    """
    conn = get_connection(temp_db)
    ok_id = save_paper(conn, "paper1.pdf", "hash_partial1")
    bad_id = save_paper(conn, "paper2.pdf", "hash_partial2")
    conn.close()

    real_compute_score = __import__("academic_paper.scorer", fromlist=["compute_score"]).compute_score

    def flaky_compute_score(paper, preferred):
        if paper["id"] == bad_id:
            raise RuntimeError("boom")
        return real_compute_score(paper, preferred)

    with patch("academic_paper.services.summary_service.compute_score", side_effect=flaky_compute_score):
        response = client.post("/papers/score-all")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert data["scored"] == 1
    assert data["failed"] == 1
    assert any(f"paper_id={bad_id}" in err for err in data["errors"])

    # The failed paper's score is untouched; the ok one is written.
    detail_ok = client.get(f"/papers/{ok_id}").json()
    assert detail_ok["score"] is not None


def test_score_all_unexpected_db_error_returns_500(client):
    """POST /papers/score-all: a failure reading the paper list (not per-paper
    scoring) is an unclassified error and must be wrapped by _http_exc_for
    with an opaque error-id, not surfaced as a raw framework 500 (#276).
    """
    with patch(
        "academic_paper.services.summary_service.get_all_papers_for_scoring", side_effect=RuntimeError("db down")
    ):
        response = client.post("/papers/score-all")
    assert response.status_code == 500
    assert "db down" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


def test_list_papers_unexpected_error_returns_500(client):
    """GET /papers: unclassified errors must map through _http_exc_for (#276)."""
    with patch("academic_paper.routers.papers.list_papers_filtered", side_effect=RuntimeError("disk error")):
        response = client.get("/papers")
    assert response.status_code == 500
    assert "disk error" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


def test_get_paper_unexpected_error_returns_500(client):
    """GET /papers/{paper_id}: unclassified errors must map through _http_exc_for (#276)."""
    with patch("academic_paper.routers.papers.get_paper", side_effect=RuntimeError("disk error")):
        response = client.get("/papers/1")
    assert response.status_code == 500
    assert "disk error" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


def test_score_paper_unexpected_error_returns_500(client, temp_db):
    """POST /papers/{paper_id}/score: unclassified errors must map through _http_exc_for (#276)."""
    conn = get_connection(temp_db)
    paper_id = save_paper(conn, "paper.pdf", "hash_sc_err")
    conn.close()

    with patch("academic_paper.services.summary_service.compute_score", side_effect=RuntimeError("boom")):
        response = client.post(f"/papers/{paper_id}/score")
    assert response.status_code == 500
    assert "boom" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


def test_list_summaries_unexpected_error_returns_500(client):
    """GET /summaries: unclassified errors must map through _http_exc_for (#276)."""
    with patch("academic_paper.services.summary_service.list_summaries", side_effect=RuntimeError("disk error")):
        response = client.get("/summaries")
    assert response.status_code == 500
    assert "disk error" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


def test_get_summary_endpoint_unexpected_error_returns_500(client):
    """GET /papers/{paper_id}/summary: unclassified errors must map through _http_exc_for (#303)."""
    with patch("academic_paper.services.summary_service.get_paper", side_effect=RuntimeError("disk error")):
        response = client.get("/papers/1/summary")
    assert response.status_code == 500
    assert "disk error" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


def test_generate_summary_endpoint_unexpected_error_returns_500(client):
    """POST /papers/{paper_id}/summary: unclassified errors in the cache-check step must map
    through _http_exc_for, not surface as a raw framework 500 (#303)."""
    with patch("academic_paper.services.summary_service.get_paper", side_effect=RuntimeError("disk error")):
        response = client.post("/papers/1/summary")
    assert response.status_code == 500
    assert "disk error" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


@pytest.mark.parametrize("qdrant_result", [[], [{"id": "1", "payload": None}], [{"id": "1", "payload": {"text": ""}}]])
def test_generate_summary_no_usable_chunks_returns_500_fixed_message(client, temp_db, qdrant_result):
    """#867: no/unusable chunks is a server-side data problem: 500 with a fixed message
    that does not blame the LLM or the client input."""
    from academic_paper.summarizer import RAGSummarizer

    conn = get_connection(temp_db)
    try:
        paper_id = save_paper(conn, "p867.pdf", "hash867")
        update_paper_status(conn, paper_id, "indexed")  # only indexed papers reach the summarizer (#1031)
    finally:
        conn.close()
    qdrant = MagicMock()
    qdrant.asearch = AsyncMock(return_value=qdrant_result)
    llm = MagicMock()
    llm.display_name = "mock"
    llm.generate = AsyncMock()
    client.app.state.llm = llm
    client.app.state.summarizer = RAGSummarizer(llm, qdrant, chunk_loader=lambda *_: [])
    response = client.post(f"/papers/{paper_id}/summary")
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail == "Summarization failed: no usable content for this paper"
    assert "LLM" not in detail


def test_stats_unexpected_error_returns_500(client):
    """GET /stats: unclassified errors must map through _http_exc_for, not a raw 500 (#303)."""
    with patch("academic_paper.server.db_connection", side_effect=RuntimeError("disk error")):
        response = client.get("/stats")
    assert response.status_code == 500
    assert "disk error" not in response.json()["detail"]
    assert "Internal error" in response.json()["detail"]


def test_search_real_qdrant_store_5xx_returns_502(client):
    """Regression (#472): a persistent Qdrant 5xx surfaces through the real QdrantStore
    retry path as UnexpectedResponse, so /search maps it to 502 (not an opaque 500)."""
    from qdrant_client.http.exceptions import UnexpectedResponse

    from academic_paper.vector_store import QdrantStore

    with patch("academic_paper.vector_store.QdrantClient") as mock_client_cls:
        mock_client_cls.return_value.query_points.side_effect = UnexpectedResponse(
            status_code=503, reason_phrase="Service Unavailable", content=b"", headers={}
        )
        client.app.state.vector_store = QdrantStore(url="http://test", collection="c")
        client.app.state.embedder.embed_single = AsyncMock(return_value=[0.1] * 768)
        with patch("academic_paper.retry.time.sleep"):
            response = client.get("/search", params={"q": "x", "mode": "vector"})

    assert response.status_code == 502


def test_http_exc_for_maps_embedding_count_mismatch_to_502():
    """_http_exc_for maps EmbeddingCountMismatchError to 502, not the generic
    ValueError 400 branch — it is an upstream protocol failure, not bad client
    input (#336)."""
    from academic_paper.embedder import EmbeddingCountMismatchError
    from academic_paper.errors import _http_exc_for

    exc = _http_exc_for(EmbeddingCountMismatchError("3 vectors for 4 texts"), "fallback")
    assert exc.status_code == 502


def test_http_exc_for_maps_embedding_response_error_to_502():
    """A malformed 200 from embedding-svc (non-JSON / missing vectors) is an upstream
    protocol failure: 502, not the ValueError 400 or the catch-all 500 (#644)."""
    from academic_paper.embedder import EmbeddingResponseError
    from academic_paper.errors import _http_exc_for

    exc = _http_exc_for(EmbeddingResponseError("non-JSON body"), "fallback")
    assert exc.status_code == 502


def test_http_exc_for_still_maps_plain_value_error_to_400():
    """_http_exc_for keeps ordinary ValueError (input validation) at 400 (#148)."""
    from academic_paper.errors import _http_exc_for

    exc = _http_exc_for(ValueError("no text"), "fallback")
    assert exc.status_code == 400


def test_ingest_unexpected_exception(client):
    """POST /papers/ingest: unexpected error returns 500 with opaque message (#148)."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.routers.papers.hash_file", side_effect=RuntimeError("disk error")):
        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("test.pdf", BytesIO(pdf_content), "application/pdf")},
        )
    # RuntimeError is classified as internal error (500); detail must NOT contain the raw error.
    assert response.status_code == 500
    assert "disk error" not in response.json()["detail"]


def test_ingest_file_too_large_returns_413(client):
    """POST /papers/ingest returns 413 when file exceeds max_upload_mb limit."""
    with patch.object(get_settings(), "max_upload_mb", 0):
        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("big.pdf", BytesIO(b"X"), "application/pdf")},
        )
    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()


def test_ingest_file_at_limit_is_accepted(client):
    """POST /papers/ingest accepts a file exactly at the size limit."""
    pdf_content = create_minimal_pdf()
    limit_mb = len(pdf_content) // (1024 * 1024) + 1

    with (
        patch.object(get_settings(), "max_upload_mb", limit_mb),
        patch("academic_paper.services.ingest_service.extract_text") as mock_extract,
    ):
        mock_extract.return_value = [{"page": 1, "text": "Test content"}]
        response = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("ok.pdf", BytesIO(pdf_content), "application/pdf")},
        )
    assert response.status_code == 200


def test_search_keyword_returns_real_chunk_index(client, temp_db):
    """Regression (#131): keyword mode must return the real chunk_index, not always 0."""
    conn = get_connection(temp_db)
    paper_id = save_paper(conn, "kw.pdf", "hash-kw-idx", title="KW")
    update_paper_status(conn, paper_id, "indexed")
    save_chunks(
        conn,
        paper_id,
        [
            {
                "text": "intro alpha term",
                "page_start": 1,
                "page_end": 1,
                "chunk_index": 0,
                "qdrant_id": "kw-0",
                "token_count": 3,
            },
            {
                "text": "later alpha section appears again",
                "page_start": 5,
                "page_end": 5,
                "chunk_index": 7,
                "qdrant_id": "kw-1",
                "token_count": 5,
            },
        ],
    )
    conn.close()

    resp = client.get("/search?q=alpha&mode=keyword&limit=10")
    assert resp.status_code == 200
    results = resp.json()["results"]
    by_qdrant = {r["chunk_index"]: r for r in results}
    # Both chunks match "alpha"; the second must report chunk_index 7 (not 0).
    assert {r["chunk_index"] for r in results} == {0, 7}
    assert by_qdrant[7]["page_start"] == 5


def test_ingest_non_pdf_returns_415(client):
    """Regression (#138): non-PDF bytes are rejected with 415 before extraction."""
    response = client.post(
        "/papers/ingest",
        files={"file": ("fake.pdf", BytesIO(b"<html>rate limited</html>"), "application/pdf")},
    )
    assert response.status_code == 415
    assert "Not a PDF" in response.json()["detail"]


def test_ingest_empty_body_returns_415(client):
    """An empty upload has no %PDF- header and is rejected with 415."""
    response = client.post(
        "/papers/ingest",
        files={"file": ("empty.pdf", BytesIO(b""), "application/pdf")},
    )
    assert response.status_code == 415


def test_ingest_failed_paper_can_be_reingest(client):
    """Regression (#145): a paper stuck in 'failed' status can be re-uploaded."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Retry content"}]

        # First upload fails at embedding (503 = upstream down)
        client.app.state.embedder.embed = AsyncMock(side_effect=httpx.ConnectError("embed down"))
        r1 = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("retry.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert r1.status_code == 503

        # Second upload of same PDF should succeed (not 409) once embedding is back
        client.app.state.embedder.embed = AsyncMock(return_value=[[0.1] * 768])
        r2 = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("retry.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert r2.status_code == 200, r2.json()


def test_ingest_indexed_paper_still_409(client):
    """Successfully indexed paper still returns 409 on duplicate upload (#145)."""
    pdf_content = create_minimal_pdf()

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Already indexed"}]

        r1 = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("dup.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/papers/ingest?wait=true",
            files={"file": ("dup.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert r2.status_code == 409


def test_ingest_concurrent_same_pdf_pending_returns_409(client):
    """Regression (#496): a 2nd upload of a PDF whose ingest is still running gets 409
    and must not delete the pending row or trigger a compensating Qdrant delete."""
    import threading

    pdf_content = create_minimal_pdf()
    embed_started = threading.Event()
    release = threading.Event()

    async def slow_embed(*args, **kwargs):
        embed_started.set()
        await asyncio.to_thread(release.wait, 10)
        return [[0.1] * 768]

    with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
        mock_extract.return_value = [{"page": 1, "text": "Concurrent content"}]
        client.app.state.embedder.embed = slow_embed

        first = client.post(
            "/papers/ingest",
            files={"file": ("same.pdf", BytesIO(pdf_content), "application/pdf")},
        )
        assert first.status_code == 202
        paper_id = first.json()["paper_id"]
        assert embed_started.wait(10), "first ingest never reached embedding"

        try:
            second = client.post(
                "/papers/ingest",
                files={"file": ("same.pdf", BytesIO(pdf_content), "application/pdf")},
            )
            assert second.status_code == 409
            assert "being ingested" in second.json()["detail"].lower()
            assert client.get(f"/papers/{paper_id}").json()["status"] == "pending"
        finally:
            release.set()

        job = _wait_for_job(client, first.json()["job_id"])

    assert job["status"] == "done"
    assert client.get(f"/papers/{paper_id}").json()["status"] == "indexed"
    client.app.state.vector_store.adelete_by_paper_id.assert_not_called()


def test_write_endpoints_require_api_key_when_configured(client, temp_db):
    """Regression (#146): write endpoints return 401 when API_KEY is set and key missing."""
    with patch.object(get_settings(), "api_key", "secret-key"):
        # No key → 401
        r = client.post(
            "/papers/ingest",
            files={"file": ("a.pdf", BytesIO(create_minimal_pdf()), "application/pdf")},
        )
        assert r.status_code == 401

        # Wrong key → 401
        r2 = client.post(
            "/papers/ingest",
            files={"file": ("a.pdf", BytesIO(create_minimal_pdf()), "application/pdf")},
            headers={"X-API-Key": "wrong"},
        )
        assert r2.status_code == 401

        # Correct key → proceeds past auth (may fail later, but not 401)
        with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
            mock_extract.return_value = [{"page": 1, "text": "Auth test"}]
            r3 = client.post(
                "/papers/ingest?wait=true",
                files={"file": ("b.pdf", BytesIO(create_minimal_pdf()), "application/pdf")},
                headers={"X-API-Key": "secret-key"},
            )
        assert r3.status_code != 401


def test_non_ascii_api_key_header_rejected_with_401_not_500(client):
    """Regression (#425): a non-ASCII X-API-Key must fail auth (401), not crash hmac.compare_digest (500).

    hmac.compare_digest raises TypeError comparing str with non-ASCII characters;
    Starlette decodes headers as latin-1, so a client can send one byte >0x7f and
    turn an auth failure into an unhandled 500 unless the comparison is done in bytes.
    """
    with patch.object(get_settings(), "api_key", "secret-key"):
        r = client.get("/papers", headers={b"x-api-key": "caf\xe9".encode("latin-1")})
        assert r.status_code == 401


def test_write_endpoints_pass_without_api_key_when_unconfigured(client):
    """When API_KEY is empty (default), write endpoints accept requests without key."""
    with patch.object(get_settings(), "api_key", ""):
        with patch("academic_paper.services.ingest_service.extract_text") as mock_extract:
            mock_extract.return_value = [{"page": 1, "text": "No auth needed"}]
            r = client.post(
                "/papers/ingest?wait=true",
                files={"file": ("c.pdf", BytesIO(create_minimal_pdf()), "application/pdf")},
            )
        assert r.status_code != 401


def test_read_endpoints_require_api_key_when_configured(client, temp_db):
    """Regression (#241): read endpoints (list/detail/summary/search) also return 401
    when API_KEY is set and the key is missing or wrong — the read side must not be
    an unauthenticated hole while write/job endpoints are gated (#190)."""
    with patch.object(get_settings(), "api_key", "secret-key"):
        assert client.get("/papers").status_code == 401
        assert client.get("/papers", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/papers", headers={"X-API-Key": "secret-key"}).status_code == 200

        assert client.get("/papers/1").status_code == 401
        assert client.get("/papers/1", headers={"X-API-Key": "secret-key"}).status_code in (200, 404)

        assert client.get("/papers/1/summary").status_code == 401
        assert client.get("/papers/1/summary", headers={"X-API-Key": "secret-key"}).status_code in (200, 404)

        assert client.get("/search?q=alpha").status_code == 401
        assert client.get("/search?q=alpha", headers={"X-API-Key": "secret-key"}).status_code != 401


def test_metrics_requires_api_key_when_configured(client):
    """Regression (#299): /metrics is added by Instrumentator.expose() rather than a
    hand-written route, so it previously fell outside the "API_KEY set → all endpoints
    require auth" boundary and leaked per-path request counters/latency histograms."""
    with patch.object(get_settings(), "api_key", "secret-key"):
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/metrics", headers={"X-API-Key": "secret-key"}).status_code == 200


def test_metrics_pass_without_api_key_when_unconfigured(client):
    """When API_KEY is empty (default), /metrics remains publicly reachable."""
    with patch.object(get_settings(), "api_key", ""):
        assert client.get("/metrics").status_code == 200


def test_read_endpoints_pass_without_api_key_when_unconfigured(client):
    """When API_KEY is empty (default), read endpoints accept requests without key."""
    with patch.object(get_settings(), "api_key", ""):
        assert client.get("/papers").status_code != 401
        assert client.get("/papers/1").status_code != 401
        assert client.get("/papers/1/summary").status_code != 401
        assert client.get("/search?q=alpha").status_code != 401


def test_summaries_and_stats_require_api_key_when_configured(client):
    """Regression (#261): /summaries and /stats were missing dependencies=[Depends(require_scope())],
    leaving an unauthenticated hole while equally or less sensitive read endpoints were gated."""
    with patch.object(get_settings(), "api_key", "secret-key"):
        assert client.get("/summaries").status_code == 401
        assert client.get("/summaries", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/summaries", headers={"X-API-Key": "secret-key"}).status_code != 401

        assert client.get("/stats").status_code == 401
        assert client.get("/stats", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/stats", headers={"X-API-Key": "secret-key"}).status_code != 401


@pytest.fixture(autouse=True)
def _auth_disabled_by_default():
    """Existing tests run without an API key; opt out of the fail-closed startup check (#646)."""
    with patch.object(get_settings(), "auth_disabled", True):
        yield


def _lifespan_client(temp_db):
    """Build a real TestClient (runs lifespan) with I/O services mocked out,
    mirroring the `client` fixture but as a plain context manager so callers
    can control caplog capture around the startup event."""
    mock_embedder = MagicMock()
    mock_embedder.embed = AsyncMock(return_value=[[0.1] * 768])
    mock_qdrant = MagicMock()
    mock_qdrant.aupsert = AsyncMock(return_value=None)
    mock_qdrant.asearch = AsyncMock(return_value=[])
    mock_qdrant.adelete_by_paper_id = AsyncMock(return_value=None)
    mock_qdrant.aensure_collection = AsyncMock(return_value=None)
    mock_qdrant.aclose = AsyncMock(return_value=None)
    mock_qdrant.aping = AsyncMock(return_value=None)
    mock_qdrant.count_points = MagicMock(return_value=0)
    return (
        patch.object(get_settings(), "academic_db", temp_db),
        patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
        patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
    )


def test_startup_warns_when_api_key_unset(capsys, temp_db):
    """Regression (#241): lifespan logs an explicit warning when API_KEY is empty so
    an accidentally-unauthenticated deployment isn't silently invisible at startup.

    configure_logging() replaces root handlers with a stdout JSON handler (removing
    caplog's), so the startup log is asserted via captured stdout instead of caplog.
    """
    p1, p2, p3 = _lifespan_client(temp_db)
    with patch.object(get_settings(), "api_key", ""), patch.object(get_settings(), "auth_disabled", True), p1, p2, p3:
        with TestClient(app):
            pass

    assert "AUTH_DISABLED=true" in capsys.readouterr().out


def test_startup_refused_when_no_api_key_and_auth_not_disabled(temp_db):
    """Regression (#646): empty API_KEY/API_KEYS without AUTH_DISABLED must fail closed."""
    p1, p2, p3 = _lifespan_client(temp_db)
    with (
        patch.object(get_settings(), "api_key", ""),
        patch.object(get_settings(), "api_keys", ""),
        patch.object(get_settings(), "auth_disabled", False),
        p1,
        p2,
        p3,
    ):
        with pytest.raises(RuntimeError, match="AUTH_DISABLED"):
            with TestClient(app):
                pass


def test_startup_ok_with_api_keys_only(capsys, temp_db):
    p1, p2, p3 = _lifespan_client(temp_db)
    with (
        patch.object(get_settings(), "api_key", ""),
        patch.object(get_settings(), "api_keys", "k1"),
        patch.object(get_settings(), "auth_disabled", False),
        p1,
        p2,
        p3,
    ):
        with TestClient(app):
            pass
    assert "AUTH_DISABLED=true" not in capsys.readouterr().out


def test_startup_no_warning_when_api_key_set(capsys, temp_db):
    """No spurious warning when API_KEY is configured."""
    p1, p2, p3 = _lifespan_client(temp_db)
    with patch.object(get_settings(), "api_key", "secret-key"), p1, p2, p3:
        with TestClient(app):
            pass

    assert "AUTH_DISABLED=true" not in capsys.readouterr().out


# --- lifespan graceful shutdown tests (#502) ---


def _run_shutdown_with_task(temp_db, coro_factory, monkeypatch):
    """Start the app, register a task built by coro_factory on the app loop, close the client."""
    monkeypatch.setattr("academic_paper.server.INGEST_SHUTDOWN_TIMEOUT_S", 0.1)
    p1, p2, p3 = _lifespan_client(temp_db)
    holder = {}
    with patch.object(get_settings(), "api_key", "secret-key"), p1, p2, p3:
        with TestClient(app) as client:

            async def _register():
                task = asyncio.get_running_loop().create_task(coro_factory())
                app.state.active_ingest_tasks.add(task)
                holder["task"] = task

            client.portal.call(_register)
    return holder["task"]


def test_shutdown_cancels_unfinished_ingest_task(capsys, temp_db, monkeypatch):
    """A task that never finishes is cancelled once the shutdown timeout elapses."""
    start = time.monotonic()
    task = _run_shutdown_with_task(temp_db, asyncio.Event().wait, monkeypatch)

    assert task.cancelled()
    assert "did not finish in 30s; cancelling" in capsys.readouterr().out
    assert time.monotonic() - start < 5


def test_shutdown_lets_fast_ingest_task_finish(capsys, temp_db, monkeypatch):
    """A task that completes in time is not cancelled and no timeout warning is logged."""

    async def _quick():
        return "done"

    task = _run_shutdown_with_task(temp_db, _quick, monkeypatch)

    assert task.done() and not task.cancelled()
    assert task.result() == "done"
    assert "did not finish in 30s" not in capsys.readouterr().out


def test_lifespan_awaits_llm_aclose_on_shutdown(temp_db):
    """Shutdown awaits app.state.llm.aclose() (#498)."""
    mock_llm = MagicMock()
    mock_llm.aclose = AsyncMock()
    p1, p2, p3 = _lifespan_client(temp_db)
    with (
        patch.object(get_settings(), "llm_provider", "gemini"),
        patch("academic_paper.server.get_llm_client", return_value=mock_llm),
        patch("academic_paper.server.RAGSummarizer"),
        p1,
        p2,
        p3,
    ):
        with TestClient(app):
            pass

    mock_llm.aclose.assert_awaited_once()


def test_lifespan_llm_provider_none(temp_db):
    """LLM_PROVIDER=none starts and stops cleanly with no LLM/summarizer (#498)."""
    p1, p2, p3 = _lifespan_client(temp_db)
    with patch.object(get_settings(), "llm_provider", "none"), p1, p2, p3:
        with TestClient(app) as c:
            assert c.app.state.llm is None
            assert c.app.state.summarizer is None


def test_lifespan_injected_ollama_client_closed_exactly_once(temp_db):
    """The lifespan-created ollama client is injected, closed once by the lifespan, not by llm.aclose() (#498)."""
    http = MagicMock(spec=httpx.AsyncClient)
    http.aclose = AsyncMock()
    p1, p2, p3 = _lifespan_client(temp_db)
    with (
        patch.object(get_settings(), "llm_provider", "ollama"),
        patch("academic_paper.server.httpx.AsyncClient", return_value=http),
        p1,
        p2,
        p3,
    ):
        with TestClient(app) as c:
            assert c.app.state.llm._client is http

    # embed_client is also created via the patched AsyncClient, so it shares this mock;
    # one close each (embed + ollama) = 2, never 3 (no extra close from llm.aclose()).
    assert http.aclose.await_count == 2


# --- _cleanup_orphaned_ingests tests (#194) ---


@pytest.mark.anyio
async def test_cleanup_orphaned_ingests_no_stuck_papers(temp_db):
    """_cleanup_orphaned_ingests does nothing when no papers are stuck."""
    mock_app = MagicMock()
    mock_qdrant = MagicMock()
    mock_qdrant.adelete_by_paper_id = AsyncMock()
    mock_app.state.vector_store = mock_qdrant

    with patch.object(get_settings(), "academic_db", temp_db):
        await _cleanup_orphaned_ingests(mock_app)

    mock_qdrant.adelete_by_paper_id.assert_not_called()


@pytest.mark.anyio
async def test_cleanup_orphaned_ingests_cleans_stuck_paper(temp_db):
    """_cleanup_orphaned_ingests deletes Qdrant vectors and marks papers failed."""
    conn = get_connection(temp_db)
    paper_id = save_paper(conn, "stuck.pdf", "hash_stuck")
    conn.execute("UPDATE papers SET status = 'pending' WHERE id = ?", (paper_id,))
    conn.commit()
    conn.close()

    mock_app = MagicMock()
    mock_qdrant = MagicMock()
    mock_qdrant.adelete_by_paper_id = AsyncMock()
    mock_app.state.vector_store = mock_qdrant

    with patch.object(get_settings(), "academic_db", temp_db):
        await _cleanup_orphaned_ingests(mock_app)

    mock_qdrant.adelete_by_paper_id.assert_called_once_with(paper_id)

    updated = get_connection(temp_db).execute("SELECT status FROM papers WHERE id = ?", (paper_id,)).fetchone()
    assert updated["status"] == "failed"


@pytest.mark.anyio
async def test_cleanup_orphaned_ingests_marks_failed_when_qdrant_delete_raises(temp_db, caplog):
    """Qdrant delete failure is logged but every pending paper still becomes 'failed' (#502)."""
    conn = get_connection(temp_db)
    paper_ids = [save_paper(conn, f"stuck{i}.pdf", f"hash_stuck_{i}") for i in range(2)]
    conn.execute("UPDATE papers SET status = 'pending'")
    conn.commit()
    conn.close()

    mock_app = MagicMock()
    mock_qdrant = MagicMock()
    mock_qdrant.adelete_by_paper_id = AsyncMock(side_effect=RuntimeError("qdrant down"))
    mock_app.state.vector_store = mock_qdrant

    with patch.object(get_settings(), "academic_db", temp_db), caplog.at_level(logging.WARNING):
        await _cleanup_orphaned_ingests(mock_app)  # must not raise

    assert mock_qdrant.adelete_by_paper_id.await_count == len(paper_ids)
    check = get_connection(temp_db)
    statuses = [
        check.execute("SELECT status FROM papers WHERE id = ?", (pid,)).fetchone()["status"] for pid in paper_ids
    ]
    check.close()
    assert statuses == ["failed", "failed"]
    assert caplog.text.count("Qdrant compensation delete failed") == len(paper_ids)


@pytest.mark.anyio
async def test_cleanup_orphaned_ingests_handles_db_error_non_fatal():
    """_cleanup_orphaned_ingests swallows DB errors (non-fatal startup)."""
    mock_app = MagicMock()
    mock_app.state.vector_store = MagicMock()

    with patch("academic_paper.server.db_connection", side_effect=Exception("db down")):
        await _cleanup_orphaned_ingests(mock_app)  # must not raise


def test_search_q_rejects_over_max_length(client):
    """Regression (#301): q beyond max_length=1000 is rejected with 422 before reaching search logic."""
    resp = client.get("/search", params={"q": "a" * 1001})
    assert resp.status_code == 422


def test_search_q_accepts_max_length(client, temp_db):
    """q at the max_length boundary (1000 chars) is still accepted."""
    resp = client.get("/search", params={"q": "a" * 1000, "mode": "keyword"})
    assert resp.status_code == 200


def test_run_ingest_unlinks_tmpfile_when_job_missing(tmp_path):
    """run_ingest owns tmp cleanup even when the job is gone (early return) (#454)."""
    import asyncio

    from academic_paper.jobs import job_store
    from academic_paper.services.ingest_service import run_ingest

    pdf = tmp_path / "leak.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    asyncio.run(
        run_ingest(
            "no-such-job",
            str(pdf),
            1,
            "h",
            "f.pdf",
            embedder=MagicMock(),
            vector_store=MagicMock(),
            job_store=job_store,
        )
    )
    assert not pdf.exists()


def test_run_ingest_unlinks_tmpfile_when_persist_fails(tmp_path):
    """A failing initial job persist must not leak the temp PDF (#454)."""
    import asyncio

    from academic_paper.jobs import job_store
    from academic_paper.services.ingest_service import run_ingest

    pdf = tmp_path / "leak2.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    job = MagicMock()
    with (
        patch("academic_paper.server.job_store.get", return_value=job),
        patch("academic_paper.server.job_store.persist", AsyncMock(side_effect=RuntimeError("db"))),
    ):
        # persist 失敗はログ化して握る (#725)。例外は伝播せず、tmp も消える。
        asyncio.run(
            run_ingest(
                "j", str(pdf), 1, "h", "f.pdf", embedder=MagicMock(), vector_store=MagicMock(), job_store=job_store
            )
        )
    assert not pdf.exists()


# --- scope separation per route (#627, parent #355) ---

_SCOPED_ROUTES = [
    ("post", "/papers/ingest", "ingest"),
    ("get", "/papers", "read"),
    ("get", "/papers/p1", "read"),
    ("get", "/papers/p1/summary", "read"),
    ("get", "/summaries", "read"),
    ("get", "/search?q=x", "read"),
    ("get", "/stats", "read"),
    ("get", "/jobs", "read"),
    ("get", "/jobs/j1", "read"),
    ("post", "/papers/p1/summary", "admin"),
    ("post", "/papers/p1/score", "admin"),
    ("post", "/papers/score-all", "admin"),
    ("post", "/jobs/summarize-all", "admin"),
    ("get", "/metrics", "admin"),
]


@pytest.mark.parametrize(("method", "path", "scope"), _SCOPED_ROUTES)
def test_ingest_key_scope_per_route(client, method, path, scope):
    with (
        patch.object(get_settings(), "api_key", "full-key"),
        patch.object(get_settings(), "api_keys", ""),
        patch.object(get_settings(), "ingest_api_key", "ing-key"),
    ):
        r = getattr(client, method)(path, headers={"X-API-Key": "ing-key"})
        if scope == "ingest":
            assert r.status_code not in (401, 403)
        else:
            assert r.status_code == 403


@pytest.mark.parametrize(("method", "path", "scope"), _SCOPED_ROUTES)
def test_full_key_and_bad_key_per_route(client, method, path, scope):
    with (
        patch.object(get_settings(), "api_key", "full-key"),
        patch.object(get_settings(), "api_keys", ""),
        patch.object(get_settings(), "ingest_api_key", "ing-key"),
    ):
        assert getattr(client, method)(path, headers={"X-API-Key": "full-key"}).status_code not in (401, 403)
        assert getattr(client, method)(path, headers={"X-API-Key": "bad"}).status_code == 401
        assert getattr(client, method)(path).status_code == 401


def test_docs_endpoints_disabled_by_default_648():
    """#648: /docs, /redoc, /openapi.json are 404 unless ENABLE_DOCS=true."""
    client = TestClient(app)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path
    assert app.docs_url is None and app.redoc_url is None and app.openapi_url is None


def test_docs_kwargs_enable_docs_648():
    """#648: ENABLE_DOCS=true leaves the FastAPI defaults; false disables all three."""
    from academic_paper.server import _docs_kwargs

    assert _docs_kwargs(True) == {}
    assert _docs_kwargs(False) == {"docs_url": None, "redoc_url": None, "openapi_url": None}


def test_every_route_is_covered_by_the_scope_tests():
    """A new endpoint must be added to _SCOPED_ROUTES (or consciously exempted here), else it ships unauthenticated.

    The scope tests above are a hand-written list; this keeps the list complete (#355).
    """
    import re

    from academic_paper.server import app

    exempt = {("get", "/health")}  # liveness probe, unauthenticated by design (#195)
    covered = [(m, re.sub(r"\?.*$", "", p)) for m, p, _ in _SCOPED_ROUTES]

    def _is_covered(method: str, template: str) -> bool:
        rx = re.compile("^" + re.sub(r"\\\{[^}]+\\\}", "[^/]+", re.escape(template)) + "$")
        return any(m == method and rx.match(p) for m, p in covered)

    missing = [
        (method, path)
        for path, ops in app.openapi()["paths"].items()
        for method in ops
        if (method, path) not in exempt and not _is_covered(method, path)
    ]
    assert missing == [], f"routes without a scope test (add to _SCOPED_ROUTES): {missing}"
