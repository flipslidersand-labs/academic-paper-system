"""Gap-filling tests for Qdrant compensation on ingest failure (#676).

Complements test_ingest_service.py / test_ingest_compensation.py: exact delete
counts, original-exception precedence + error log when compensation fails, and
wait=true failing before the DB write (embed error).
"""

import asyncio
import logging
import sqlite3
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import anyio.from_thread
import httpx
import pytest
from fastapi.testclient import TestClient

from academic_paper.config import get_settings
from academic_paper.jobs import Job, job_store
from academic_paper.server import app
from academic_paper.services import ingest_service as svc

PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n"
_PAGES = [{"page": 1, "text": "hello world"}]


def _deps():
    embedder = MagicMock()
    embedder.embed = AsyncMock(return_value=[[0.1, 0.2]])
    store = MagicMock()
    store.aensure_collection = AsyncMock()
    store.aupsert = AsyncMock()
    store.adelete_by_paper_id = AsyncMock()
    return embedder, store


def _run_pipeline(store, embedder):
    async def go():
        return await svc.ingest_pipeline("/x.pdf", 3, "h", "f.pdf", embedder=embedder, vector_store=store)

    return asyncio.run(go())


def _run_ingest_and_wait(store, embedder):
    async def go():
        return await svc.ingest_and_wait("/x.pdf", 3, "h", "f.pdf", embedder=embedder, vector_store=store)

    return asyncio.run(go())


def test_pipeline_save_chunks_failure_does_not_delete_in_pipeline():
    # The caller owns compensation (#1033); the pipeline only re-raises the original error.
    embedder, store = _deps()
    err = sqlite3.OperationalError("locked")
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks", side_effect=err),
        pytest.raises(sqlite3.OperationalError) as ei,
    ):
        _run_pipeline(store, embedder)
    assert ei.value is err
    store.adelete_by_paper_id.assert_not_called()


def test_ingest_and_wait_save_chunks_failure_deletes_once_and_reraises_original():
    embedder, store = _deps()
    err = sqlite3.OperationalError("locked")
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks", side_effect=err),
        patch.object(svc, "mark_paper_failed", AsyncMock()),
        pytest.raises(sqlite3.OperationalError) as ei,
    ):
        _run_ingest_and_wait(store, embedder)
    assert ei.value is err
    store.adelete_by_paper_id.assert_awaited_once_with(3)


def test_ingest_and_wait_update_status_failure_deletes_once():
    embedder, store = _deps()
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks"),
        patch.object(svc, "update_paper_status", side_effect=sqlite3.OperationalError("locked")),
        pytest.raises(sqlite3.OperationalError),
    ):
        _run_ingest_and_wait(store, embedder)
    store.adelete_by_paper_id.assert_awaited_once_with(3)


def test_run_ingest_db_write_failure_deletes_once(tmp_path):
    embedder, store = _deps()
    job = Job(id="j", status="pending", kind="ingest")
    job_store_mock = MagicMock()
    job_store_mock.get = MagicMock(return_value=job)
    job_store_mock.persist = AsyncMock()
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")

    async def go():
        await svc.run_ingest(
            "j", str(pdf), 3, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=job_store_mock
        )

    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks", side_effect=sqlite3.OperationalError("locked")),
        patch.object(svc, "mark_paper_failed", AsyncMock()),
    ):
        asyncio.run(go())
    assert job.status == "failed"
    store.adelete_by_paper_id.assert_awaited_once_with(3)


def test_compensation_failure_keeps_original_exception_and_logs(caplog):
    embedder, store = _deps()
    store.adelete_by_paper_id.side_effect = RuntimeError("qdrant down")
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks", side_effect=sqlite3.OperationalError("locked")),
        patch.object(svc, "mark_paper_failed", AsyncMock()),
        caplog.at_level(logging.ERROR, logger=svc.logger.name),
        pytest.raises(sqlite3.OperationalError, match="locked"),
    ):
        _run_ingest_and_wait(store, embedder)
    store.adelete_by_paper_id.assert_awaited_once_with(3)
    assert any(
        "compensation delete failed" in r.getMessage()
        and "paper_id=3" in r.getMessage()
        and "qdrant down" in r.getMessage()
        for r in caplog.records
    )


def test_pipeline_embed_failure_does_not_touch_db_or_delete_in_pipeline():
    # Failures before the DB write are compensated by the caller, not the pipeline.
    embedder, store = _deps()
    embedder.embed.side_effect = httpx.ConnectError("down")
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "save_chunks") as save,
        pytest.raises(httpx.ConnectError),
    ):
        _run_pipeline(store, embedder)
    save.assert_not_called()
    store.adelete_by_paper_id.assert_not_called()


@pytest.fixture
def client(temp_db):
    with (
        patch.object(get_settings(), "academic_db", temp_db),
        patch.object(get_settings(), "api_key", ""),
    ):
        mock_embedder = MagicMock()
        mock_embedder.embed = AsyncMock(return_value=[[0.1] * 768])
        mock_qdrant = MagicMock()
        mock_qdrant.aupsert = AsyncMock(return_value=None)
        mock_qdrant.aensure_collection = AsyncMock(return_value=None)
        mock_qdrant.adelete_by_paper_id = AsyncMock(return_value=None)
        with (
            patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
            patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
            anyio.from_thread.start_blocking_portal() as portal,
        ):
            c = TestClient(app)
            c.portal = portal
            c.app.state.embedder = mock_embedder
            c.app.state.vector_store = mock_qdrant
            job_store._db_path = temp_db
            yield c


def _post_wait(client):
    return client.post(
        "/papers/ingest?wait=true",
        files={"file": ("gap.pdf", BytesIO(PDF), "application/pdf")},
    )


def test_wait_true_embed_failure_compensates_marks_failed_and_maps_503(client):
    client.app.state.embedder.embed.side_effect = httpx.ConnectError("embedding-svc down")
    delete = client.app.state.vector_store.adelete_by_paper_id
    with patch("academic_paper.services.ingest_service.extract_text", return_value=_PAGES):
        resp = _post_wait(client)
    assert resp.status_code == 503
    assert "embedding-svc" not in resp.json()["detail"]
    delete.assert_awaited_once()
    paper_id = delete.await_args.args[0]
    assert client.get(f"/papers/{paper_id}").json()["status"] == "failed"
    client.app.state.vector_store.aupsert.assert_not_called()


def test_wait_true_embed_failure_with_delete_failure_keeps_original_status(client, caplog):
    client.app.state.embedder.embed.side_effect = httpx.ConnectError("embedding-svc down")
    client.app.state.vector_store.adelete_by_paper_id.side_effect = RuntimeError("qdrant down")
    with patch("academic_paper.services.ingest_service.extract_text", return_value=_PAGES):
        with caplog.at_level(logging.ERROR):
            resp = _post_wait(client)
    assert resp.status_code == 503  # original error wins, not the delete failure
    assert any("compensation delete failed" in r.getMessage() for r in caplog.records)


def test_async_job_create_failure_marks_paper_failed_and_allows_reupload(client):
    # #719: failure after save_paper but before the background task starts must not leave a pending orphan.
    with patch.object(job_store, "create", side_effect=RuntimeError("jobs db down")):
        resp = client.post(
            "/papers/ingest",
            files={"file": ("gap.pdf", BytesIO(PDF), "application/pdf")},
        )
    assert resp.status_code >= 500
    papers = client.get("/papers").json()
    items = papers["papers"] if isinstance(papers, dict) else papers
    assert [p["status"] for p in items] == ["failed"]
    with patch("academic_paper.services.ingest_service.extract_text", return_value=_PAGES):
        assert _post_wait(client).status_code == 200
