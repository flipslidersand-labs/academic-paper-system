"""wait=true ingest cancelled mid-pipeline must fail the paper and compensate (#852)."""

import asyncio
import logging
import sqlite3
from unittest.mock import AsyncMock, MagicMock

import pytest

from academic_paper.db import db_connection, update_paper_status
from academic_paper.routers import papers as papers_router
from academic_paper.services import ingest_service

PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n"


class _Upload:
    size = None
    filename = "a.pdf"

    def __init__(self):
        self._data = PDF

    async def read(self, n=-1):
        data, self._data = self._data, b""
        return data


def _status(db, paper_id):
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT status FROM papers WHERE id = ?", (paper_id,)).fetchone()[0]
    finally:
        conn.close()


def _call(vector_store):
    return papers_router.ingest_paper(
        _Upload(), None, None, None, None, None, wait=True, embedder=None, vector_store=vector_store, active=None
    )


def test_cancelled_wait_ingest_marks_failed_compensates_and_allows_reupload(temp_db, override_settings, monkeypatch):
    override_settings(academic_db=temp_db)
    started = asyncio.Event
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    seen = {}

    async def hang(tmp_path, paper_id, *a, **kw):
        seen["paper_id"] = paper_id
        seen["started"].set()
        await asyncio.sleep(60)

    monkeypatch.setattr(ingest_service, "ingest_pipeline", hang)

    async def run():
        seen["started"] = started()
        task = asyncio.create_task(_call(store))
        waiter = asyncio.create_task(seen["started"].wait())
        await asyncio.wait({task, waiter}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
        assert seen["started"].is_set(), "pipeline never started"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert _status(temp_db, seen["paper_id"]) == "failed"
    store.adelete_by_paper_id.assert_awaited_once_with(seen["paper_id"])

    # Re-upload of the same PDF is no longer a 409 duplicate.
    monkeypatch.setattr(ingest_service, "ingest_pipeline", AsyncMock(return_value=1))
    result = asyncio.run(_call(store))
    assert result["status"] == "indexed"


def test_second_cancel_during_compensation_still_fails_paper_and_deletes_qdrant(
    temp_db, override_settings, monkeypatch
):
    override_settings(academic_db=temp_db)
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    seen = {}
    orig_mark = ingest_service.mark_paper_failed

    async def hang(tmp_path, paper_id, *a, **kw):
        seen["paper_id"] = paper_id
        seen["started"].set()
        await asyncio.sleep(60)

    async def slow_mark(paper_id):
        seen["comp_started"].set()
        await asyncio.sleep(0.2)
        await orig_mark(paper_id)

    monkeypatch.setattr(ingest_service, "ingest_pipeline", hang)
    monkeypatch.setattr(ingest_service, "mark_paper_failed", slow_mark)

    async def run():
        seen["started"] = asyncio.Event()
        seen["comp_started"] = asyncio.Event()
        task = asyncio.create_task(_call(store))
        await asyncio.wait_for(seen["started"].wait(), 10)
        task.cancel()
        await asyncio.wait_for(seen["comp_started"].wait(), 10)
        task.cancel()  # second cancel while compensation is running
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.6)  # compensation continues in the background

    asyncio.run(run())
    assert _status(temp_db, seen["paper_id"]) == "failed"
    store.adelete_by_paper_id.assert_awaited_once_with(seen["paper_id"])


def test_wait_ingest_cancelled_after_indexed_keeps_paper_indexed(temp_db, override_settings, monkeypatch):
    """#925: cancel after the DB write committed must not fail the paper or delete its Qdrant points."""
    override_settings(academic_db=temp_db)
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    mark_failed = AsyncMock()
    monkeypatch.setattr(ingest_service, "mark_paper_failed", mark_failed)
    seen = {}

    async def indexed_then_cancelled(tmp_path, paper_id, *a, **kw):
        seen["paper_id"] = paper_id
        with db_connection(temp_db) as conn:
            update_paper_status(conn, paper_id, "indexed")
        raise ingest_service.CancelledAfterIndexed()

    monkeypatch.setattr(ingest_service, "ingest_pipeline", indexed_then_cancelled)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_call(store))

    assert _status(temp_db, seen["paper_id"]) == "indexed"
    mark_failed.assert_not_awaited()
    store.adelete_by_paper_id.assert_not_awaited()


def test_wait_ingest_plain_cancel_still_compensates(temp_db, override_settings, monkeypatch):
    """Contrast for #925: a plain CancelledError (no committed write) is still compensated."""
    override_settings(academic_db=temp_db)
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    seen = {}

    async def cancelled(tmp_path, paper_id, *a, **kw):
        seen["paper_id"] = paper_id
        raise asyncio.CancelledError()

    monkeypatch.setattr(ingest_service, "ingest_pipeline", cancelled)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_call(store))

    assert _status(temp_db, seen["paper_id"]) == "failed"
    store.adelete_by_paper_id.assert_awaited_once_with(seen["paper_id"])


def test_cancel_propagates_and_logs_error_when_compensation_raises(temp_db, override_settings, monkeypatch, caplog):
    override_settings(academic_db=temp_db)
    store = MagicMock()
    seen = {}

    async def hang(*a, **kw):
        seen["started"].set()
        await asyncio.sleep(60)

    monkeypatch.setattr(ingest_service, "ingest_pipeline", hang)
    monkeypatch.setattr(ingest_service, "mark_paper_failed", AsyncMock(side_effect=RuntimeError("db down")))
    monkeypatch.setattr(ingest_service, "compensate_qdrant", AsyncMock(side_effect=RuntimeError("qdrant down")))

    async def run():
        seen["started"] = asyncio.Event()
        task = asyncio.create_task(_call(store))
        await asyncio.wait_for(seen["started"].wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):  # not replaced by the compensation RuntimeError
            await task

    with caplog.at_level(logging.ERROR, logger=ingest_service.logger.name):
        asyncio.run(run())
    assert any("Cancel compensation failed" in r.message and r.levelno == logging.ERROR for r in caplog.records)
