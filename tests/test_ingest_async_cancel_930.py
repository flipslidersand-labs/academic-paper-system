"""Async (wait=false) ingest cancelled after register_paper must not leave a pending paper (#930)."""

import asyncio
import sqlite3
from unittest.mock import AsyncMock, MagicMock

import pytest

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


def _statuses(db):
    conn = sqlite3.connect(db)
    try:
        return [r[0] for r in conn.execute("SELECT status FROM papers ORDER BY id")]
    finally:
        conn.close()


def _call(vector_store, active=None):
    return papers_router.ingest_paper(
        _Upload(), None, None, None, None, None, wait=False, embedder=None, vector_store=vector_store, active=active
    )


def test_async_ingest_cancelled_before_task_created_marks_paper_failed(temp_db, override_settings, monkeypatch):
    override_settings(academic_db=temp_db)
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    monkeypatch.setattr(papers_router.job_store, "create", AsyncMock(side_effect=asyncio.CancelledError()))

    async def run():
        with pytest.raises(asyncio.CancelledError):
            await _call(store)

    asyncio.run(run())
    assert _statuses(temp_db) == ["failed"]  # not left 'pending'

    # Re-upload of the same PDF is no longer a 409 duplicate.
    monkeypatch.setattr(papers_router.job_store, "create", AsyncMock(return_value=MagicMock(id="j1")))
    monkeypatch.setattr(ingest_service, "run_ingest", AsyncMock())

    async def again():
        resp = await _call(store)
        await asyncio.sleep(0)
        return resp

    assert asyncio.run(again()).status_code == 202


def test_async_ingest_second_cancel_during_compensation_still_marks_failed(temp_db, override_settings, monkeypatch):
    override_settings(academic_db=temp_db)
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    seen = {}
    orig_mark = ingest_service.mark_paper_failed

    async def slow_create(**kw):
        seen["create_started"].set()
        await asyncio.sleep(60)

    async def slow_mark(paper_id):
        seen["comp_started"].set()
        await asyncio.sleep(0.2)
        await orig_mark(paper_id)

    monkeypatch.setattr(papers_router.job_store, "create", slow_create)
    monkeypatch.setattr(ingest_service, "mark_paper_failed", slow_mark)

    async def run():
        seen["create_started"] = asyncio.Event()
        seen["comp_started"] = asyncio.Event()
        task = asyncio.create_task(_call(store))
        await asyncio.wait_for(seen["create_started"].wait(), 10)
        task.cancel()
        await asyncio.wait_for(seen["comp_started"].wait(), 10)
        task.cancel()  # second cancel while compensation is running
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.6)  # compensation continues in the background

    asyncio.run(run())
    assert _statuses(temp_db) == ["failed"]
