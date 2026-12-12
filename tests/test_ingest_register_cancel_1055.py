"""A cancel while waiting for register_paper must not leave a pending paper (#1055)."""

import asyncio
import sqlite3
import threading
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


def _call(vector_store):
    return papers_router.ingest_paper(
        _Upload(), None, None, None, None, None, wait=False, embedder=None, vector_store=vector_store, active=None
    )


def test_cancel_while_registering_fails_the_row_and_reupload_is_not_409(temp_db, override_settings, monkeypatch):
    override_settings(academic_db=temp_db)
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    started = threading.Event()
    release = threading.Event()
    orig_register = ingest_service.register_paper

    def slow_register(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return orig_register(*args, **kwargs)

    monkeypatch.setattr(ingest_service, "register_paper", slow_register)
    create = AsyncMock(return_value=MagicMock(id="j1"))
    monkeypatch.setattr(papers_router.job_store, "create", create)

    async def run():
        task = asyncio.create_task(_call(store))
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.05)  # the cancel is pending: the thread has not committed yet
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert _statuses(temp_db) == ["failed"]  # not left 'pending'
    create.assert_not_called()

    # Re-upload of the same PDF is no longer a 409 duplicate.
    monkeypatch.setattr(ingest_service, "register_paper", orig_register)
    monkeypatch.setattr(ingest_service, "run_ingest", AsyncMock())

    async def again():
        resp = await _call(store)
        await asyncio.sleep(0)
        return resp

    assert asyncio.run(again()).status_code == 202


def test_duplicate_while_registering_still_maps_to_409(temp_db, override_settings, monkeypatch):
    override_settings(academic_db=temp_db)
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    monkeypatch.setattr(papers_router.job_store, "create", AsyncMock(return_value=MagicMock(id="j1")))
    monkeypatch.setattr(ingest_service, "run_ingest", AsyncMock())

    async def twice():
        assert (await _call(store)).status_code == 202
        await asyncio.sleep(0)
        with pytest.raises(papers_router.HTTPException) as exc:
            await _call(store)
        return exc.value.status_code

    assert asyncio.run(twice()) == 409
