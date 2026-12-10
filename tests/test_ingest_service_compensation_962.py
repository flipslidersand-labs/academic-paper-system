"""Compensation and background start live in ingest_service, not the router (#962)."""

import asyncio
import inspect
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from academic_paper.routers import papers as papers_router
from academic_paper.services import ingest_service


def _store():
    store = MagicMock()
    store.adelete_by_paper_id = AsyncMock()
    return store


def _patch_compensation(monkeypatch):
    mark = AsyncMock()
    qdrant = AsyncMock()
    monkeypatch.setattr(ingest_service, "mark_paper_failed", mark)
    monkeypatch.setattr(ingest_service, "compensate_qdrant", qdrant)
    return mark, qdrant


def _wait(store):
    return ingest_service.ingest_and_wait("t.pdf", 7, "h", "a.pdf", embedder=None, vector_store=store)


def test_router_keeps_no_compensation_or_task_creation():
    src = inspect.getsource(papers_router)
    assert "create_task" not in src
    assert "compensate" not in src
    assert "mark_paper_failed" not in src


def test_ingest_and_wait_returns_chunks_without_compensation(monkeypatch):
    mark, qdrant = _patch_compensation(monkeypatch)
    monkeypatch.setattr(ingest_service, "ingest_pipeline", AsyncMock(return_value=4))
    assert asyncio.run(_wait(_store())) == 4
    mark.assert_not_awaited()
    qdrant.assert_not_awaited()


def test_ingest_and_wait_failure_compensates_and_reraises_original(monkeypatch):
    mark, qdrant = _patch_compensation(monkeypatch)
    boom = ValueError("bad pdf")
    monkeypatch.setattr(ingest_service, "ingest_pipeline", AsyncMock(side_effect=boom))
    store = _store()
    with pytest.raises(ValueError) as ei:
        asyncio.run(_wait(store))
    assert ei.value is boom
    mark.assert_awaited_once_with(7)
    qdrant.assert_awaited_once_with(store, 7)


def test_ingest_and_wait_cancel_compensates(monkeypatch):
    mark, qdrant = _patch_compensation(monkeypatch)
    monkeypatch.setattr(ingest_service, "ingest_pipeline", AsyncMock(side_effect=asyncio.CancelledError()))
    store = _store()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_wait(store))
    mark.assert_awaited_once_with(7)
    qdrant.assert_awaited_once_with(store, 7)


def test_ingest_and_wait_cancel_after_indexed_does_not_compensate(monkeypatch):
    mark, qdrant = _patch_compensation(monkeypatch)
    monkeypatch.setattr(
        ingest_service, "ingest_pipeline", AsyncMock(side_effect=ingest_service.CancelledAfterIndexed())
    )
    with pytest.raises(ingest_service.CancelledAfterIndexed):
        asyncio.run(_wait(_store()))
    mark.assert_not_awaited()
    qdrant.assert_not_awaited()


def _start(tmp, active, job_store):
    return ingest_service.start_background_ingest(
        tmp, 7, "h", "a.pdf", embedder=None, vector_store=_store(), job_store=job_store, active=active
    )


def test_start_background_ingest_registers_task_and_unlinks_tmp_when_done(monkeypatch, tmp_path):
    tmp = tmp_path / "x.pdf"
    tmp.write_bytes(b"%PDF-")
    job_store = MagicMock()
    job_store.create = AsyncMock(return_value=MagicMock(id="j1"))
    monkeypatch.setattr(ingest_service, "run_ingest", AsyncMock())
    active: set = set()

    async def run():
        job = await _start(str(tmp), active, job_store)
        registered = len(active)
        await asyncio.sleep(0.01)
        return job, registered

    job, registered = asyncio.run(run())
    assert job.id == "j1"
    assert registered == 1
    assert not active  # discarded on completion
    assert not os.path.exists(tmp)


def test_start_background_ingest_job_create_error_marks_failed_and_reraises(monkeypatch):
    mark, _ = _patch_compensation(monkeypatch)
    job_store = MagicMock()
    job_store.create = AsyncMock(side_effect=RuntimeError("db"))
    with pytest.raises(RuntimeError):
        asyncio.run(_start("t.pdf", set(), job_store))
    mark.assert_awaited_once_with(7)


def test_start_background_ingest_cancel_before_task_compensates(monkeypatch):
    mark, qdrant = _patch_compensation(monkeypatch)
    job_store = MagicMock()
    job_store.create = AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_start("t.pdf", set(), job_store))
    mark.assert_awaited_once_with(7)
    qdrant.assert_awaited_once()
