"""Unit tests for academic_paper/services/ingest_service.py (no FastAPI app booted, #615)."""

import asyncio
import functools
import os
import sqlite3
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from academic_paper.jobs import Job
from academic_paper.services import ingest_service as svc


def _sync(fn):
    """Run an async test body with asyncio.run (repo has no pytest-asyncio auto mode)."""

    @functools.wraps(fn)
    def wrapper(*a, **k):
        return asyncio.run(fn(*a, **k))

    return wrapper


_PAGES = [{"page": 1, "text": "hello world"}]


def _deps():
    embedder = MagicMock()
    embedder.embed = AsyncMock(return_value=[[0.1, 0.2]])
    store = MagicMock()
    store.aensure_collection = AsyncMock()
    store.aupsert = AsyncMock()
    store.adelete_by_paper_id = AsyncMock()
    return embedder, store


@_sync
async def test_pipeline_success_upserts_and_marks_indexed():
    embedder, store = _deps()
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks") as save,
        patch.object(svc, "update_paper_status") as status,
    ):
        n = await svc.ingest_pipeline("/x.pdf", 7, "h", "f.pdf", embedder=embedder, vector_store=store)
    assert n == 1
    store.aupsert.assert_awaited_once()
    assert store.aupsert.await_args.args[0][0]["payload"]["paper_id"] == 7
    save.assert_called_once()
    assert status.call_args.args[1:] == (7, "indexed")
    store.adelete_by_paper_id.assert_not_called()


@_sync
async def test_pipeline_no_text_raises_value_error():
    embedder, store = _deps()
    with patch.object(svc, "extract_text", return_value=[]), pytest.raises(ValueError):
        await svc.ingest_pipeline("/x.pdf", 1, "h", "f.pdf", embedder=embedder, vector_store=store)
    embedder.embed.assert_not_called()


@_sync
async def test_pipeline_db_failure_leaves_qdrant_compensation_to_caller():
    embedder, store = _deps()
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks", side_effect=sqlite3.OperationalError("locked")),
        pytest.raises(sqlite3.OperationalError),
    ):
        await svc.ingest_pipeline("/x.pdf", 3, "h", "f.pdf", embedder=embedder, vector_store=store)
    # ingest_and_wait / run_ingest delete via compensate_qdrant (#1033); the pipeline must not.
    store.adelete_by_paper_id.assert_not_called()


@_sync
async def test_compensate_qdrant_swallows_errors():
    _, store = _deps()
    store.adelete_by_paper_id.side_effect = RuntimeError("down")
    await svc.compensate_qdrant(store, 1)


@_sync
async def test_mark_paper_failed_sets_status_and_swallows_errors():
    with patch.object(svc, "db_connection"), patch.object(svc, "update_paper_status") as status:
        await svc.mark_paper_failed(5)
    assert status.call_args.args[1:] == (5, "failed")
    with patch.object(svc, "db_connection", side_effect=RuntimeError("locked")):
        await svc.mark_paper_failed(5)


def test_unlink_quiet(tmp_path):
    f = tmp_path / "a.pdf"
    f.write_bytes(b"x")
    svc.unlink_quiet(str(f))
    assert not f.exists()
    svc.unlink_quiet(str(f))  # missing file: no error


def _job_store(job):
    js = MagicMock()
    js.get = MagicMock(return_value=job)
    js.persist = AsyncMock()
    return js


@_sync
async def test_run_ingest_failure_marks_paper_and_job_failed(tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    job = Job(id="j", status="pending", kind="ingest")
    embedder, store = _deps()
    with (
        patch.object(svc, "ingest_pipeline", AsyncMock(side_effect=ValueError("bad"))),
        patch.object(svc, "mark_paper_failed", AsyncMock()) as mark,
    ):
        await svc.run_ingest(
            "j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=_job_store(job)
        )
    assert job.status == "failed" and job.failed == 1 and job.finished_at is not None
    mark.assert_awaited_once_with(9)
    store.adelete_by_paper_id.assert_awaited_once_with(9)
    assert not os.path.exists(pdf)


@_sync
async def test_run_ingest_failed_status_never_visible_without_finished_at(tmp_path):
    """status が failed になった時点で finished_at も入っている。補償の await 中に
    GET /jobs/{id} が来ても、failed かつ finished_at=None の中間状態を見せない (#872 の副作用)。"""
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    job = Job(id="j", status="pending", kind="ingest")
    embedder, store = _deps()
    seen: list[tuple[str, float | None]] = []

    async def _snapshot_during_compensation(_paper_id):
        seen.append((job.status, job.finished_at))

    with (
        patch.object(svc, "ingest_pipeline", AsyncMock(side_effect=ValueError("bad"))),
        patch.object(svc, "mark_paper_failed", _snapshot_during_compensation),
    ):
        await svc.run_ingest(
            "j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=_job_store(job)
        )
    assert seen == [("failed", seen[0][1])]
    assert seen[0][1] is not None


@_sync
async def test_run_ingest_success_sets_result(tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    job = Job(id="j", status="pending", kind="ingest")
    embedder, store = _deps()
    with patch.object(svc, "ingest_pipeline", AsyncMock(return_value=4)):
        await svc.run_ingest(
            "j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=_job_store(job)
        )
    assert job.status == "done" and job.result["chunks"] == 4
    assert not os.path.exists(pdf)


@_sync
async def test_run_ingest_running_persist_failure_marks_paper_and_job_failed(tmp_path):
    """running 化 persist が落ちても paper=failed・job 終端になり固着しない (#725)。"""
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    job = Job(id="j", status="pending", kind="ingest")
    embedder, store = _deps()
    js = _job_store(job)
    js.persist = AsyncMock(side_effect=[sqlite3.OperationalError("database is locked"), None])
    with (
        patch.object(svc, "ingest_pipeline", AsyncMock(return_value=1)) as pipeline,
        patch.object(svc, "mark_paper_failed", AsyncMock()) as mark,
    ):
        await svc.run_ingest("j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=js)
    pipeline.assert_not_awaited()
    assert job.status == "failed" and job.failed == 1 and job.finished_at is not None
    assert job.errors
    mark.assert_awaited_once_with(9)
    assert not os.path.exists(pdf)


@_sync
async def test_run_ingest_final_persist_failure_is_swallowed(tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    job = Job(id="j", status="pending", kind="ingest")
    embedder, store = _deps()
    js = _job_store(job)
    js.persist = AsyncMock(side_effect=[None, sqlite3.OperationalError("database is locked")])
    with patch.object(svc, "ingest_pipeline", AsyncMock(return_value=2)):
        await svc.run_ingest("j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=js)
    assert job.status == "done" and job.finished_at is not None
    assert not os.path.exists(pdf)


async def _start_blocked_ingest(tmp_path, js, job):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    embedder, store = _deps()
    started = asyncio.Event()

    async def _block(*a, **kw):
        started.set()
        await asyncio.Event().wait()

    patcher = patch.object(svc, "ingest_pipeline", _block)
    patcher.start()
    task = asyncio.ensure_future(
        svc.run_ingest("j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=js)
    )
    await started.wait()
    return task, patcher, pdf


@_sync
async def test_run_ingest_cancel_marks_job_failed_and_reraises(tmp_path):
    job = Job(id="j", status="pending", kind="ingest")
    js = _job_store(job)
    task, patcher, pdf = await _start_blocked_ingest(tmp_path, js, job)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()
    assert job.status == "failed" and job.finished_at is not None
    assert any("cancelled" in e for e in job.errors)
    assert js.persist.await_args_list[-1].args[0] is job  # final state persisted
    assert not os.path.exists(pdf)


@_sync
async def test_run_ingest_cancel_during_final_persist_still_persists(tmp_path):
    job = Job(id="j", status="pending", kind="ingest")
    release = asyncio.Event()
    final_persist_started = asyncio.Event()
    persisted: list[str] = []
    calls = 0

    async def _persist(j):
        nonlocal calls
        calls += 1
        if calls == 1:  # the 'running' persist
            return
        final_persist_started.set()
        await release.wait()
        persisted.append(j.status)

    js = _job_store(job)
    js.persist = _persist
    task, patcher, pdf = await _start_blocked_ingest(tmp_path, js, job)
    try:
        task.cancel()
        await final_persist_started.wait()  # now blocked inside the final persist
        task.cancel()  # second cancel while persisting
        await asyncio.sleep(0)  # let the second cancel be delivered
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        patcher.stop()
    assert persisted == ["failed"]
    assert job.finished_at is not None
    assert not os.path.exists(pdf)


@_sync
async def test_run_ingest_cancel_during_compensation_keeps_job_failed(tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    job = Job(id="j", status="pending", kind="ingest")
    js = _job_store(job)
    embedder, store = _deps()
    in_comp = asyncio.Event()

    async def _block_mark(_pid):
        in_comp.set()
        await asyncio.Event().wait()

    task = asyncio.ensure_future(
        svc.run_ingest("j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=js)
    )
    with (
        patch.object(svc, "ingest_pipeline", AsyncMock(side_effect=ValueError("bad"))),
        patch.object(svc, "mark_paper_failed", _block_mark),
    ):
        await in_comp.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert job.status == "failed" and job.failed == 1 and job.finished_at is not None
    assert job.errors and job.errors[0].startswith("paper_id=9: ") and "cancelled" not in job.errors[0]
    assert js.persist.await_args_list[-1].args[0] is job
    assert not os.path.exists(pdf)


async def _cancel_during_db_write(tmp_path, save_chunks_effect):
    """Run run_ingest with the real pipeline, cancel while the DB write is in flight (#878)."""
    import threading

    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-")
    job = Job(id="j", status="pending", kind="ingest")
    js = _job_store(job)
    embedder, store = _deps()
    entered = threading.Event()
    release = threading.Event()

    def _slow_save_chunks(*a, **kw):
        entered.set()
        release.wait(timeout=10)
        return save_chunks_effect()

    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello"}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks", _slow_save_chunks),
        patch.object(svc, "update_paper_status") as status,
        patch.object(svc, "mark_paper_failed", AsyncMock()),
    ):
        task = asyncio.ensure_future(
            svc.run_ingest("j", str(pdf), 9, "h", "f.pdf", embedder=embedder, vector_store=store, job_store=js)
        )
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        asyncio.get_running_loop().call_later(0.1, release.set)
        with pytest.raises(asyncio.CancelledError):
            await task
    return job, js, status


@_sync
async def test_run_ingest_cancel_after_write_success_notes_paper_indexed(tmp_path):
    job, js, status = await _cancel_during_db_write(tmp_path, lambda: None)
    assert status.call_args.args[1:] == (9, "indexed")  # the write really committed
    assert job.status == "failed" and job.failed == 1
    assert len(job.errors) == 1
    assert job.errors[0].startswith("paper_id=9: cancelled")
    assert "paper is indexed" in job.errors[0]
    assert js.persist.await_args_list[-1].args[0] is job


@_sync
async def test_run_ingest_cancel_after_write_failure_does_not_claim_indexed(tmp_path):
    def _boom():
        raise sqlite3.OperationalError("locked")

    job, _js, status = await _cancel_during_db_write(tmp_path, _boom)
    status.assert_not_called()
    assert job.status == "failed"
    assert job.errors == ["paper_id=9: cancelled"]


@_sync
async def test_await_settled_waits_through_repeated_cancel_and_reraises():
    release = asyncio.Event()
    done: list[str] = []

    async def _work():
        await release.wait()
        done.append("x")
        return 5

    fut = asyncio.ensure_future(_work())

    async def _outer():
        return await svc._await_settled(fut, "work")

    task = asyncio.ensure_future(_outer())
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()  # a second cancel must not abandon the wait
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert done == ["x"] and fut.result() == 5


@_sync
async def test_await_settled_returns_result_without_cancel():
    async def _work():
        return 3

    assert await svc._await_settled(asyncio.ensure_future(_work()), "work") == 3


class _FakeUpload:
    def __init__(self, data: bytes, size=None, filename="a.pdf"):
        self._data = data
        self._pos = 0
        self.size = size
        self.filename = filename

    async def read(self, n):
        out = self._data[self._pos : self._pos + n]
        self._pos += n
        return out


@_sync
async def test_stream_upload_ok_returns_path_with_content():
    path = await svc.stream_upload_to_tmp(_FakeUpload(b"%PDF-1.4 body"), 1024)
    try:
        assert open(path, "rb").read() == b"%PDF-1.4 body"
    finally:
        os.unlink(path)


@_sync
async def test_stream_upload_not_pdf_removes_tmp():
    created = []
    orig = svc.tempfile.NamedTemporaryFile

    def spy(**kw):
        ctx = orig(**kw)
        created.append(ctx.name)
        return ctx

    with patch.object(svc.tempfile, "NamedTemporaryFile", side_effect=spy), pytest.raises(svc.NotAPdfError):
        await svc.stream_upload_to_tmp(_FakeUpload(b"hello world"), 1024)
    assert created and not os.path.exists(created[0])


@_sync
async def test_stream_upload_declared_size_too_large_creates_no_file():
    with patch.object(svc.tempfile, "NamedTemporaryFile") as ntf, pytest.raises(svc.UploadTooLargeError):
        await svc.stream_upload_to_tmp(_FakeUpload(b"%PDF-", size=2048), 1024)
    ntf.assert_not_called()


@_sync
async def test_stream_upload_streamed_size_too_large_removes_tmp():
    created = []
    orig = svc.tempfile.NamedTemporaryFile

    def spy(**kw):
        ctx = orig(**kw)
        created.append(ctx.name)
        return ctx

    with patch.object(svc.tempfile, "NamedTemporaryFile", side_effect=spy), pytest.raises(svc.UploadTooLargeError):
        await svc.stream_upload_to_tmp(_FakeUpload(b"%PDF-" + b"x" * 2000), 1024)
    assert created and not os.path.exists(created[0])


def test_sanitize_file_name():
    assert svc.sanitize_file_name(None) == "unknown.pdf"
    assert svc.sanitize_file_name("a<b>/c.pdf") == "a_b__c.pdf"
    assert len(svc.sanitize_file_name("x" * 400)) == 255


def _row(status):
    return {"id": 1, "status": status}


@pytest.mark.parametrize("status", ["indexed", "pending"])
def test_register_paper_duplicate_raises(status):
    with patch.object(svc, "db_connection") as dbc, patch.object(svc, "save_paper") as save:
        dbc.return_value.__enter__.return_value.cursor.return_value.fetchone.return_value = _row(status)
        with pytest.raises(svc.DuplicatePaperError) as ei:
            svc.register_paper("f.pdf", "h", lambda: {})
    assert ei.value.status == status
    save.assert_not_called()


def test_register_paper_new_saves_with_metadata():
    with patch.object(svc, "db_connection") as dbc, patch.object(svc, "save_paper", return_value=11) as save:
        dbc.return_value.__enter__.return_value.cursor.return_value.fetchone.return_value = None
        assert svc.register_paper("f.pdf", "h", lambda: {"title": "T"}) == 11
    assert save.call_args.kwargs == {"title": "T"}


def test_register_paper_failed_row_is_purged():
    with (
        patch.object(svc, "db_connection") as dbc,
        patch.object(svc, "save_paper", return_value=2),
        patch.object(svc, "delete_paper") as delete,
    ):
        dbc.return_value.__enter__.return_value.cursor.return_value.fetchone.return_value = _row("failed")
        assert svc.register_paper("f.pdf", "h", lambda: {}) == 2
    assert delete.call_args.args[1] == 1


def _seed_failed_paper(db_path, file_hash="h-failed"):
    """Insert a 'failed' paper with one chunk and one summary into a real (tmp) DB."""
    from academic_paper.db import db_connection, save_chunks, save_paper, update_paper_status

    with db_connection(db_path) as conn:
        paper_id = save_paper(conn, "old.pdf", file_hash, title="Old")
        chunk = {"text": "hello", "chunk_index": 0, "page_start": 1, "page_end": 1, "token_count": 1, "qdrant_id": "q1"}
        save_chunks(conn, paper_id, [chunk])
        conn.execute(
            "INSERT INTO summaries (paper_id, model, created_at) VALUES (?, ?, ?)",
            (paper_id, "m", "2026-01-01T00:00:00+00:00"),
        )
        conn.commit()
        update_paper_status(conn, paper_id, "failed")
    return paper_id


def _count(db_path, table):
    from academic_paper.db import db_connection

    with db_connection(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_register_paper_invalid_metadata_keeps_failed_row(temp_db, override_settings):
    """422 from metadata validation must not purge the failed paper (#892)."""
    from fastapi import HTTPException

    from academic_paper.validators import _parse_list_field

    override_settings(academic_db=temp_db)
    paper_id = _seed_failed_paper(temp_db)

    def bad_metadata():
        return {"authors": _parse_list_field('{"not": "a list"}', "authors")}

    with pytest.raises(HTTPException) as ei:
        svc.register_paper("new.pdf", "h-failed", bad_metadata)

    assert ei.value.status_code == 422
    assert _count(temp_db, "papers") == 1
    assert _count(temp_db, "chunks") == 1
    assert _count(temp_db, "summaries") == 1
    from academic_paper.db import db_connection, get_paper_by_hash

    with db_connection(temp_db) as conn:
        row = get_paper_by_hash(conn, "h-failed")
    assert row["id"] == paper_id
    assert row["status"] == "failed"


def test_register_paper_valid_metadata_replaces_failed_row(temp_db, override_settings):
    """Valid metadata still purges the failed row and re-registers it as pending."""
    from academic_paper.db import db_connection, get_paper_by_hash

    override_settings(academic_db=temp_db)
    _seed_failed_paper(temp_db)

    new_id = svc.register_paper("new.pdf", "h-failed", lambda: {"title": "New"})

    assert _count(temp_db, "papers") == 1
    assert _count(temp_db, "chunks") == 0
    assert _count(temp_db, "summaries") == 0
    with db_connection(temp_db) as conn:
        row = get_paper_by_hash(conn, "h-failed")
    assert row["id"] == new_id
    assert row["status"] == "pending"


def _pending_paper(db_path):
    from academic_paper.db import db_connection, save_paper

    with db_connection(db_path) as conn:
        return save_paper(conn, "a.pdf", "h-atomic", title="A")


def _paper_status(db_path, paper_id):
    from academic_paper.db import db_connection, get_paper

    with db_connection(db_path) as conn:
        return get_paper(conn, paper_id)["status"]


@_sync
async def test_ingest_write_is_atomic_when_status_update_fails(temp_db, override_settings):
    """A failing status update must not leave chunks / FTS rows committed (#927)."""
    override_settings(academic_db=temp_db)
    paper_id = _pending_paper(temp_db)
    embedder, store = _deps()
    chunk = {"text": "hello", "chunk_index": 0, "page_start": 1, "page_end": 1, "token_count": 1}
    with (
        patch.object(svc, "extract_text", return_value=_PAGES),
        patch.object(svc, "chunk_pages", return_value=[chunk]),
        patch.object(svc, "update_paper_status", side_effect=sqlite3.OperationalError("database is locked")),
        pytest.raises(sqlite3.OperationalError),
    ):
        await svc.ingest_pipeline("/x.pdf", paper_id, "h-atomic", "a.pdf", embedder=embedder, vector_store=store)
    assert _count(temp_db, "chunks") == 0
    assert _count(temp_db, "chunks_fts_docsize") == 0
    assert _paper_status(temp_db, paper_id) != "indexed"
    store.adelete_by_paper_id.assert_not_called()  # the caller compensates (#1033)


@_sync
async def test_ingest_write_commits_chunks_and_status_together(temp_db, override_settings):
    override_settings(academic_db=temp_db)
    paper_id = _pending_paper(temp_db)
    embedder, store = _deps()
    chunk = {"text": "hello", "chunk_index": 0, "page_start": 1, "page_end": 1, "token_count": 1}
    with patch.object(svc, "extract_text", return_value=_PAGES), patch.object(svc, "chunk_pages", return_value=[chunk]):
        n = await svc.ingest_pipeline("/x.pdf", paper_id, "h-atomic", "a.pdf", embedder=embedder, vector_store=store)
    assert n == 1
    assert _count(temp_db, "chunks") == 1
    assert _count(temp_db, "chunks_fts_docsize") == 1
    assert _paper_status(temp_db, paper_id) == "indexed"
