"""Unit tests for academic_paper/services/summary_service.py (FastAPI not booted, #618)."""

import asyncio
import sqlite3
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from academic_paper.config import get_settings
from academic_paper.db import get_connection, get_summary, save_paper, save_summary, update_paper_status
from academic_paper.errors import NotConfiguredError, NotFoundError, classify_error
from academic_paper.services.summary_service import generate_summary, get_cached_summary

SUMMARY = {"objective": "o", "method": "m", "results": "r", "limitations": "l", "keywords": ["k"]}


@pytest.fixture(autouse=True)
def _db(temp_db):
    with patch.object(get_settings(), "academic_db", temp_db):
        yield temp_db


@pytest.fixture
def paper_id(_db):
    conn = get_connection(_db)
    pid = save_paper(conn, "p.pdf", "h618")
    update_paper_status(conn, pid, "indexed")  # generate_summary only serves indexed papers (#1031)
    conn.close()
    return pid


@pytest.fixture
def llm():
    m = MagicMock()
    m.display_name = "test-model"
    return m


@pytest.fixture
def summarizer():
    s = MagicMock()
    s.summarize = AsyncMock(return_value=SUMMARY)
    return s


def _generate(pid, force, llm, summarizer):
    return asyncio.run(generate_summary(pid, force, llm, summarizer))


def test_get_cached_missing_paper_404():
    with pytest.raises(NotFoundError, match="Paper not found"):
        get_cached_summary(999)


def test_get_cached_not_generated_404(paper_id):
    with pytest.raises(NotFoundError, match="not generated"):
        get_cached_summary(paper_id)


def test_generate_then_cache_hit(paper_id, llm, summarizer):
    first = _generate(paper_id, False, llm, summarizer)
    second = _generate(paper_id, False, llm, summarizer)
    assert first["cached"] is False and second["cached"] is True
    assert second["model"] == "test-model"
    assert summarizer.summarize.await_count == 1
    assert get_cached_summary(paper_id)["cached"] is True


def test_force_regenerates(paper_id, llm, summarizer):
    _generate(paper_id, False, llm, summarizer)
    again = _generate(paper_id, True, llm, summarizer)
    assert again["cached"] is False
    assert summarizer.summarize.await_count == 2


def test_missing_paper_404(llm, summarizer):
    with pytest.raises(NotFoundError):
        _generate(999, False, llm, summarizer)


@pytest.mark.parametrize("status", ["pending", "failed"])
@pytest.mark.parametrize("force", [False, True])
def test_non_indexed_paper_404_without_summarizing(_db, llm, summarizer, status, force):
    """#1031: pending/failed papers are rejected (404 via NotFoundError), not a 500 from the summarizer."""
    conn = get_connection(_db)
    pid = save_paper(conn, "np.pdf", f"h1031-{status}-{force}")
    if status != "pending":
        update_paper_status(conn, pid, status)
    conn.close()

    with pytest.raises(NotFoundError, match="not indexed") as ei:
        _generate(pid, force, llm, summarizer)

    assert classify_error(ei.value).status == 404
    summarizer.summarize.assert_not_awaited()
    conn = get_connection(_db)
    assert get_summary(conn, pid) is None
    conn.close()


def test_non_indexed_paper_ignores_existing_cached_summary(_db, llm, summarizer):
    """#1031: a summary saved in the pending window is not served for a non-indexed paper."""
    conn = get_connection(_db)
    pid = save_paper(conn, "win.pdf", "h1031-window")
    save_summary(conn, pid, "m", SUMMARY)
    conn.close()

    with pytest.raises(NotFoundError, match="not indexed"):
        _generate(pid, False, llm, summarizer)


def test_llm_none_503(paper_id, summarizer):
    with pytest.raises(NotConfiguredError, match="LLM not configured"):
        _generate(paper_id, False, None, summarizer)


def test_summarizer_none_503(paper_id, llm):
    with pytest.raises(NotConfiguredError, match="Summarizer not initialized"):
        _generate(paper_id, False, llm, None)


def test_timeout_maps_to_504(paper_id, llm, summarizer):
    summarizer.summarize = AsyncMock(side_effect=TimeoutError())
    with pytest.raises(HTTPException) as ei:
        _generate(paper_id, False, llm, summarizer)
    assert ei.value.status_code == 504


# --- scoring / list (#619) ---------------------------------------------------


def _mk_papers(db, n):
    conn = get_connection(db)
    ids = [save_paper(conn, f"s{i}.pdf", f"hs{i}") for i in range(n)]
    conn.close()
    return ids


def test_score_all_zero_papers(_db):
    from academic_paper.services.summary_service import score_all

    r = score_all()
    assert (r["total"], r["scored"], r["failed"], r["errors"]) == (0, 0, 0, [])
    assert r["preferred_categories"] == get_settings().preferred_categories_list


def test_score_all_success_and_partial_failure(_db):
    from academic_paper.services import summary_service as svc

    _mk_papers(_db, 3)
    ok = svc.score_all()
    assert (ok["total"], ok["scored"], ok["failed"]) == (3, 3, 0)

    real = svc.compute_score
    calls = {"n": 0}

    def flaky(paper, preferred):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom http://10.0.0.5")
        return real(paper, preferred)

    with patch.object(svc, "compute_score", flaky):
        r = svc.score_all()
    assert (r["scored"], r["failed"]) == (2, 1)
    assert len(r["errors"]) == 1 and "10.0.0.5" not in r["errors"][0]


def test_score_one_ok_and_404(_db):
    from academic_paper.services.summary_service import score_one

    (pid,) = _mk_papers(_db, 1)
    r = score_one(pid)
    assert r["paper_id"] == pid and isinstance(r["score"], float)
    with pytest.raises(NotFoundError):
        score_one(9999)


def test_list_all_summaries_empty(_db):
    from academic_paper.services.summary_service import list_all_summaries

    assert list_all_summaries(20, 0) == {"total": 0, "summaries": []}


# --- run_summarize_all (#620) ------------------------------------------------


def _indexed_papers(db, n):
    from academic_paper.db import update_paper_status

    conn = get_connection(db)
    ids = []
    for i in range(n):
        pid = save_paper(conn, f"j{i}.pdf", f"hj{i}")
        update_paper_status(conn, pid, "indexed")
        ids.append(pid)
    conn.close()
    return ids


def _run_all(db, summarizer, llm):
    from academic_paper.jobs import job_store
    from academic_paper.services.summary_service import run_summarize_all

    job_store._db_path = db

    async def go():
        job = await job_store.create(kind="summarize-all")
        await run_summarize_all(job.id, summarizer, llm, job_store)
        return job

    return asyncio.run(go())


def test_run_all_running_persist_failure_marks_job_failed(_db, llm, summarizer):
    """running 化 persist が落ちても job は終端状態になる (#642)。"""
    from academic_paper.jobs import job_store
    from academic_paper.services.summary_service import run_summarize_all

    job_store._db_path = _db

    async def go():
        job = await job_store.create(kind="summarize-all")
        real = job_store.persist
        calls = {"n": 0}

        async def flaky(j):
            calls["n"] += 1
            if calls["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            await real(j)

        with patch.object(job_store, "persist", flaky):
            await run_summarize_all(job.id, summarizer, llm, job_store)
        return job

    job = asyncio.run(go())
    assert job.status == "failed" and job.finished_at is not None
    assert job.errors
    # 固着していなければ新規ジョブを作れる (= POST が 409 にならない)
    assert asyncio.run(job_store.create_if_not_running(kind="summarize-all")) is not None


def test_run_all_final_persist_failure_is_swallowed(_db, llm, summarizer):
    from academic_paper.jobs import job_store
    from academic_paper.services.summary_service import run_summarize_all

    job_store._db_path = _db

    async def go():
        job = await job_store.create(kind="summarize-all")
        with patch.object(job_store, "persist", AsyncMock(side_effect=sqlite3.OperationalError("locked"))):
            await run_summarize_all(job.id, summarizer, llm, job_store)
        return job

    job = asyncio.run(go())
    assert job.status in ("done", "failed") and job.finished_at is not None


def test_run_all_success(_db, llm, summarizer):
    _indexed_papers(_db, 2)
    job = _run_all(_db, summarizer, llm)
    assert (job.status, job.total, job.processed, job.failed, job.errors) == ("done", 2, 2, 0, [])
    assert job.finished_at is not None


def test_run_all_partial_failure_collects_classified_errors(_db, llm, summarizer):
    _indexed_papers(_db, 2)
    summarizer.summarize = AsyncMock(side_effect=[SUMMARY, TimeoutError()])
    job = _run_all(_db, summarizer, llm)
    assert (job.status, job.processed, job.failed) == ("done", 1, 1)
    assert job.errors[0].endswith(": TimeoutError")


def test_run_all_summarizer_none_fails(_db, llm):
    job = _run_all(_db, None, llm)
    assert job.status == "failed"
    assert "Summarizer not initialized" in job.errors[0]
    assert job.finished_at is not None


def test_run_all_cancel_still_persists_finished_at(_db, llm, summarizer):
    _indexed_papers(_db, 1)
    summarizer.summarize = AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        _run_all(_db, summarizer, llm)
    from academic_paper.jobs import job_store

    (job,) = job_store.list_all()
    assert job.finished_at is not None


def _persisted_job(db, job_id):
    from academic_paper.jobs import JobStore

    return JobStore._load_from_db(db, job_id)


def test_run_summarize_all_cancelled_marks_job_failed(_db, llm, summarizer):
    """キャンセルされたら job は failed・理由・finished_at 付きで永続化され、CancelledError は伝わる (#934)。"""
    from academic_paper.jobs import job_store
    from academic_paper.services.summary_service import run_summarize_all

    _indexed_papers(_db, 1)
    summarizer.summarize = AsyncMock(side_effect=asyncio.CancelledError())
    job_store._db_path = _db

    async def go():
        job = await job_store.create(kind="summarize-all")
        with pytest.raises(asyncio.CancelledError):
            await run_summarize_all(job.id, summarizer, llm, job_store)
        return job

    job = asyncio.run(go())
    assert job.status == "failed"
    assert job.finished_at is not None
    assert any("cancelled" in e for e in job.errors)
    stored = _persisted_job(_db, job.id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.finished_at is not None
    assert any("cancelled" in e for e in stored.errors)
    # failed なので新規ジョブを作れる (= POST が 409 にならない)
    assert asyncio.run(job_store.create_if_not_running(kind="summarize-all")) is not None


def test_run_summarize_all_cancelled_twice_still_persists_failed(_db, llm, summarizer):
    """最終 persist 中に再キャンセルされても failed 状態が永続化される (#934)。"""
    from academic_paper.jobs import job_store
    from academic_paper.services.summary_service import run_summarize_all

    _indexed_papers(_db, 1)
    job_store._db_path = _db

    async def go():
        job = await job_store.create(kind="summarize-all")
        real = job_store.persist
        started = asyncio.Event()
        calls = {"n": 0}

        async def slow_persist(j):
            calls["n"] += 1
            if calls["n"] == 1:  # running 化
                await real(j)
                return
            started.set()
            await asyncio.sleep(0.05)
            await real(j)

        blocker = asyncio.Event()

        async def hang(*a, **k):
            await blocker.wait()

        summarizer.summarize = hang
        with patch.object(job_store, "persist", slow_persist):
            task = asyncio.create_task(run_summarize_all(job.id, summarizer, llm, job_store))
            await asyncio.sleep(0.05)  # summarize のブロック中まで進める
            task.cancel()
            await started.wait()
            task.cancel()  # 最終 persist 中の再キャンセル
            with pytest.raises(asyncio.CancelledError):
                await task
        return job

    job = asyncio.run(go())
    stored = _persisted_job(_db, job.id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.finished_at is not None
    assert any("cancelled" in e for e in stored.errors)
