"""#1056: JobStore.init() reads a bounded number of finished rows, but every in-flight row."""

import pytest

from academic_paper import db
from academic_paper.db import get_connection, load_job, load_startup_jobs, upsert_job
from academic_paper.jobs import Job, JobStore


def _done(i: int) -> Job:
    return Job(id=f"done-{i:04d}", status="done", started_at=float(i), finished_at=float(i) + 0.5)


def test_load_startup_jobs_caps_finished_rows_keeping_newest(temp_db):
    conn = get_connection(temp_db)
    try:
        for i in range(10):
            upsert_job(conn, _done(i))
        rows = load_startup_jobs(conn, 3)
    finally:
        conn.close()
    assert [r["id"] for r in rows] == ["done-0007", "done-0008", "done-0009"]


def test_load_startup_jobs_returns_all_in_flight_rows_beyond_cap(temp_db):
    conn = get_connection(temp_db)
    try:
        for i in range(5):
            upsert_job(conn, _done(i))
        for i in range(4):
            upsert_job(conn, Job(id=f"run-{i}", status="running" if i % 2 else "pending", started_at=100.0 + i))
        rows = load_startup_jobs(conn, 2)
    finally:
        conn.close()
    assert {r["id"] for r in rows if r["status"] in ("pending", "running")} == {f"run-{i}" for i in range(4)}
    assert len([r for r in rows if r["status"] == "done"]) == 2


@pytest.mark.anyio
async def test_init_caps_loaded_rows_and_reconciles_every_in_flight_row(temp_db, monkeypatch):
    cap = 20
    conn = get_connection(temp_db)
    try:
        for i in range(cap + 50):
            upsert_job(conn, _done(i))
        for i in range(3):
            upsert_job(conn, Job(id=f"pending-{i}", status="pending", started_at=5000.0 + i))
        # Cancelled summarize-all: still "running" but finished_at is already set (jobs.py comment).
        upsert_job(conn, Job(id="cancelled", status="running", started_at=1.0, finished_at=2.0))
    finally:
        conn.close()

    loaded: list[int] = []
    real = db.load_startup_jobs

    def spy(conn, finished_cap):
        rows = real(conn, finished_cap)
        loaded.append(len(rows))
        return rows

    monkeypatch.setattr(db, "load_startup_jobs", spy)

    store = JobStore(max_finished_jobs=cap)
    await store.init(temp_db)

    # 4 in-flight + cap finished rows were read, not all 74.
    assert loaded == [4 + cap]
    assert len(store.list_all()) <= cap

    conn = get_connection(temp_db)
    try:
        for jid in ("pending-0", "pending-1", "pending-2", "cancelled"):
            row = load_job(conn, jid)
            assert row["status"] == "failed"
            assert row["finished_at"] is not None
        assert load_job(conn, "cancelled")["finished_at"] == 2.0
    finally:
        conn.close()
