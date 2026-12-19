"""Tests for POST /jobs/summarize-all, GET /jobs, GET /jobs/{job_id}, and job persistence."""

from unittest.mock import AsyncMock, MagicMock, patch

import anyio.from_thread
import pytest
from fastapi.testclient import TestClient

from academic_paper.config import get_settings
from academic_paper.db import (
    get_connection,
    load_all_jobs,
    save_chunks,
    save_paper,
    save_summary,
    update_paper_status,
    upsert_job,
)
from academic_paper.jobs import Job, JobStore, job_store
from academic_paper.server import app
from tests.conftest import _wait_for_job, _wait_until


@pytest.fixture(autouse=True)
def reset_job_store(temp_db):
    """Point the job store at the test DB (state reset is in conftest.py)."""
    job_store._db_path = temp_db
    yield


@pytest.fixture
def mock_summarizer():
    s = MagicMock()
    s.summarize = AsyncMock(
        return_value={
            "objective": "obj",
            "method": "meth",
            "results": "res",
            "limitations": "lim",
            "keywords": ["kw"],
        }
    )
    return s


@pytest.fixture
def client(temp_db, mock_summarizer):
    with patch.object(get_settings(), "academic_db", temp_db):
        mock_embedder = MagicMock()
        mock_qdrant = MagicMock()
        mock_llm = MagicMock()
        mock_llm.display_name = "gemini-2.0-flash"
        with (
            patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
            patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
            patch("academic_paper.server.get_llm_client", return_value=mock_llm),
            patch("academic_paper.server.RAGSummarizer", return_value=mock_summarizer),
            # summarize-all runs as an asyncio task (#1054): one loop for the whole test so it outlives the request.
            anyio.from_thread.start_blocking_portal() as portal,
        ):
            c = TestClient(app)
            c.portal = portal
            c.app.state.embedder = mock_embedder
            c.app.state.vector_store = mock_qdrant
            c.app.state.llm = mock_llm
            c.app.state.summarizer = mock_summarizer
            yield c


@pytest.fixture
def client_no_llm(temp_db):
    with patch.object(get_settings(), "academic_db", temp_db):
        mock_embedder = MagicMock()
        mock_qdrant = MagicMock()
        with (
            patch("academic_paper.server.EmbedderClient", return_value=mock_embedder),
            patch("academic_paper.server.QdrantStore", return_value=mock_qdrant),
            patch("academic_paper.server.get_llm_client", return_value=None),
        ):
            c = TestClient(app)
            c.app.state.embedder = mock_embedder
            c.app.state.vector_store = mock_qdrant
            c.app.state.llm = None
            c.app.state.summarizer = None
            yield c


# --- API tests ---


def test_start_summarize_all_no_papers(client):
    """POST /jobs/summarize-all with no papers returns job with total=0 and status=done."""
    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    job = _wait_for_job(client, job_id)
    assert job["status"] == "done"
    assert job["total"] == 0
    assert job["processed"] == 0
    assert job["failed"] == 0
    assert job["finished_at"] is not None


def test_start_summarize_all_processes_indexed_papers(client, temp_db):
    """POST /jobs/summarize-all summarizes indexed papers without cached summaries."""
    conn = get_connection(temp_db)
    pid = save_paper(conn, "p.pdf", "h_bulk1")
    save_chunks(
        conn,
        pid,
        [{"text": "t", "page_start": 1, "page_end": 1, "chunk_index": 0, "qdrant_id": "qb1", "token_count": 1}],
    )
    update_paper_status(conn, pid, "indexed")
    conn.close()

    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    job = _wait_for_job(client, job_id)
    assert job["status"] == "done"
    assert job["total"] == 1
    assert job["processed"] == 1
    assert job["failed"] == 0


def test_start_summarize_all_skips_already_summarized(client, temp_db):
    """POST /jobs/summarize-all skips papers that already have a cached summary."""
    conn = get_connection(temp_db)
    pid = save_paper(conn, "p.pdf", "h_bulk2")
    save_chunks(
        conn,
        pid,
        [{"text": "t", "page_start": 1, "page_end": 1, "chunk_index": 0, "qdrant_id": "qb2", "token_count": 1}],
    )
    update_paper_status(conn, pid, "indexed")
    save_summary(
        conn, pid, "model", {"objective": "o", "method": "m", "results": "r", "limitations": "l", "keywords": []}
    )
    conn.close()

    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    job = _wait_for_job(client, job_id)
    assert job["status"] == "done"
    assert job["total"] == 0
    assert job["processed"] == 0


def test_start_summarize_all_409_when_running(client):
    """POST /jobs/summarize-all returns 409 if a job is already running."""
    job_store._jobs["running-job"] = Job(id="running-job", status="running", kind="summarize-all")

    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 409
    assert "already running" in resp.json()["detail"]


def test_start_summarize_all_409_when_pending(client):
    """Regression (#132): a still-pending job must also block a second start (TOCTOU)."""
    job_store._jobs["pending-job"] = Job(id="pending-job", status="pending", kind="summarize-all")

    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 409


def test_start_summarize_all_not_blocked_by_ingest_job(client):
    """Regression (#132): an in-flight ingest job must not block summarize-all."""
    job_store._jobs["ingest-job"] = Job(id="ingest-job", status="running", kind="ingest")

    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 202


def test_start_summarize_all_503_no_llm(client_no_llm):
    """POST /jobs/summarize-all returns 503 when LLM is not configured."""
    resp = client_no_llm.post("/jobs/summarize-all")
    assert resp.status_code == 503
    assert "LLM" in resp.json()["detail"]


def test_get_job_not_found(client):
    """GET /jobs/{job_id} returns 404 for an unknown job ID."""
    resp = client.get("/jobs/nonexistent-uuid")
    assert resp.status_code == 404


def test_list_jobs_empty(client):
    """GET /jobs returns empty list when no jobs have been created."""
    resp = client.get("/jobs")
    assert resp.status_code == 200
    assert resp.json()["jobs"] == []


def test_list_jobs_includes_completed(client):
    """GET /jobs returns all jobs including completed ones."""
    _wait_for_job(client, client.post("/jobs/summarize-all").json()["job_id"])

    resp = client.get("/jobs")
    assert resp.status_code == 200
    jobs = resp.json()["jobs"]
    assert len(jobs) == 1
    assert jobs[0]["status"] == "done"


def _seed_jobs(n):
    for i in range(n):
        job_store._jobs[f"j{i}"] = Job(id=f"j{i}", status="done", started_at=1000.0 + i)


def test_list_jobs_newest_first_and_total(client):
    _seed_jobs(5)
    body = client.get("/jobs").json()
    assert body["total"] == 5
    assert [j["id"] for j in body["jobs"]] == ["j4", "j3", "j2", "j1", "j0"]


def test_list_jobs_limit_offset(client):
    _seed_jobs(5)
    body = client.get("/jobs", params={"limit": 2, "offset": 1}).json()
    assert body["total"] == 5
    assert [j["id"] for j in body["jobs"]] == ["j3", "j2"]
    assert client.get("/jobs", params={"offset": 10}).json()["jobs"] == []


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
def test_list_jobs_out_of_range_422(client, params):
    assert client.get("/jobs", params=params).status_code == 422


def test_summarize_all_records_per_paper_errors(client, temp_db, mock_summarizer):
    """POST /jobs/summarize-all records failed papers and still completes the job."""
    conn = get_connection(temp_db)
    for i in range(2):
        pid = save_paper(conn, f"p{i}.pdf", f"h_err_{i}")
        save_chunks(
            conn,
            pid,
            [{"text": "t", "page_start": 1, "page_end": 1, "chunk_index": 0, "qdrant_id": f"qe{i}", "token_count": 1}],
        )
        update_paper_status(conn, pid, "indexed")
    conn.close()

    mock_summarizer.summarize = AsyncMock(side_effect=RuntimeError("LLM timeout"))

    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    job = _wait_for_job(client, job_id)
    assert job["status"] == "done"
    assert job["total"] == 2
    assert job["processed"] == 0
    assert job["failed"] == 2
    assert len(job["errors"]) == 2
    # Raw str(exc) must not reach job errors (#474); an opaque error-id is reported instead.
    assert "LLM timeout" not in job["errors"][0]
    assert "Internal error" in job["errors"][0]


def test_summarize_all_timeout_error_is_named(client, temp_db, mock_summarizer):
    """Regression (#474): an empty-str TimeoutError yields 'TimeoutError', not 'paper_id=N: '."""
    conn = get_connection(temp_db)
    pid = save_paper(conn, "t.pdf", "h_timeout")
    save_chunks(
        conn,
        pid,
        [{"text": "t", "page_start": 1, "page_end": 1, "chunk_index": 0, "qdrant_id": "qt", "token_count": 1}],
    )
    update_paper_status(conn, pid, "indexed")
    conn.close()

    mock_summarizer.summarize = AsyncMock(side_effect=TimeoutError())

    job_id = client.post("/jobs/summarize-all").json()["job_id"]
    job = _wait_for_job(client, job_id)
    assert job["errors"] == [f"paper_id={pid}: TimeoutError"]


# --- Persistence tests ---


def test_completed_job_persisted_to_sqlite(client, temp_db):
    """A completed job is written to the jobs table in SQLite."""
    resp = client.post("/jobs/summarize-all")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    _wait_for_job(client, job_id)

    def _load_rows():
        conn = get_connection(temp_db)
        try:
            return load_all_jobs(conn)
        finally:
            conn.close()

    # GET /jobs/{job_id} serves the in-memory job, which turns "done" before the final
    # persist() reaches SQLite (run_summarize_all persists in its finally block). Wait for
    # the row instead of reading it once, or the read can still see "running".
    _wait_until(lambda: [r["status"] for r in _load_rows()] == ["done"])
    rows = _load_rows()

    assert len(rows) == 1
    assert rows[0]["id"] == job_id
    assert rows[0]["status"] == "done"
    assert rows[0]["finished_at"] is not None


# --- Sync SQLite writes must not block the event loop (#277) ---


@pytest.mark.anyio
async def test_persist_runs_off_event_loop_thread(temp_db):
    """JobStore.persist() offloads the synchronous sqlite3 write via asyncio.to_thread.

    Regression for #277: a naive `await`-less synchronous call would run
    _persist() directly on the event loop thread, which is exactly the bug
    #277 reports (it blocks the loop for up to busy_timeout=5000ms, delaying
    unrelated asyncio.wait_for timeouts elsewhere in the process). Recording
    the executing thread's identity proves the write runs elsewhere.
    """
    import threading

    store = JobStore()
    store._db_path = temp_db
    job = Job(id="thread-check", status="pending", kind="ingest")

    calling_thread_ids: list[int] = []
    real_persist = store._persist

    def spy_persist(j):
        calling_thread_ids.append(threading.get_ident())
        return real_persist(j)

    with patch.object(store, "_persist", side_effect=spy_persist):
        await store.persist(job)

    assert calling_thread_ids
    assert calling_thread_ids[0] != threading.get_ident()


@pytest.mark.anyio
async def test_create_runs_off_event_loop_thread(temp_db):
    """JobStore.create() also offloads its SQLite persist via asyncio.to_thread (#277)."""
    import threading

    store = JobStore()
    store._db_path = temp_db

    calling_thread_ids: list[int] = []
    real_persist = store._persist

    def spy_persist(j):
        calling_thread_ids.append(threading.get_ident())
        return real_persist(j)

    with patch.object(store, "_persist", side_effect=spy_persist):
        await store.create(kind="ingest")

    assert calling_thread_ids
    assert calling_thread_ids[0] != threading.get_ident()


# --- create_if_not_running atomicity (#235) ---


def test_create_if_not_running_is_atomic_under_concurrency(temp_db):
    """Concurrent create_if_not_running(kind) calls must yield exactly one created Job.

    Regression for #235: checking "not running" and creating as two separate lock
    acquisitions let two concurrent callers both observe "not running" and both create
    a job. This drives many threads at create_if_not_running() at once and asserts only
    one succeeds.

    create_if_not_running() is async (#277: its SQLite persist runs via
    asyncio.to_thread so it doesn't block the event loop), so each worker thread
    drives its own event loop with asyncio.run() — the lock-protected check-and-create
    section it guards is still shared, real-OS-thread state, so the race it tests for
    is unaffected.
    """
    import asyncio
    import threading

    store = JobStore()
    store._db_path = temp_db

    results: list[Job | None] = []
    barrier = threading.Barrier(20)

    def worker():
        barrier.wait()
        results.append(asyncio.run(store.create_if_not_running(kind="ingest")))

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    created = [r for r in results if r is not None]
    assert len(created) == 1
    assert len(store._jobs) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("existing_status", ["pending", "running"])
async def test_create_if_not_running_returns_none_when_same_kind_active(temp_db, existing_status):
    """The None branch (#376): an active job of the same kind must block a second one."""
    store = JobStore()
    store._db_path = temp_db
    existing = Job(id="existing", status=existing_status, kind="ingest")
    store._jobs[existing.id] = existing

    result = await store.create_if_not_running(kind="ingest")

    assert result is None
    assert list(store._jobs) == ["existing"]
    conn = get_connection(temp_db)
    persisted = load_all_jobs(conn)
    conn.close()
    assert persisted == []


@pytest.mark.anyio
@pytest.mark.parametrize("existing_status", ["done", "failed"])
async def test_create_if_not_running_ignores_finished_jobs_of_same_kind(temp_db, existing_status):
    store = JobStore()
    store._db_path = temp_db
    store._jobs["old"] = Job(id="old", status=existing_status, kind="ingest")

    job = await store.create_if_not_running(kind="ingest")

    assert job is not None
    assert job.status == "pending"
    assert set(store._jobs) == {"old", job.id}


@pytest.mark.anyio
async def test_create_if_not_running_is_scoped_by_kind(temp_db):
    store = JobStore()
    store._db_path = temp_db
    store._jobs["s"] = Job(id="s", status="running", kind="summarize")

    job = await store.create_if_not_running(kind="ingest")

    assert job is not None
    assert job.kind == "ingest"


# --- persist() ordering under out-of-order thread completion (#298) ---


@pytest.mark.anyio
async def test_persist_serializes_out_of_order_thread_completion(temp_db):
    """A slow-to-complete older persist() must not overwrite a faster newer one.

    Regression for #298: persist() ran each write via a fresh asyncio.to_thread()
    call with no ordering guarantee, so if the *first* persist() call (older state)
    happened to finish its SQLite write *after* a *second* persist() call (newer
    state), the older state clobbered the newer one. Here the first call is made
    to block until the second call's write has already completed, proving that
    without per-job serialization the write order would invert; with the fix the
    second call must wait for the first lock holder, so the final row reflects the
    call order (newer state) instead of the completion order.
    """
    import asyncio

    store = JobStore()
    store._db_path = temp_db
    job = Job(id="race-job", status="pending", kind="ingest")

    started = asyncio.Event()
    release = asyncio.Event()
    real_persist = store._persist

    def slow_first_persist(j):
        started.set()
        # Block the first call's worker thread until the second persist() call
        # (issued after this one, for the newer state) would have already
        # written to SQLite absent serialization.
        import time as _time

        deadline = _time.time() + 2
        while not release.is_set() and _time.time() < deadline:
            _time.sleep(0.01)
        return real_persist(j)

    with patch.object(store, "_persist", side_effect=slow_first_persist):
        job.status = "running"
        first = asyncio.create_task(store.persist(job))
        await started.wait()

        newer_job = Job(id="race-job", status="done", kind="ingest", processed=1, total=1)
        second = store.persist(newer_job)

        release.set()
        await first
        await second

    conn = get_connection(temp_db)
    rows = {r["id"]: r for r in load_all_jobs(conn)}
    conn.close()
    assert rows["race-job"]["status"] == "done"


@pytest.mark.anyio
async def test_job_store_init_loads_existing_jobs(temp_db):
    """JobStore.init() loads previously persisted jobs from SQLite."""
    import time as time_mod

    conn = get_connection(temp_db)
    upsert_job(
        conn,
        Job(id="job-abc", status="done", total=3, processed=3, started_at=time_mod.time(), finished_at=time_mod.time()),
    )
    conn.close()

    store = JobStore()
    await store.init(temp_db)

    job = store.get("job-abc")
    assert job is not None
    assert job.status == "done"
    assert job.total == 3
    assert job.processed == 3


@pytest.mark.anyio
async def test_job_store_init_survives_corrupt_job_row(temp_db):
    """#931: a jobs row with broken errors/result JSON must not stop startup."""
    conn = get_connection(temp_db)
    upsert_job(conn, Job(id="job-ok", status="done", errors=["x"]))
    upsert_job(conn, Job(id="job-bad", status="done"))
    conn.execute("UPDATE jobs SET errors = '{broken', result = '[broken' WHERE id = 'job-bad'")
    conn.commit()
    conn.close()

    store = JobStore()
    await store.init(temp_db)

    assert store.get("job-ok").errors == ["x"]
    bad = store.get("job-bad")
    assert bad is not None and bad.errors == [] and bad.result is None


@pytest.mark.anyio
async def test_running_job_converted_to_failed_on_init(temp_db):
    """Jobs with status='running' are converted to 'failed' when JobStore reloads."""
    import time as time_mod

    conn = get_connection(temp_db)
    upsert_job(conn, Job(id="job-crash", status="running", total=5, processed=2, started_at=time_mod.time()))
    conn.close()

    store = JobStore()
    await store.init(temp_db)

    job = store.get("job-crash")
    assert job is not None
    assert job.status == "failed"
    assert any("restarted" in e for e in job.errors)

    # Also verify the DB was updated
    conn = get_connection(temp_db)
    rows = load_all_jobs(conn)
    conn.close()
    assert rows[0]["status"] == "failed"


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["pending", "running"])
async def test_reconciled_job_gets_finished_at_and_is_evictable(temp_db, status):
    """In-flight jobs failed by init() get finished_at (in memory and SQLite) so they can be evicted."""
    conn = get_connection(temp_db)
    upsert_job(conn, Job(id="job-crash", status=status, started_at=100.0))
    conn.close()

    store = JobStore(max_finished_jobs=0)
    await store.init(temp_db)

    # max_finished_jobs=0: init()'s _evict_finished() drops it only if finished_at is set
    assert store.get("job-crash") is None

    conn = get_connection(temp_db)
    rows = load_all_jobs(conn)
    conn.close()
    assert rows[0]["status"] == "failed"
    assert rows[0]["finished_at"] is not None
    assert rows[0]["finished_at"] >= 100.0

    # Same value in memory and SQLite (loaded back with a store that keeps it)
    kept = JobStore()
    await kept.init(temp_db)
    assert kept.get("job-crash").finished_at == rows[0]["finished_at"]


@pytest.mark.anyio
async def test_reconcile_keeps_existing_finished_at(temp_db):
    """A running row that already has finished_at (cancelled summarize-all) keeps its real end time."""
    conn = get_connection(temp_db)
    upsert_job(conn, Job(id="job-cancelled", status="running", started_at=100.0, finished_at=150.0))
    conn.close()

    store = JobStore()
    await store.init(temp_db)

    job = store.get("job-cancelled")
    assert job.status == "failed"
    assert job.finished_at == 150.0
    assert any("restarted" in e for e in job.errors)

    conn = get_connection(temp_db)
    rows = load_all_jobs(conn)
    conn.close()
    assert (rows[0]["status"], rows[0]["finished_at"]) == ("failed", 150.0)


@pytest.mark.anyio
async def test_reconcile_sets_finished_at_when_missing(temp_db):
    """A running row without finished_at still gets one at reconcile time (unchanged behaviour)."""
    conn = get_connection(temp_db)
    upsert_job(conn, Job(id="job-crash", status="running", started_at=100.0))
    conn.close()

    store = JobStore()
    await store.init(temp_db)

    job = store.get("job-crash")
    assert job.status == "failed"
    assert job.finished_at is not None
    assert job.finished_at > 150.0


@pytest.mark.anyio
async def test_reconcile_keeps_finished_at_of_completed_jobs(temp_db):
    """Already-finished jobs are left untouched by the startup reconcile."""
    conn = get_connection(temp_db)
    upsert_job(conn, Job(id="job-done", status="done", started_at=1.0, finished_at=2.0))
    upsert_job(conn, Job(id="job-failed", status="failed", started_at=1.0, finished_at=3.0, errors=["boom"]))
    conn.close()

    store = JobStore()
    await store.init(temp_db)

    assert (store.get("job-done").status, store.get("job-done").finished_at) == ("done", 2.0)
    failed = store.get("job-failed")
    assert (failed.status, failed.finished_at, failed.errors) == ("failed", 3.0, ["boom"])


@pytest.mark.anyio
async def test_job_result_survives_restart(temp_db):
    """Job.result (#416) must round-trip through persist() and a fresh init(), not go null.

    Regression: upsert_job()/load_all_jobs() didn't carry the `result` column at all, so a
    done job's paper_id/chunks were silently lost the moment the process restarted.
    """
    store = JobStore()
    await store.init(temp_db)
    job = await store.create(kind="ingest")
    job.status = "done"
    job.result = {"paper_id": 42, "file_name": "a.pdf", "chunks": 7, "status": "indexed"}
    await store.persist(job)

    restarted = JobStore()
    await restarted.init(temp_db)

    reloaded = restarted.get(job.id)
    assert reloaded is not None
    assert reloaded.result == job.result
    assert reloaded.to_dict()["result"] == job.result


@pytest.mark.anyio
async def test_job_with_no_result_reloads_as_none(temp_db):
    store = JobStore()
    await store.init(temp_db)
    job = await store.create(kind="ingest")
    assert job.result is None
    await store.persist(job)

    restarted = JobStore()
    await restarted.init(temp_db)

    assert restarted.get(job.id).result is None


@pytest.mark.anyio
async def test_create_before_init_raises():
    """create() before init() must fail loudly, not drop or buffer the job (#477)."""
    store = JobStore()
    with pytest.raises(RuntimeError, match="init\\(\\) must be awaited"):
        await store.create(kind="ingest")


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["create", "create_if_not_running"])
async def test_persist_failure_on_create_rolls_back_registration(temp_db, method):
    """A failing persist must not leave a pending job that blocks later creates with 409 (#720)."""
    store = JobStore()
    store._db_path = temp_db
    with patch.object(store, "_persist", side_effect=RuntimeError("db down")):
        with pytest.raises(RuntimeError, match="db down"):
            await getattr(store, method)(kind="summarize-all")
    assert store._jobs == {}
    assert store._persist_locks == {}

    job = await store.create_if_not_running(kind="summarize-all")
    assert job is not None


@pytest.mark.anyio
async def test_finished_jobs_evicted_beyond_cap_and_locks_released(temp_db):
    """In-memory finished jobs and _persist_locks plateau at the cap; DB keeps all (#751)."""
    store = JobStore(max_finished_jobs=3)
    store._db_path = temp_db
    ids = []
    for i in range(6):
        job = await store.create(kind="ingest")
        job.status = "done"
        job.finished_at = 1000.0 + i
        await store.persist(job)
        ids.append(job.id)

    assert set(store._jobs) == set(ids[3:])
    assert set(store._persist_locks) <= set(ids[3:])
    conn = get_connection(temp_db)
    assert {r["id"] for r in load_all_jobs(conn)} == set(ids)


@pytest.mark.anyio
async def test_eviction_never_drops_active_jobs(temp_db):
    store = JobStore(max_finished_jobs=1)
    store._db_path = temp_db
    active = await store.create(kind="summarize-all")
    for i in range(3):
        job = await store.create(kind="ingest")
        job.status = "done"
        job.finished_at = 1000.0 + i
        await store.persist(job)

    assert active.id in store._jobs
    assert sum(j.finished_at is not None for j in store._jobs.values()) == 1


@pytest.mark.anyio
async def test_get_or_load_returns_evicted_job_from_db(temp_db):
    """Evicted finished jobs are gone from memory but still readable via the DB (#774)."""
    store = JobStore(max_finished_jobs=1)
    store._db_path = temp_db
    ids = []
    for i in range(3):
        job = await store.create(kind="ingest")
        job.status = "done"
        job.finished_at = 1000.0 + i
        job.result = {"paper_id": i}
        await store.persist(job)
        ids.append(job.id)

    assert store.get(ids[0]) is None
    loaded = await store.get_or_load(ids[0])
    assert loaded is not None
    assert (loaded.id, loaded.status, loaded.result) == (ids[0], "done", {"paper_id": 0})
    assert store.get(ids[0]) is None  # not re-cached
    assert (await store.get_or_load(ids[2])) is store.get(ids[2])  # in-memory path
    assert await store.get_or_load("missing-id") is None


# --- Job fields are defined once (#670) ------------------------------------------


def _all_fields_non_default() -> Job:
    return Job(
        id="j-roundtrip",
        status="done",
        kind="ingest",
        total=7,
        processed=5,
        failed=2,
        errors=["e1", "e2"],
        started_at=100.5,
        finished_at=200.5,
        result={"paper_id": 3, "chunks": 9},
    )


def test_every_job_field_survives_db_roundtrip(temp_db):
    """A field added to Job but dropped on the way to/from SQLite would silently become NULL/default."""
    from dataclasses import fields

    from academic_paper.db import db_connection, load_job

    job = _all_fields_non_default()
    for f in fields(Job):  # guard the fixture itself: no field may be left at its default
        assert getattr(job, f.name) != (f.default if f.default is not f.default_factory else None), f.name
    with db_connection(temp_db) as conn:
        upsert_job(conn, job)
        loaded = Job.from_row(load_job(conn, job.id))
    assert loaded == job


def test_job_to_dict_has_all_fields_and_caps_errors():
    from dataclasses import fields

    job = _all_fields_non_default()
    job.errors = [f"e{i}" for i in range(25)]
    d = job.to_dict()
    assert set(d) == {f.name for f in fields(Job)}
    assert d["errors"] == job.errors[:10]
    assert len(job.errors) == 25  # the stored list is not truncated


def test_upsert_job_updates_existing_row_but_keeps_started_at(temp_db):
    from academic_paper.db import db_connection, load_job

    with db_connection(temp_db) as conn:
        upsert_job(conn, Job(id="j", status="running", started_at=1.0))
        upsert_job(conn, Job(id="j", status="done", started_at=999.0, finished_at=5.0, kind="k"))
        row = load_job(conn, "j")
    assert (row["status"], row["finished_at"], row["kind"]) == ("done", 5.0, "k")
    assert row["started_at"] == 1.0  # set on insert only, as before


# --- Job state transition methods (#959) ---


def test_start_sets_running_and_total():
    job = Job(id="j", status="pending")
    job.start(1)
    assert (job.status, job.total, job.finished_at) == ("running", 1, None)


def test_start_total_defaults_to_zero():
    job = Job(id="j", status="pending")
    job.start()
    assert (job.status, job.total) == ("running", 0)


def test_mark_done_sets_finished_at():
    job = Job(id="j", status="running")
    job.finish_ok()
    assert job.status == "done"
    assert job.finished_at is not None


def test_mark_done_keeps_existing_finished_at():
    job = Job(id="j", status="running", finished_at=5.0)
    job.finish_ok()
    assert (job.status, job.finished_at) == ("done", 5.0)


def test_mark_failed_sets_status_and_finished_at_together():
    job = Job(id="j", status="running")
    job.finish_failed("boom")
    assert job.status == "failed"
    assert job.finished_at is not None
    assert job.errors == ["boom"]
    assert job.failed == 1


def test_mark_failed_keeps_existing_finished_at():
    job = Job(id="j", status="running", finished_at=5.0)
    job.finish_failed("boom")
    assert (job.status, job.finished_at) == ("failed", 5.0)


def test_mark_failed_count_zero_leaves_failed_counter_and_appends_to_errors():
    job = Job(id="j", status="running", failed=2, errors=["paper_id=1: x"])
    job.finish_failed("job-level", count=0)
    assert job.failed == 2
    assert job.errors == ["paper_id=1: x", "job-level"]


def test_job_state_transitions_are_not_written_directly_by_callers():
    """The ingest / summarize-all / startup-reconcile callers go through Job methods (#959)."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "academic_paper"
    pattern = re.compile(r"\bjob\.(status|finished_at)\s*=(?!=)")
    for rel in ("services/ingest_service.py", "services/summary_service.py", "jobs.py"):
        hits = [ln for ln in (root / rel).read_text().splitlines() if pattern.search(ln)]
        assert hits == [], f"{rel}: {hits}"
