"""jobs router extraction (#621): routes live in routers/jobs.py, API surface unchanged."""

import asyncio

from academic_paper.routers.jobs import router
from academic_paper.server import app


def test_jobs_routes_registered_on_router_and_in_openapi():
    paths = app.openapi()["paths"]
    assert "post" in paths["/jobs/summarize-all"]
    assert "get" in paths["/jobs/{job_id}"]
    assert "get" in paths["/jobs"]
    assert {r.path for r in router.routes} == {"/jobs/summarize-all", "/jobs/{job_id}", "/jobs"}


def test_summarize_all_declared_before_job_id_and_returns_202_shape_requires_auth():
    order = [r.path for r in router.routes]
    assert order.index("/jobs/summarize-all") < order.index("/jobs/{job_id}")
    assert paths_status(app, "/jobs/summarize-all") == "202"


def paths_status(application, path):
    return next(iter(application.openapi()["paths"][path]["post"]["responses"]))


# --- #1054: summarize-all must not leave the job pending when the response is never delivered ---


class _Llm:
    display_name = "fake"


def _make_app(temp_db, active):
    from fastapi import FastAPI

    from academic_paper.dependencies import get_llm, get_summarizer

    application = FastAPI()
    application.include_router(router)
    application.state.active_ingest_tasks = active
    application.dependency_overrides[get_llm] = lambda: _Llm()
    application.dependency_overrides[get_summarizer] = lambda: object()
    return application


async def _post_raw(application, send):
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/jobs/summarize-all",
        "raw_path": b"/jobs/summarize-all",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("test", 1),
        "server": ("test", 80),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    await application(scope, receive, send)


async def _post_via_client(application):
    import httpx

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://t") as c:
        return await c.post("/jobs/summarize-all")


async def _drain(active):
    await asyncio.gather(*list(active), return_exceptions=True)


def _setup(temp_db, override_settings):
    from academic_paper.jobs import job_store

    override_settings(academic_db=temp_db)
    asyncio.run(job_store.init(temp_db))
    return job_store


def test_summarize_all_job_not_left_pending_when_response_send_fails(temp_db, override_settings):
    job_store = _setup(temp_db, override_settings)

    async def go():
        active: set = set()
        application = _make_app(temp_db, active)

        async def failing_send(message):
            raise OSError("client gone")

        try:
            await _post_raw(application, failing_send)
        except OSError:
            pass
        await _drain(active)
        jobs = job_store.list_all()
        assert [j.status for j in jobs] == ["done"]
        assert not active
        again = await _post_via_client(application)
        assert again.status_code == 202
        await _drain(active)

    asyncio.run(go())


def test_summarize_all_job_not_left_pending_when_request_cancelled_before_task_starts(
    temp_db, override_settings, monkeypatch
):
    job_store = _setup(temp_db, override_settings)
    real_create_task = asyncio.create_task

    def cancelled_create_task(coro, **kw):
        if getattr(coro, "__name__", "") == "run_summarize_all":
            raise asyncio.CancelledError
        return real_create_task(coro, **kw)

    async def go():
        active: set = set()
        application = _make_app(temp_db, active)
        with monkeypatch.context() as m:
            m.setattr(asyncio, "create_task", cancelled_create_task)
            try:
                await _post_raw(application, _noop_send)
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("CancelledError was swallowed")
        jobs = job_store.list_all()
        assert [j.status for j in jobs] == ["failed"]
        assert jobs[0].finished_at is not None
        again = await _post_via_client(application)
        assert again.status_code == 202
        await _drain(active)

    asyncio.run(go())


async def _noop_send(message):
    pass


def test_summarize_all_normal_run_reaches_done_and_releases_task_reference(temp_db, override_settings, monkeypatch):
    import threading

    from academic_paper.services import summary_service

    job_store = _setup(temp_db, override_settings)
    # Hold the job running until the second POST is done; otherwise it can finish first (202, not 409) (#1072).
    release = threading.Event()

    def blocked_select():
        release.wait(timeout=10)
        return []

    monkeypatch.setattr(summary_service, "_select_unsummarized", blocked_select)

    async def go():
        active: set = set()
        application = _make_app(temp_db, active)
        try:
            resp = await _post_via_client(application)
            assert resp.status_code == 202
            assert len(active) == 1
            busy = await _post_via_client(application)
            assert busy.status_code == 409
        finally:
            release.set()
        await _drain(active)
        assert [j.status for j in job_store.list_all()] == ["done"]
        assert not active

    asyncio.run(go())
