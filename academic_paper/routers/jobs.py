"""Jobs routes (summarize-all / get / list), extracted from server.py (#359 4/5, #621).

Path, status code and OpenAPI are unchanged. require_scope (#627) is applied per route. llm / summarizer are injected via academic_paper.dependencies (#360).
 ``/jobs/summarize-all`` is declared before ``/jobs/{job_id}``.
"""

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Query

from academic_paper.auth import Scope, require_any_scope, require_scope
from academic_paper.dependencies import get_active_ingest_tasks, get_llm, get_summarizer
from academic_paper.jobs import job_store
from academic_paper.services.summary_service import run_summarize_all

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/jobs/summarize-all", status_code=202, dependencies=[Depends(require_scope(Scope.ADMIN))])
async def start_summarize_all(
    llm=Depends(get_llm), summarizer=Depends(get_summarizer), active=Depends(get_active_ingest_tasks)
):
    """Start a background job to summarize all papers without a cached summary.

    Started with asyncio.create_task, not BackgroundTasks: those run only after the response is sent, so a
    send error or cancel left the job pending and re-submits 409 until restart (#1054).
    """
    if llm is None or summarizer is None:
        raise HTTPException(status_code=503, detail="LLM not configured")

    job = await job_store.create_if_not_running(kind="summarize-all")
    if job is None:
        raise HTTPException(status_code=409, detail="A summarize-all job is already running")
    coro = run_summarize_all(job.id, summarizer, llm, job_store)
    try:
        task = asyncio.create_task(coro)
    except BaseException:
        # Error or cancel before a task owns the job (CancelledError is a BaseException): fail it so it
        # does not stay pending and 409 re-submits.
        coro.close()
        job.finish_failed("Failed to start job", count=0)
        try:
            await asyncio.shield(job_store.persist(job))
        except Exception:
            logger.error("Failed to persist final state of job=%s", job.id, exc_info=True)
        raise
    if active is not None:
        # Keep a reference so the task isn't garbage-collected; shutdown waits on this set.
        active.add(task)
        task.add_done_callback(active.discard)
    return {"job_id": job.id, "status": job.status}


@router.get("/jobs/{job_id}")
async def get_job_endpoint(
    job_id: str, granted: frozenset[Scope] = Depends(require_any_scope(Scope.READ, Scope.INGEST))
):
    """Get status of a background job by ID (evicted finished jobs are read from SQLite, #774).

    A key with READ sees every job. An ingest-only key sees only kind=ingest jobs so a collector can poll
    what it submitted (#957). For it, a missing job and a non-ingest job both answer 403, so the response
    does not reveal whether a given id exists.
    """
    job = await job_store.get_or_load(job_id)
    if Scope.READ not in granted and (job is None or job.kind != "ingest"):
        raise HTTPException(status_code=403, detail="Insufficient scope")
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@router.get("/jobs", dependencies=[Depends(require_scope(Scope.READ))])
def list_jobs_endpoint(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """List background jobs, newest first, with pagination (#190 auth, #752 paging).

    Covers in-memory jobs only; finished jobs evicted to SQLite are out of scope (fetch via GET /jobs/{id}).
    """
    # reversed() first so jobs with equal started_at keep newest-created first (sorted is stable).
    jobs = sorted(reversed(job_store.list_all()), key=lambda j: j.started_at, reverse=True)
    return {"total": len(jobs), "jobs": [j.to_dict() for j in jobs[offset : offset + limit]]}
