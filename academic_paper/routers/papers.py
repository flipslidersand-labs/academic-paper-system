"""Papers routes (ingest / list / get), extracted from server.py (#358, #617).

Path, response and OpenAPI are unchanged. require_scope (#627) is applied per route.
App-level dependencies (embedder, vector_store, active ingest tasks) are
injected via academic_paper.dependencies (#360).
"""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from academic_paper.auth import Scope, require_scope
from academic_paper.config import get_settings
from academic_paper.db import db_connection, get_paper, list_papers_filtered
from academic_paper.dependencies import get_active_ingest_tasks, get_embedder, get_vector_store
from academic_paper.errors import _http_exc_for, mapped_errors
from academic_paper.extractor import hash_file
from academic_paper.jobs import job_store
from academic_paper.services import ingest_service
from academic_paper.validators import _parse_list_field, _sanitize_text, _validate_published_date

logger = logging.getLogger(__name__)

router = APIRouter()

_DUPLICATE_DETAIL = {"indexed": "File already ingested", "pending": "File is already being ingested"}


async def _compensate_failed_ingest(vector_store, paper_id: int) -> None:
    await ingest_service.mark_paper_failed(paper_id)
    await ingest_service.compensate_qdrant(vector_store, paper_id)


_compensation_tasks: set[asyncio.Future] = set()


async def _shielded_compensate(vector_store, paper_id: int) -> None:
    """Run compensation in a task that survives caller cancellation; keep a ref so it isn't GC'd."""
    task = asyncio.ensure_future(_compensate_failed_ingest(vector_store, paper_id))
    _compensation_tasks.add(task)
    task.add_done_callback(_compensation_tasks.discard)
    await asyncio.shield(task)


@router.post("/papers/ingest", dependencies=[Depends(require_scope(Scope.INGEST))])
async def ingest_paper(
    file: UploadFile = File(...),
    title: str | None = Form(None, max_length=1000),
    authors: str | None = Form(None, max_length=10000),
    categories: str | None = Form(None, max_length=2000),
    published_date: str | None = Form(None, max_length=10),
    source: str | None = Form(None, max_length=100),
    wait: bool = Query(False, description="Process synchronously and return the indexed result (200)"),
    embedder=Depends(get_embedder),
    vector_store=Depends(get_vector_store),
    active=Depends(get_active_ingest_tasks),
):
    """Ingest a PDF paper with optional metadata.

    Accepts the upload, deduplicates by file hash, saves a 'pending' paper row,
    then processes (extract → chunk → embed → Qdrant upsert) in the background,
    returning **202** with a `job_id`. Poll `GET /jobs/{job_id}` for completion;
    on `done` the job's `result` holds `paper_id`/`chunks`.

    Set `wait=true` to process synchronously and receive the indexed result (200).

    Raises:
        HTTPException 409: File already ingested, or the same file is currently
            being ingested (existing row is 'indexed' or 'pending').
        HTTPException 413: File exceeds the max upload size.
        HTTPException 415: File is not a PDF (missing %PDF- magic bytes).
        HTTPException 422: Invalid metadata (non-ISO published_date, non-string list elements).
        HTTPException 400: Extraction / chunking / embedding error (wait=true only).
    """
    tmp_path: str | None = None
    keep_tmp = False
    try:
        _validate_published_date(published_date)
        max_bytes = get_settings().max_upload_mb * 1024 * 1024
        try:
            tmp_path = await ingest_service.stream_upload_to_tmp(file, max_bytes)
        except ingest_service.UploadTooLargeError:
            raise HTTPException(status_code=413, detail=f"File too large (max {get_settings().max_upload_mb} MB)")
        except ingest_service.NotAPdfError:
            raise HTTPException(status_code=415, detail="Not a PDF file (missing %PDF- header)")

        file_hash = await asyncio.to_thread(hash_file, tmp_path)
        file_name = ingest_service.sanitize_file_name(file.filename)

        try:
            paper_id = await asyncio.to_thread(
                ingest_service.register_paper,
                file_name,
                file_hash,
                lambda: {
                    "title": _sanitize_text(title),
                    "authors": _parse_list_field(authors, "authors"),
                    "categories": _parse_list_field(categories, "categories"),
                    "published_date": published_date or None,
                    "source": _sanitize_text(source),
                },
            )
        except ingest_service.DuplicatePaperError as dup:
            raise HTTPException(status_code=409, detail=_DUPLICATE_DETAIL[dup.status])

        if wait:
            try:
                chunks = await ingest_service.ingest_pipeline(
                    tmp_path, paper_id, file_hash, file_name, embedder=embedder, vector_store=vector_store
                )
            except ingest_service.CancelledAfterIndexed:
                # The DB write already committed: the paper is 'indexed' with its Qdrant points. Compensating
                # would leave chunks/FTS without vectors under a failed paper (#925). Just propagate the cancel.
                logger.warning("Synchronous ingest cancelled after indexed; keeping paper_id=%s", paper_id)
                raise
            except asyncio.CancelledError:
                # Client disconnect / timeout: CancelledError is a BaseException, so without this the paper
                # stays 'pending' and re-uploads 409 until restart (#852). Compensate shielded, then re-raise.
                logger.warning("Synchronous ingest cancelled for paper_id=%s", paper_id)
                try:
                    await _shielded_compensate(vector_store, paper_id)
                except asyncio.CancelledError:
                    logger.warning("Second cancel during compensation; continuing in background paper_id=%s", paper_id)
                    raise
                except Exception:
                    logger.error("Cancel compensation failed for paper_id=%s", paper_id, exc_info=True)
                raise  # re-raise the original CancelledError, not the compensation failure
            except Exception as e:
                logger.exception("Synchronous ingest failed for paper_id=%s", paper_id)
                # ingest_service.ingest_pipeline already compensates Qdrant on save_chunks failure;
                # compensate here for embed/upsert errors that leave no Qdrant data.
                await _compensate_failed_ingest(vector_store, paper_id)
                raise _http_exc_for(e, "Ingest failed: check PDF content and try again")
            return {
                "paper_id": paper_id,
                "file_name": file_name,
                "chunks": chunks,
                "status": "indexed",
            }

        try:
            job = await job_store.create(kind="ingest")
            task = asyncio.create_task(
                ingest_service.run_ingest(
                    job.id,
                    tmp_path,
                    paper_id,
                    file_hash,
                    file_name,
                    embedder=embedder,
                    vector_store=vector_store,
                    job_store=job_store,
                )
            )
        except asyncio.CancelledError:
            # Cancelled (shutdown / timeout) before a background task owns the paper: CancelledError is a
            # BaseException, so `except Exception` below would skip it and leave a pending orphan (#930).
            # (A cancel during `await to_thread(register_paper)` above is not covered: the thread still commits
            # the row and the caller never gets paper_id; _cleanup_orphaned_ingests fixes it on restart.)
            logger.warning("Async ingest cancelled before task creation for paper_id=%s", paper_id)
            try:
                await _shielded_compensate(vector_store, paper_id)
            except asyncio.CancelledError:
                logger.warning("Second cancel during compensation; continuing in background paper_id=%s", paper_id)
                raise
            except Exception:
                logger.error("Cancel compensation failed for paper_id=%s", paper_id, exc_info=True)
            raise  # re-raise the original CancelledError, not the compensation failure
        except Exception:
            # No background task owns the paper: don't leave a pending orphan that 409s re-uploads (#719).
            await ingest_service.mark_paper_failed(paper_id)
            raise
        keep_tmp = True  # background task now owns tmp cleanup
        # A task cancelled before its first step (shutdown) never enters
        # ingest_service.run_ingest's try/finally, so also unlink when the task completes (#454).
        task.add_done_callback(lambda _t, p=tmp_path: ingest_service.unlink_quiet(p))
        if active is not None:
            active.add(task)
            task.add_done_callback(active.discard)
        return JSONResponse(
            status_code=202,
            content={"job_id": job.id, "paper_id": paper_id, "status": "pending"},
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unexpected error during paper ingest")
        raise _http_exc_for(e, "Ingest failed unexpectedly")
    finally:
        if tmp_path is not None and not keep_tmp:
            ingest_service.unlink_quiet(tmp_path)


@router.get("/papers", dependencies=[Depends(require_scope(Scope.READ))])
def list_papers_endpoint(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    author: str | None = Query(None, description="Filter by author name (substring match)"),
    category: str | None = Query(None, description="Filter by category code e.g. cs.AI"),
    sort: Literal["ingested_at", "score"] = Query("ingested_at", description="Sort order"),
):
    """List papers with pagination, optional filters, and sort."""
    with mapped_errors("Failed to list papers", "Failed to list papers"):
        with db_connection(get_settings().academic_db) as conn:
            total, papers = list_papers_filtered(
                conn, limit=limit, offset=offset, author=author, category=category, sort=sort
            )
        return {"total": total, "papers": papers}


@router.get("/papers/{paper_id}", dependencies=[Depends(require_scope(Scope.READ))])
def get_paper_endpoint(paper_id: int):
    """Get paper details by ID."""
    with mapped_errors("Failed to get paper", "Failed to get paper_id=%s", paper_id):
        with db_connection(get_settings().academic_db) as conn:
            paper = get_paper(conn, paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="Paper not found")
        return paper
