"""Summary retrieval/generation logic for the summary endpoints, extracted from server.py (#359 1/5, #618).

server.py's summary handlers stay thin FastAPI shims: they pass ``app.state.llm`` /
``app.state.summarizer`` in as arguments and call these functions. Expected failures are raised
as domain errors (NotFoundError / NotConfiguredError, #741) and mapped to HTTP by the app's
DomainError handler, so the response shape is unchanged. This module has no dependency on the FastAPI app.
"""

import asyncio
import logging

from academic_paper.config import get_settings
from academic_paper.db import (
    db_connection,
    get_all_papers_for_scoring,
    get_chunks,
    get_paper,
    get_summary,
    list_summaries,
    save_summary,
    update_paper_score,
)
from academic_paper.errors import NotConfiguredError, NotFoundError, _safe_error_message, mapped_errors
from academic_paper.models import PaperSummary
from academic_paper.scorer import compute_score
from academic_paper.services.ingest_service import _persist_shielded
from academic_paper.telemetry import get_tracer

logger = logging.getLogger(__name__)
tracer = get_tracer()


def _summary_response(paper_id: int, model: str, summary: dict, cached: bool) -> dict:
    """Build the summary response; summary fields come from PaperSummary.model_fields.

    A missing key and a NULL column (None) both fall back to the PaperSummary default (#932).
    """
    defaults = PaperSummary().model_dump()
    return {
        "paper_id": paper_id,
        "model": model,
        **{f: v if (v := summary.get(f)) is not None else defaults[f] for f in PaperSummary.model_fields},
        "cached": cached,
    }


def chunks_from_db(paper_id: int, top_k: int) -> list[dict]:
    """First top_k chunks in chunk_index order, Qdrant-shaped; the RAGSummarizer DB-order fallback (#746)."""
    with db_connection(get_settings().academic_db) as conn:
        chunks_db = get_chunks(conn, paper_id)
    return [
        {
            "payload": {
                "paper_id": paper_id,
                "page_start": chunk.get("page_start") or "unknown",
                "text": chunk["text"],
            }
        }
        for chunk in chunks_db[:top_k]
    ]


def get_cached_summary(paper_id: int) -> dict:
    """Return the cached summary only. GET is safe/idempotent (#140):
    crawler or monitoring access must never trigger LLM generation or DB
    writes. Generation lives in generate_summary().
    """
    with mapped_errors("Failed to get summary", "Failed to get summary for paper_id=%s", paper_id):
        with db_connection(get_settings().academic_db) as conn:
            paper = get_paper(conn, paper_id)
            if paper is None:
                raise NotFoundError("Paper not found")

            cached_summary = get_summary(conn, paper_id)
            if cached_summary is None:
                raise NotFoundError("Summary not generated yet — POST /papers/{paper_id}/summary to generate")
            return _summary_response(paper_id, cached_summary["model"], cached_summary, True)


def _read_paper_and_cache(paper_id: int, force: bool) -> tuple[dict, dict | None]:
    """Sync DB read for generate_summary (run via asyncio.to_thread, #742).

    Opens its own short-lived connection inside the worker thread. Raises 404
    when the paper is missing or not indexed (#1031); returns (paper, cached_summary_or_None).
    """
    with db_connection(get_settings().academic_db) as conn:
        paper = get_paper(conn, paper_id)
        if paper is None:
            raise NotFoundError("Paper not found")
        if paper["status"] != "indexed":
            # pending/failed papers have no (complete) chunks; reject instead of a 500 from the summarizer (#1031).
            # NotFoundError (404) is the only client-error DomainError in errors.py, so use it.
            raise NotFoundError("Paper not indexed")
        cached_summary = None if force else get_summary(conn, paper_id)
        return paper, cached_summary


def _save_summary_row(paper_id: int, model: str, summary: dict) -> None:
    with db_connection(get_settings().academic_db) as conn:
        save_summary(conn, paper_id, model, summary)


async def generate_summary(paper_id: int, force: bool, llm, summarizer) -> dict:
    """Generate the summary (cached result is returned unless force=True)."""
    # Read paper and cache in a short-lived connection — close before LLM await
    # to avoid holding a WAL write-lock for the full LLM timeout (#191).
    with mapped_errors("Failed to check cached summary", "Failed to check cached summary for paper_id=%s", paper_id):
        paper, cached_summary = await asyncio.to_thread(_read_paper_and_cache, paper_id, force)
        if cached_summary is not None:
            return _summary_response(paper_id, cached_summary["model"], cached_summary, True)

    # Connection closed — safe to await LLM for up to 300 s without blocking writers.
    if llm is None:
        raise NotConfiguredError("LLM not configured")

    if summarizer is None:
        raise NotConfiguredError("Summarizer not initialized")

    with mapped_errors("Summarization failed: check LLM availability", "Summarization error for paper_id=%s", paper_id):
        with tracer.start_as_current_span("summarize") as span:
            span.set_attribute("paper_id", paper_id)
            summary = await summarizer.summarize(
                paper_id, paper["file_hash"], title=paper.get("title"), file_name=paper.get("file_name")
            )

        model = llm.display_name

        # Open a fresh short-lived connection just for the write.
        await asyncio.to_thread(_save_summary_row, paper_id, model, summary)

        return _summary_response(paper_id, model, summary, False)


def score_all() -> dict:
    """Compute and store relevance scores for all papers (POST /papers/score-all).

    A per-paper failure (e.g. compute_score/update_paper_score raising) does not
    abort the whole run — it is counted in `failed`/`errors` and the loop moves
    on to the next paper (#276).
    """
    preferred = get_settings().preferred_categories_list
    with mapped_errors("Scoring failed unexpectedly", "score_all_papers failed unexpectedly"):
        with db_connection(get_settings().academic_db) as conn:
            papers = get_all_papers_for_scoring(conn)
            scored = 0
            failed = 0
            errors: list[str] = []
            for paper in papers:
                try:
                    score = compute_score(paper, preferred)
                    update_paper_score(conn, paper["id"], score)
                    scored += 1
                except Exception as e:
                    logger.exception("Scoring failed for paper_id=%s", paper.get("id"))
                    failed += 1
                    errors.append(f"paper_id={paper.get('id')}: {_safe_error_message(e)}")
        return {
            "total": len(papers),
            "scored": scored,
            "failed": failed,
            "errors": errors,
            "preferred_categories": preferred,
        }


def score_one(paper_id: int) -> dict:
    """Compute and store relevance score for a single paper (POST /papers/{id}/score)."""
    with mapped_errors("Scoring failed", "Failed to score paper_id=%s", paper_id):
        with db_connection(get_settings().academic_db) as conn:
            paper = get_paper(conn, paper_id)
            if paper is None:
                raise NotFoundError("Paper not found")
            preferred = get_settings().preferred_categories_list
            score = compute_score(paper, preferred)
            update_paper_score(conn, paper_id, score)
        return {"paper_id": paper_id, "score": score}


def list_all_summaries(limit: int, offset: int) -> dict:
    """List all paper summaries with associated paper metadata (GET /summaries)."""
    with mapped_errors("Failed to list summaries", "Failed to list summaries"):
        with db_connection(get_settings().academic_db) as conn:
            total, summaries = list_summaries(conn, limit=limit, offset=offset)
        return {"total": total, "summaries": summaries}


def _select_unsummarized() -> list:
    """Sync SELECT of indexed papers lacking a summary (run via asyncio.to_thread, #742)."""
    with db_connection(get_settings().academic_db) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT p.id, p.file_hash, p.title, p.file_name
            FROM papers p
            LEFT JOIN summaries s ON p.id = s.paper_id
            WHERE s.paper_id IS NULL AND p.status = 'indexed'
        """)
        return cursor.fetchall()


async def run_summarize_all(job_id: str, summarizer, llm, job_store) -> None:
    """Background task: summarize all indexed papers without a cached summary.

    Job state transitions and the classified ``errors`` format (#584/#474) are
    unchanged from the former server.py implementation.
    """
    job = job_store.get(job_id)
    if job is None:
        return

    try:
        # running 化の persist も try 内に置く: 失敗しても except/finally で job を
        # 終端状態にし、実行中扱いのまま 409 が続かないようにする (#642)。
        job.start()
        await job_store.persist(job)
        if summarizer is None:
            job.finish_failed("Summarizer not initialized (LLM unavailable at job start)", count=0)
            return
        rows = await asyncio.to_thread(_select_unsummarized)

        job.total = len(rows)

        model = llm.display_name

        for row in rows:
            paper_id = row[0]
            file_hash = row[1]
            row_title = row["title"]
            row_file_name = row["file_name"]
            try:
                summary = await summarizer.summarize(paper_id, file_hash, title=row_title, file_name=row_file_name)
                await asyncio.to_thread(_save_summary_row, paper_id, model, summary)
                job.processed += 1
            except Exception as e:
                logger.exception("Background summarize failed for paper_id=%s", paper_id)
                job.failed += 1
                job.errors.append(f"paper_id={paper_id}: {_safe_error_message(e)}")

        job.finish_ok()
    except Exception as e:
        logger.exception("Background summarize-all job=%s failed", job_id)
        # count=0: ジョブ全体の失敗は項目ごとの failed に数えない(従来どおり)。
        job.finish_failed(_safe_error_message(e), count=0)
    except asyncio.CancelledError:
        # CancelledError は BaseException で `except Exception` に掛からない。放置すると
        # status=running のまま finished_at だけ入って永続化され、再起動まで 409 が続く (#934)。
        # in-memory を終端状態にして(finally が persist する)再送出する。
        logger.warning("Background summarize-all job=%s cancelled", job_id)
        job.finish_failed("cancelled", count=0)
        raise
    finally:
        try:
            # 再キャンセルされても最終状態を残すため shield して settle を待つ (#872 と同じ)。
            await _persist_shielded(job_store, job)
        except Exception:
            # in-memory の job は既に終端状態。ここで投げても状態は変わらない (#642)。
            logger.error("Failed to persist final state of job=%s", job_id, exc_info=True)
