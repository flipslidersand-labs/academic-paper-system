"""Regression tests for small bugs found by /repo-review (#1035)."""

import asyncio
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from qdrant_client.http.exceptions import UnexpectedResponse

from academic_paper.services import ingest_service as svc
from academic_paper.services.search_service import run_search


def test_ingest_payload_carries_page_start():
    """Without page_start in the payload the summarizer prompt says 'Page unknown' on every Qdrant hit."""
    embedder, store = MagicMock(), MagicMock()
    embedder.embed = AsyncMock(return_value=[[0.1, 0.2]])
    store.aensure_collection, store.aupsert = AsyncMock(), AsyncMock()
    with (
        patch.object(svc, "extract_text", return_value=[{"page": 3, "text": "hello"}]),
        patch.object(svc, "chunk_pages", return_value=[{"text": "hello", "page_start": 3}]),
        patch.object(svc, "db_connection"),
        patch.object(svc, "save_chunks"),
        patch.object(svc, "update_paper_status"),
    ):
        asyncio.run(svc.ingest_pipeline("/x.pdf", 7, "h", "f.pdf", embedder=embedder, vector_store=store))
    assert store.aupsert.await_args.args[0][0]["payload"]["page_start"] == 3


async def _search(temp_db, status_code, mode):
    embedder, store = MagicMock(), MagicMock()
    embedder.embed_single = AsyncMock(return_value=[0.1] * 4)
    embedder.embed = AsyncMock(return_value=[])
    store.asearch = AsyncMock(side_effect=UnexpectedResponse(status_code, "err", b"", {}))
    return await run_search(
        temp_db, embedder, store, q="q", mode=mode, limit=5, paper_id=None,
        snippet_length=200, nuggets_per_chunk=3, nugget_embed_weight=0.7,
    )  # fmt: skip


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["vector", "hybrid", "nugget"])
async def test_search_returns_empty_when_collection_is_missing(temp_db, mode):
    """Before the first ingest (or after the collection is deleted) Qdrant answers 404: an empty result, not 502."""
    assert (await _search(temp_db, 404, mode))["results"] == []


@pytest.mark.anyio
async def test_search_still_propagates_other_qdrant_errors(temp_db):
    with pytest.raises(UnexpectedResponse):
        await _search(temp_db, 500, "vector")


def test_published_date_check_uses_utc_not_server_local_date():
    """A server whose local date lags UTC must still accept today's UTC date (collectors send UTC)."""
    from academic_paper import validators

    utc_today = datetime.now(UTC).date()

    class LaggingDate(date):
        @classmethod
        def today(cls):
            return utc_today - timedelta(days=1)

    with patch.object(validators, "date", LaggingDate):
        validators._validate_published_date(utc_today.isoformat())
        with pytest.raises(HTTPException) as exc_info:
            validators._validate_published_date((utc_today + timedelta(days=1)).isoformat())
    assert exc_info.value.status_code == 422
