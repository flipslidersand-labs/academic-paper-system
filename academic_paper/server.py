"""FastAPI server for academic paper ingestion and retrieval."""

import asyncio
import base64
import hashlib
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from academic_paper.auth import PreAuthBodyGuard, Scope, require_scope
from academic_paper.config import Settings, get_settings
from academic_paper.db import (
    count_rows,
    db_connection,
    init_db,
    list_paper_ids_by_status,
    update_paper_status,
)
from academic_paper.embedder import EmbedderClient
from academic_paper.errors import DomainError, classify_error, mapped_errors
from academic_paper.jobs import job_store
from academic_paper.llm import get_llm_client
from academic_paper.logging_config import configure_logging
from academic_paper.routers.jobs import router as jobs_router
from academic_paper.routers.papers import router as papers_router
from academic_paper.routers.summary import router as summary_router
from academic_paper.services.search_service import SEARCH_MODES, run_search
from academic_paper.services.summary_service import chunks_from_db
from academic_paper.summarizer import RAGSummarizer
from academic_paper.telemetry import get_tracer, setup_telemetry
from academic_paper.vector_store import QdrantStore

logger = logging.getLogger(__name__)

# Max seconds shutdown waits for in-flight ingest tasks before cancelling them (#194).
INGEST_SHUTDOWN_TIMEOUT_S = 30.0
tracer = get_tracer()


async def _probe_startup_health(app: FastAPI) -> None:
    """Probe Qdrant and embedding-svc at startup; log warnings on failure."""
    try:
        await app.state.vector_store.aping()
        logger.info("Startup probe OK: Qdrant")
    except Exception:
        logger.warning(
            "Startup probe: Qdrant unreachable at %s — ingest/search will fail until available",
            get_settings().qdrant_url,
        )

    try:
        await app.state.embedder.health(timeout=2.0)
        logger.info("Startup probe OK: embedding-svc")
    except Exception:
        logger.warning(
            "Startup probe: embedding-svc unreachable at %s — ingest/search will fail until available",
            app.state.embedder.base_url,
        )


async def _cleanup_orphaned_ingests(app: FastAPI) -> None:
    """On startup, mark papers stuck in 'pending' as 'failed' and remove orphaned Qdrant vectors.

    A paper stays 'pending' when the server is killed mid-ingest (after Qdrant
    upsert but before save_chunks commits).  The JobStore already marks the
    corresponding job 'failed'; this function ensures the paper row and any
    partially-uploaded vectors are also cleaned up so the file can be re-ingested.
    """
    try:

        def _list_stuck() -> list:
            with db_connection(get_settings().academic_db) as conn:
                return list_paper_ids_by_status(conn, "pending")

        def _mark_failed(pid: int) -> None:
            with db_connection(get_settings().academic_db) as conn:
                update_paper_status(conn, pid, "failed")

        stuck_ids = await asyncio.to_thread(_list_stuck)
        if not stuck_ids:
            return
        logger.warning("Startup: found %d papers stuck in 'pending'; cleaning up Qdrant vectors", len(stuck_ids))
        for paper_id in stuck_ids:
            try:
                await app.state.vector_store.adelete_by_paper_id(paper_id)
            except Exception as exc:
                logger.warning("Startup cleanup: Qdrant delete failed for paper_id=%s: %s", paper_id, exc)
            await asyncio.to_thread(_mark_failed, paper_id)
    except Exception as exc:
        logger.warning("Startup cleanup failed (non-fatal): %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and services on startup."""
    s = get_settings()
    configure_logging(level=s.log_level, fmt=s.log_format)
    # Fail closed: no API key configured and auth not explicitly disabled (#646).
    if not s.auth_enabled and not s.auth_disabled:
        raise RuntimeError(
            "API_KEY / API_KEYS is not set. Refusing to start with unauthenticated endpoints; "
            "set API_KEY (or API_KEYS), or set AUTH_DISABLED=true to run without authentication explicitly (#646)."
        )
    setup_telemetry(app, s.otel_endpoint)
    init_db(s.academic_db)
    await job_store.init(s.academic_db)
    # Separate clients: embedding batches can take 60–120 s for large PDFs
    # (EMBEDDING_TIMEOUT); Qdrant calls are fast point operations (QDRANT_TIMEOUT).
    # Using qdrant_timeout for both caused ReadTimeout on big ingest batches (#153).
    embed_client = httpx.AsyncClient(timeout=s.embedding_timeout)
    app.state.embedder = EmbedderClient(client=embed_client)
    app.state.vector_store = QdrantStore()
    # Ollama gets a lifespan-managed persistent AsyncClient so TCP connections are
    # reused across summarize-all iterations (#192). The client is injected (not
    # owned by the LLM client), so this lifespan closes it.
    ollama_http_client: httpx.AsyncClient | None = None
    provider = s.llm_provider
    if provider == "ollama" or (provider == "auto" and not s.google_api_key and s.ollama_url):
        ollama_http_client = httpx.AsyncClient(timeout=s.ollama_timeout)
    llm_client = get_llm_client(http_client=ollama_http_client)
    app.state.llm = llm_client
    if llm_client is not None:
        app.state.summarizer = RAGSummarizer(
            llm_client, app.state.vector_store, app.state.embedder, chunk_loader=chunks_from_db
        )
    else:
        app.state.summarizer = None
    # Track active background ingest tasks so shutdown can wait for them (#194).
    app.state.active_ingest_tasks: set[asyncio.Task] = set()
    # Keep a reference so the task isn't garbage-collected mid-flight
    # (documented asyncio pitfall), and cancel it on shutdown.
    app.state.probe_task = asyncio.create_task(_probe_startup_health(app))
    await _cleanup_orphaned_ingests(app)
    if not s.auth_enabled:
        logger.warning("AUTH_DISABLED=true — all endpoints (including write endpoints) are unauthenticated (#241)")
    yield
    # Graceful shutdown: wait up to 30 s for in-flight ingest tasks (#194).
    active = list(app.state.active_ingest_tasks)
    if active:
        logger.info("Shutdown: waiting for %d active ingest task(s) (timeout 30s)", len(active))
        try:
            await asyncio.wait_for(asyncio.gather(*active, return_exceptions=True), timeout=INGEST_SHUTDOWN_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning("Shutdown: ingest tasks did not finish in 30s; cancelling")
            for t in active:
                t.cancel()
    app.state.probe_task.cancel()
    await embed_client.aclose()
    if app.state.llm is not None:
        await app.state.llm.aclose()
    if ollama_http_client is not None:
        await ollama_http_client.aclose()
    await app.state.vector_store.aclose()


# /docs, /redoc and /openapi.json are unauthenticated and enumerate every endpoint, so they
# are off unless ENABLE_DOCS=true is set explicitly (#648).
def _docs_kwargs(enabled: bool) -> dict[str, None]:
    return {} if enabled else {"docs_url": None, "redoc_url": None, "openapi_url": None}


_frontend_dir = Path(__file__).parent.parent / "frontend"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a fully wired FastAPI app: exception handler, /metrics, routers, middleware and /ui.

    Every call returns an independent instance (own state, routes and middleware). `settings` decides
    whether /docs is exposed; it defaults to the process-wide get_settings(). Everything else
    (lifespan, routers, auth) keeps reading get_settings(), as it did before this factory existed (#967).
    """
    app = FastAPI(
        title="Academic Paper System",
        lifespan=lifespan,
        **_docs_kwargs((settings or get_settings()).enable_docs),
    )

    @app.exception_handler(DomainError)
    async def _domain_error_handler(_request: Request, exc: DomainError) -> JSONResponse:
        """Service-layer DomainError -> HTTP, same {"detail": ...} body as HTTPException (#741)."""
        info = classify_error(exc)
        return JSONResponse(status_code=info.status, content={"detail": info.public_message})

    # /metrics is added by Instrumentator.expose() rather than manually registered, so it
    # must be gated the same way as every other route: pass require_scope(Scope.ADMIN) as a
    # dependency (#299 — request-path counters and latency histograms are otherwise
    # readable without auth whenever API_KEY is set).
    Instrumentator().instrument(app).expose(app, dependencies=[Depends(require_scope(Scope.ADMIN))])

    app.include_router(papers_router)
    app.include_router(jobs_router)
    app.include_router(summary_router)

    @app.get("/search", dependencies=[Depends(require_scope(Scope.READ))])
    async def search(
        q: str = Query(..., min_length=1, max_length=1000),
        mode: str = Query("hybrid", pattern=f"^({'|'.join(SEARCH_MODES)})$"),
        limit: int = Query(10, ge=1, le=100),
        paper_id: int | None = Query(None),
        snippet_length: int = Query(
            200, ge=0, description="Max snippet length (0=full text); affects keyword/vector/hybrid only"
        ),
        nuggets_per_chunk: int = Query(3, ge=1, le=10, description="Sentences per chunk (nugget mode only)"),
        nugget_embed_weight: float = Query(
            0.7,
            ge=0.0,
            le=1.0,
            description="Embedding weight in nugget hybrid scoring: 0=BM25-only, 1=embed-only "
            "(nugget mode only; nugget-rag-eval #11 found 0.7 optimal)",
        ),
    ):
        """Search papers using vector, keyword, hybrid, or nugget mode.

        nugget mode: runs hybrid search then extracts the top-N most query-relevant
        sentences from each chunk instead of returning the full snippet. Reduces
        context length by ~68% while maintaining Recall@5.
        """
        with mapped_errors("Search failed: check query and try again", "Search error for query=%r mode=%s", q, mode):
            return await run_search(
                get_settings().academic_db,
                app.state.embedder,
                app.state.vector_store,
                q=q,
                mode=mode,
                limit=limit,
                paper_id=paper_id,
                snippet_length=snippet_length,
                nuggets_per_chunk=nuggets_per_chunk,
                nugget_embed_weight=nugget_embed_weight,
            )

    @app.get("/health")
    async def health():
        """Qdrant / embedding-svc 疎通チェック。全アップストリーム障害時は HTTP 503 を返す (#195)。"""
        status = {"qdrant": "ok", "embedding_svc": "ok"}
        overall = "ok"

        try:
            await app.state.vector_store.aping()
        except Exception:
            status["qdrant"] = "error"
            overall = "degraded"

        try:
            await app.state.embedder.health()
        except Exception as exc:
            status["embedding_svc"] = "error"
            # Distinguish a rejected key (hybrid/ingest dead) from an unreachable host (#793). /health is
            # unauthenticated, so the reason goes to the log only, not the response body (#1037).
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
                reason = "unauthorized"
            elif isinstance(exc, httpx.TransportError):
                reason = "unreachable"
            else:
                reason = "error"
            logger.warning("/health: embedding-svc check failed (reason=%s)", reason)
            overall = "degraded"

        http_status = 503 if overall == "degraded" else 200
        return JSONResponse(content={"status": overall, **status}, status_code=http_status)

    @app.get("/stats", dependencies=[Depends(require_scope(Scope.READ))])
    def stats():
        """DB統計情報"""
        with mapped_errors("Failed to get stats", "Failed to get stats"):
            with db_connection(get_settings().academic_db) as conn:
                counts = count_rows(conn)
                try:
                    qdrant_points = app.state.vector_store.count_points()
                except Exception:
                    qdrant_points = -1
            return {**counts, "qdrant_points": qdrant_points}

    # Registered before _security_headers so the 401/403 it returns still gets the security headers (#899).
    app.add_middleware(PreAuthBodyGuard)

    ui_csp_value = (
        _ui_csp(_index.read_text(encoding="utf-8")) if (_index := _frontend_dir / "index.html").exists() else None
    )

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        """nosniff / frame / referrer headers on every response; CSP on the /ui shell (#734)."""
        if _is_cross_origin_write(request):
            response = JSONResponse(status_code=403, content={"detail": "Cross-origin request refused"})
        else:
            response = await call_next(request)
        for name, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        path = request.url.path
        if ui_csp_value and (path == "/ui" or path.startswith("/ui/")):
            response.headers.setdefault("Content-Security-Policy", ui_csp_value)
        return response

    # Serve frontend at /ui — must be mounted after all API routes
    if _frontend_dir.exists():
        app.mount("/ui", StaticFiles(directory=str(_frontend_dir), html=True), name="ui")

    return app


def _is_cross_origin_write(request: Request) -> bool:
    """True for a state-changing request whose Origin differs from Host while no API key is configured.

    With AUTH_DISABLED a malicious page could fire a preflight-free multipart POST at loopback. Browsers
    always send Origin on such requests; non-browser clients (curl, scripts) send none and pass (#1037).
    With auth enabled the API key is the credential (a cross-site page cannot set X-API-Key), so skip.
    """
    if request.method in ("GET", "HEAD", "OPTIONS") or get_settings().auth_enabled:
        return False
    origin = request.headers.get("origin")
    if origin is None:
        return False
    return urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()


def _inline_script_hashes(html: str) -> list[str]:
    """CSP 'sha256-...' sources for each inline <script> block, so no 'unsafe-inline' is needed."""
    blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S)
    return [f"'sha256-{base64.b64encode(hashlib.sha256(b.encode()).digest()).decode()}'" for b in blocks]


def _ui_csp(index_html: str) -> str:
    # Alpine's CDN build evaluates x-* expressions via new Function, hence 'unsafe-eval' (#734);
    # migrating to @alpinejs/csp would remove it. style-src keeps 'unsafe-inline' for the <style> block.
    script_src = " ".join(["'self'", "https://cdn.jsdelivr.net", "'unsafe-eval'", *_inline_script_hashes(index_html)])
    return (
        f"default-src 'self'; script-src {script_src}; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}

if TYPE_CHECKING:
    app: FastAPI


def __getattr__(name: str):
    """ASGI entrypoint (`uvicorn academic_paper.server:app`), built on first access (PEP 562).

    Importing this module must not call get_settings() (#968); the first `server.app` builds the one
    instance the process serves and stores it in globals(), so later lookups return the same object.
    """
    if name == "app":
        built = create_app()
        globals()["app"] = built
        return built
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
