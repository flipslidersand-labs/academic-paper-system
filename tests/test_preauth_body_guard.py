"""PreAuthBodyGuard: POST /papers/ingest is authenticated before the multipart body is read (#899)."""

import asyncio
from unittest.mock import patch

import httpx
import pytest
from fastapi import Depends, FastAPI, File, UploadFile

from academic_paper.auth import PreAuthBodyGuard, Scope, require_scope
from academic_paper.config import get_settings

_BOUNDARY = "xBOUNDARYx"
_CHUNK = b"\0" * (64 * 1024)
_CHUNKS = 160  # ~10 MiB


def _make_app() -> FastAPI:
    app = FastAPI()

    @app.post("/papers/ingest", dependencies=[Depends(require_scope(Scope.INGEST))])
    async def ingest(file: UploadFile = File(...)):
        return {"ok": True, "filename": file.filename}

    @app.post("/other", dependencies=[Depends(require_scope(Scope.ADMIN))])
    async def other():
        return {"ok": True}

    app.add_middleware(PreAuthBodyGuard)
    return app


class _Counting:
    """ASGI wrapper that counts request-body bytes the app consumed before it answered."""

    def __init__(self, app):
        self.app = app
        self.read = 0
        self.read_at_response = None

    async def __call__(self, scope, receive, send):
        async def rx():
            msg = await receive()
            if msg["type"] == "http.request":
                self.read += len(msg.get("body", b""))
            return msg

        async def tx(msg):
            if msg["type"] == "http.response.start" and self.read_at_response is None:
                self.read_at_response = self.read
            await send(msg)

        await self.app(scope, rx, tx)


async def _body():
    yield f'--{_BOUNDARY}\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n%PDF-'.encode()
    for _ in range(_CHUNKS):
        yield _CHUNK
    yield f"\r\n--{_BOUNDARY}--\r\n".encode()


async def _post_async(
    path: str, key: str | None, counting: _Counting, root_path: str = "", content_length: str | None = None
):
    headers: dict[str, str | bytes] = {"content-type": f"multipart/form-data; boundary={_BOUNDARY}"}
    if key is not None:
        headers["X-API-Key"] = key.encode("latin-1")  # bytes: httpx rejects non-ASCII str headers
    if content_length is not None:  # an async-generator body is sent chunked, so declare the length explicitly
        headers["Content-Length"] = content_length
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=counting, root_path=root_path), base_url="http://t"
    ) as c:
        return await c.post(path, content=_body(), headers=headers)


def _post(path: str, key: str | None, counting: _Counting, root_path: str = "", content_length: str | None = None):
    return asyncio.run(_post_async(path, key, counting, root_path, content_length))


@pytest.fixture
def keys():
    s = get_settings()
    with patch.object(s, "api_key", "full"), patch.object(s, "api_keys", ""), patch.object(s, "ingest_api_key", "ing"):
        yield


@pytest.mark.parametrize("key", [None, "wrong", "ï"])
def test_bad_key_is_rejected_without_reading_the_body(keys, key):
    counting = _Counting(_make_app())
    r = _post("/papers/ingest", key, counting)
    assert r.status_code == 401
    assert r.json() == {"detail": "Invalid or missing API key"}
    assert counting.read_at_response is not None
    assert counting.read_at_response < len(_CHUNK) * _CHUNKS // 10  # not the ~10 MiB upload


def test_bad_key_is_rejected_before_the_body_behind_a_root_path(keys):
    """--root-path: scope["path"] carries the prefix; the guard must still match /papers/ingest."""
    counting = _Counting(_make_app())
    r = _post("/api/papers/ingest", None, counting, root_path="/api")
    assert r.status_code == 401
    assert counting.read_at_response < len(_CHUNK) * _CHUNKS // 10


@pytest.mark.parametrize("key", ["full", "ing"])
def test_valid_key_reaches_the_route(keys, key):
    counting = _Counting(_make_app())
    r = _post("/papers/ingest", key, counting)
    assert r.status_code == 200
    assert r.json()["filename"] == "a.pdf"


def test_ingest_scope_is_not_demanded_of_other_routes(keys):
    """The guard only covers POST /papers/ingest; /other keeps its own require_scope (403 for an ingest key)."""
    counting = _Counting(_make_app())
    r = _post("/other", "ing", counting)
    assert r.status_code == 403


def test_auth_disabled_passes_through():
    s = get_settings()
    with patch.object(s, "api_key", ""), patch.object(s, "api_keys", ""), patch.object(s, "ingest_api_key", ""):
        r = _post("/papers/ingest", None, _Counting(_make_app()))
    assert r.status_code == 200


def test_real_app_rejects_before_the_body_and_keeps_security_headers(keys):
    from academic_paper.server import app

    counting = _Counting(app)
    r = _post("/papers/ingest", None, counting)
    assert r.status_code == 401
    assert counting.read_at_response < len(_CHUNK) * _CHUNKS // 10
    assert r.headers["x-content-type-options"] == "nosniff"


# --- Content-Length precheck after authentication (#892) -------------------------------------------------

_BODY_LEN = len(_CHUNK) * _CHUNKS + 200  # ~10 MiB multipart body (the part headers/boundaries add < 200 bytes)


@pytest.fixture
def small_limit():
    """max_upload_mb=1 -> the guard rejects a declared Content-Length above 1 MiB + the multipart margin."""
    with patch.object(get_settings(), "max_upload_mb", 1):
        yield


def test_oversized_content_length_is_413_without_reading_the_body(keys, small_limit):
    counting = _Counting(_make_app())
    r = _post("/papers/ingest", "ing", counting, content_length=str(_BODY_LEN))
    assert r.status_code == 413
    assert r.json() == {"detail": "File too large (max 1 MB)"}
    assert counting.read_at_response is not None
    assert counting.read_at_response < len(_CHUNK) * _CHUNKS // 10  # not the ~10 MiB upload


def test_oversized_content_length_never_reaches_stream_upload_to_tmp(keys, small_limit):
    from academic_paper.server import app

    counting = _Counting(app)
    with patch("academic_paper.services.ingest_service.stream_upload_to_tmp") as stream:
        r = _post("/papers/ingest", "ing", counting, content_length=str(_BODY_LEN))
    assert r.status_code == 413
    stream.assert_not_called()
    assert counting.read_at_response < len(_CHUNK) * _CHUNKS // 10
    assert r.headers["x-content-type-options"] == "nosniff"


def test_bad_key_still_gets_401_for_an_oversized_content_length(keys, small_limit):
    r = _post("/papers/ingest", "wrong", _Counting(_make_app()), content_length=str(_BODY_LEN))
    assert r.status_code == 401


def test_oversized_content_length_is_413_when_auth_is_disabled(small_limit):
    s = get_settings()
    with patch.object(s, "api_key", ""), patch.object(s, "api_keys", ""), patch.object(s, "ingest_api_key", ""):
        r = _post("/papers/ingest", None, _Counting(_make_app()), content_length=str(_BODY_LEN))
    assert r.status_code == 413


def test_content_length_within_limit_plus_margin_reaches_the_route(keys):
    """~10 MiB body with a 10 MB limit: the multipart overhead alone must not trip the precheck."""
    with patch.object(get_settings(), "max_upload_mb", 10):
        r = _post("/papers/ingest", "ing", _Counting(_make_app()), content_length=str(_BODY_LEN))
    assert r.status_code == 200


def test_chunked_body_over_limit_is_413_and_reading_stops(keys, small_limit):
    """No Content-Length (chunked): the guard counts received bytes and cuts off past limit + margin (#929)."""
    counting = _Counting(_make_app())
    r = _post("/papers/ingest", "ing", counting)
    assert r.status_code == 413
    assert r.json() == {"detail": "File too large (max 1 MB)"}
    assert counting.read < len(_CHUNK) * _CHUNKS // 2  # stopped well before the ~10 MiB upload ends


def test_chunked_body_over_limit_is_413_on_the_real_app(keys, small_limit):
    from academic_paper.server import app

    counting = _Counting(app)
    with patch("academic_paper.services.ingest_service.stream_upload_to_tmp") as stream:
        r = _post("/papers/ingest", "ing", counting)
    assert r.status_code == 413
    stream.assert_not_called()
    assert counting.read < len(_CHUNK) * _CHUNKS // 2


def test_chunked_body_within_limit_reaches_the_route(keys):
    with patch.object(get_settings(), "max_upload_mb", 10):
        r = _post("/papers/ingest", "ing", _Counting(_make_app()))
    assert r.status_code == 200


@pytest.mark.parametrize("value", ["abc", "-5", ""])
def test_malformed_content_length_does_not_disable_the_byte_count(keys, small_limit, value):
    r = _post("/papers/ingest", "ing", _Counting(_make_app()), content_length=value)
    assert r.status_code == 413


def test_underdeclared_content_length_is_still_cut_off(keys, small_limit):
    """A Content-Length under the limit with a larger actual body: the counted bytes decide."""
    counting = _Counting(_make_app())
    r = _post("/papers/ingest", "ing", counting, content_length="1000")
    assert r.status_code == 413
    assert counting.read < len(_CHUNK) * _CHUNKS // 2


def test_overflow_after_the_response_started_just_aborts_the_read(small_limit):
    """If the app already began answering, 413 is impossible; the guard must still stop the read without crashing."""
    seen = {}

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        try:
            while True:
                await receive()
        except Exception as e:  # noqa: BLE001 - recording whatever aborts the read
            seen["exc"] = type(e).__name__
            raise

    sent = []
    big = {"type": "http.request", "body": b"\0" * (3 * 1024 * 1024), "more_body": True}

    async def receive():
        return big

    async def send(msg):
        sent.append(msg["type"])

    scope = {"type": "http", "method": "POST", "path": "/papers/ingest", "headers": []}
    with patch.object(get_settings(), "api_key", ""), patch.object(get_settings(), "ingest_api_key", ""):
        asyncio.run(PreAuthBodyGuard(app)(scope, receive, send))
    assert seen["exc"] == "_BodyTooLargeError"
    assert sent == ["http.response.start"]


def test_unguarded_route_receive_is_not_wrapped(keys, small_limit):
    """Only GUARDED routes get the counting receive; others see the server's own callable."""
    got = {}

    async def app(scope, receive, send):
        got["receive"] = receive

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        pass

    scope = {"type": "http", "method": "POST", "path": "/other", "headers": []}
    asyncio.run(PreAuthBodyGuard(app)(scope, receive, send))
    assert got["receive"] is receive


# --- GUARDED stays in step with the routes (#963) --------------------------------------------------------


def _required_scopes(dependant) -> set[Scope]:
    """Scopes asked for by ``require_scope`` anywhere in the route's dependency tree."""
    found: set[Scope] = set(getattr(dependant.call, "required_scopes", ()))
    for sub in dependant.dependencies:
        found |= _required_scopes(sub)
    return found


def _api_routes(app: FastAPI) -> list:
    """Every API route with its full path, including routes added through ``include_router``.

    Newer FastAPI keeps included routers lazy (``app.routes`` holds a placeholder), so go through
    ``iter_route_contexts`` when it exists; the context exposes the effective path, methods and dependant.
    """
    from fastapi.routing import APIRoute

    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:  # older FastAPI: include_router copies the routes into app.routes
        candidates = list(app.routes)
    else:
        candidates = list(iter_route_contexts(app.routes))
    return [c for c in candidates if isinstance(getattr(c, "original_route", c), APIRoute)]


def _unguarded(app: FastAPI) -> list[str]:
    """Routes that take a request body or require the ingest scope but are missing from GUARDED."""
    missing = []
    for route in _api_routes(app):
        takes_body = route.body_field is not None
        if not takes_body and Scope.INGEST not in _required_scopes(route.dependant):
            continue
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            required = PreAuthBodyGuard.GUARDED.get((method, route.path))
            if required is None or not _required_scopes(route.dependant) <= required:
                missing.append(f"{method} {route.path}")
    return missing


def test_every_body_route_with_ingest_scope_is_guarded():
    """A body-carrying (multipart/JSON) route or an ingest-scope route must be listed in GUARDED, else the body
    is read before authentication."""
    from academic_paper.server import app

    assert _unguarded(app) == []


def test_every_guarded_entry_is_a_real_route():
    """A renamed route leaves a stale GUARDED entry that silently stops protecting anything."""
    from academic_paper.server import app

    routes = {(m, r.path) for r in _api_routes(app) for m in r.methods}
    assert set(PreAuthBodyGuard.GUARDED) <= routes


def test_unlisted_body_route_is_detected():
    """The check itself fails when a body route is added without a GUARDED entry."""
    app = _make_app()

    @app.post("/papers/new-upload")
    async def new_upload(file: UploadFile = File(...)):
        return {"ok": True}

    @app.post("/papers/new-ingest", dependencies=[Depends(require_scope(Scope.INGEST))])
    async def new_ingest():
        return {"ok": True}

    assert _unguarded(app) == ["POST /papers/new-upload", "POST /papers/new-ingest"]


def test_renamed_ingest_route_is_detected():
    app = FastAPI()

    @app.post("/papers/ingest-v2", dependencies=[Depends(require_scope(Scope.INGEST))])
    async def ingest(file: UploadFile = File(...)):
        return {"ok": True}

    assert _unguarded(app) == ["POST /papers/ingest-v2"]
