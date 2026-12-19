"""API-key authentication with scope checks (#602, parent #355).

api_key / api_keys hold every scope; ingest_api_key holds only the ingest scope
(#626). Routes enforce scopes through require_scope (e.g. routers/jobs.py).
"""

import hmac
from collections.abc import Awaitable, Callable
from enum import StrEnum

from fastapi import Header, HTTPException
from starlette.responses import JSONResponse

from academic_paper.config import get_settings


class Scope(StrEnum):
    INGEST = "ingest"
    READ = "read"
    ADMIN = "admin"


ALL_SCOPES: frozenset[Scope] = frozenset(Scope)


def resolve_scopes(
    provided: str | None, configured: list[str], ingest_keys: list[str] | tuple[str, ...] = ()
) -> frozenset[Scope] | None:
    """Return the scopes granted to ``provided``, or None if it matches no configured key.

    Compares as UTF-8 bytes so a non-ASCII header fails the comparison instead of
    raising TypeError in hmac.compare_digest (#425), and checks every candidate
    without short-circuiting (#601). ``configured`` keys get every scope;
    ``ingest_keys`` get only the ingest scope (#626).
    """
    value = (provided or "").encode("utf-8")
    full = [hmac.compare_digest(value, key.encode("utf-8")) for key in configured]
    ingest = [hmac.compare_digest(value, key.encode("utf-8")) for key in ingest_keys]
    if any(full):
        return ALL_SCOPES
    if any(ingest):
        return frozenset({Scope.INGEST})
    return None


def auth_failure(provided: str | None, required: frozenset[Scope]) -> tuple[int, str] | None:
    """(status, detail) when ``provided`` does not satisfy ``required``; None when allowed.

    Shared by the ``require_scope`` dependency and ``PreAuthBodyGuard`` so both answer identically.
    Auth disabled (no api_key / api_keys / ingest_api_key configured) allows everything.
    """
    settings = get_settings()
    if not settings.auth_enabled:
        return None
    ingest_keys = [settings.ingest_api_key] if settings.ingest_api_key else []
    granted = resolve_scopes(provided, settings.accepted_api_keys, ingest_keys)
    if granted is None:
        return 401, "Invalid or missing API key"
    if not required <= granted:
        return 403, "Insufficient scope"
    return None


def require_scope(*scopes: Scope) -> Callable[..., Awaitable[None]]:
    """FastAPI dependency factory: 401 for missing/invalid key, 403 if the key lacks a scope.

    Auth disabled (no api_key / api_keys / ingest_api_key configured) passes through.
    """
    required = frozenset(scopes)

    async def dependency(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        failure = auth_failure(x_api_key, required)
        if failure is not None:
            raise HTTPException(status_code=failure[0], detail=failure[1])

    dependency.required_scopes = required  # lets tests/test_preauth_body_guard.py compare routes with GUARDED
    return dependency


def require_any_scope(*scopes: Scope) -> Callable[..., Awaitable[frozenset[Scope]]]:
    """Like require_scope, but one of ``scopes`` is enough (#957). Returns the scopes the key holds.

    Auth disabled returns ALL_SCOPES. The route can use the result to narrow what a weaker key may see.
    """
    accepted = frozenset(scopes)

    async def dependency(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> frozenset[Scope]:
        settings = get_settings()
        if not settings.auth_enabled:
            return ALL_SCOPES
        ingest_keys = [settings.ingest_api_key] if settings.ingest_api_key else []
        granted = resolve_scopes(x_api_key, settings.accepted_api_keys, ingest_keys)
        if granted is None:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
        if accepted and not accepted & granted:
            raise HTTPException(status_code=403, detail="Insufficient scope")
        return granted

    # No all-of requirement: tests/test_preauth_body_guard.py only inspects required_scopes.
    dependency.required_scopes = frozenset()
    dependency.any_of_scopes = accepted
    return dependency


class _BodyTooLargeError(Exception):
    """Raised inside the wrapped ``receive`` to stop the app from reading more of an oversize body (#929)."""


class PreAuthBodyGuard:
    """ASGI middleware: authenticate body-carrying routes *before* the request body is read (#899).

    FastAPI parses a multipart body before it resolves route dependencies, so ``require_scope`` alone
    lets an unauthenticated client make the server read (and spool to disk) an arbitrarily large upload.
    This checks the X-API-Key header first and answers 401/403 without touching the body. The route's own
    ``require_scope`` stays in place as a second check. Only ``POST /papers/ingest`` takes a body.

    Once authenticated, a ``Content-Length`` above ``max_upload_mb`` plus ``MULTIPART_MARGIN`` is answered 413
    without reading the body (#892); the margin covers multipart boundaries and form fields so a file exactly at
    the limit is not refused here. The body bytes actually received are counted too and cut off with 413 past the
    same limit, so chunked or under-declared bodies are not spooled whole (#929); the route's own byte-counting
    check remains as a last line.
    """

    # Hand-written table: add a route that takes a body (or requires the ingest scope) here too.
    # tests/test_preauth_body_guard.py::test_every_body_route_with_ingest_scope_is_guarded fails when one is missing.
    GUARDED: dict[tuple[str, str], frozenset[Scope]] = {("POST", "/papers/ingest"): frozenset({Scope.INGEST})}
    MULTIPART_MARGIN = 1024 * 1024

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        required = None
        if scope["type"] == "http":
            path, root = scope["path"], scope.get("root_path", "")
            if root and path.startswith(root + "/"):  # behind a prefix (--root-path): route on the path below it
                path = path[len(root) :]
            required = self.GUARDED.get((scope["method"], path))
        if required is not None:
            # Starlette decodes header bytes as latin-1; do the same so both checks see the same value.
            provided = next((v.decode("latin-1") for k, v in scope["headers"] if k == b"x-api-key"), None)
            failure = auth_failure(provided, required)
            if failure is not None:
                await JSONResponse({"detail": failure[1]}, status_code=failure[0])(scope, receive, send)
                return
            # Authenticated: refuse a declared oversize body before Starlette spools it to disk (#892).
            max_mb = get_settings().max_upload_mb
            limit = max_mb * 1024 * 1024 + self.MULTIPART_MARGIN
            declared = next((v for k, v in scope["headers"] if k == b"content-length"), b"")
            if declared.isdigit() and int(declared) > limit:
                detail = f"File too large (max {max_mb} MB)"
                await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
                return
            await self._call_counting(scope, receive, send, limit, f"File too large (max {max_mb} MB)")
            return
        await self.app(scope, receive, send)

    async def _call_counting(self, scope, receive, send, limit: int, detail: str) -> None:
        """Run the app with a ``receive`` that counts body bytes; abort once they pass ``limit`` (#929).

        Covers chunked requests and a lying/short Content-Length, which the header precheck cannot see.
        On overflow we answer 413 ourselves, then raise so the app stops reading (and spooling). FastAPI turns
        a body-parse exception into its own 400, so after our 413 every later ``send`` from the app is dropped.
        If the app had already started its response, a 413 is impossible: we only raise to cut the read short.
        """
        received = 0
        started = False
        aborted = False

        async def counting_receive():
            nonlocal received, aborted
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    if not aborted and not started:
                        aborted = True
                        await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
                    aborted = True
                    raise _BodyTooLargeError
            return message

        async def guarded_send(message) -> None:
            nonlocal started
            if aborted:
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except _BodyTooLargeError:
            pass
