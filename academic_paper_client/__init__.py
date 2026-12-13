"""I/O-free core shared by the clients of the academic-paper-system REST API.

It holds what every client must agree on: the path and query of each read endpoint, how an HTTP
status or an httpx exception maps to an error kind, and the short error text for each kind. It
sends nothing (the MCP server uses ``httpx.AsyncClient``, a CLI would use ``httpx.Client``) and
never imports the MCP SDK.

Error text never contains the API key, the response body or the exception message.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Any

import httpx

DEFAULT_API_URL = "http://localhost:8020"
REQUEST_TIMEOUT = 60.0  # hybrid / nugget search embeds the query, which can take a while

# Accepted values every client offers; tests/test_client_enums.py checks them against the API and the MCP types.
SEARCH_MODES = ("nugget", "hybrid", "vector", "keyword")
LIST_SORTS = ("ingested_at", "score")
LIMIT_MIN = 1
LIMIT_MAX = 100


class ErrorKind(str, Enum):
    AUTH = "auth"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    BAD_REQUEST = "bad_request"
    UNREACHABLE = "unreachable"
    TIMEOUT = "timeout"
    SERVER = "server"


@dataclass(frozen=True)
class Request:
    """A GET request: ``path`` relative to the base URL and the query ``params`` (None when empty)."""

    path: str
    params: dict[str, Any] | None = None


def resolve_connection(base_url: str | None = None, api_key: str | None = None) -> tuple[str, dict[str, str]]:
    """Return ``(base_url, headers)`` from arguments or the environment. The key is only ever a header."""
    base_url = base_url or os.environ.get("PAPER_API_URL") or DEFAULT_API_URL
    api_key = api_key if api_key is not None else os.environ.get("PAPER_API_KEY", "")
    return base_url, ({"X-API-Key": api_key} if api_key else {})


def search_request(query: str, mode: str = "nugget", limit: int = 5, paper_id: int | None = None) -> Request:
    params: dict[str, Any] = {"q": query, "mode": mode, "limit": limit}
    if paper_id is not None:
        params["paper_id"] = paper_id
    return Request("/search", params)


def paper_request(paper_id: int) -> Request:
    return Request(f"/papers/{paper_id}")


def summary_request(paper_id: int) -> Request:
    return Request(f"/papers/{paper_id}/summary")


def list_request(
    limit: int = 20,
    offset: int = 0,
    author: str | None = None,
    category: str | None = None,
    sort: str = "ingested_at",
) -> Request:
    params: dict[str, Any] = {"limit": limit, "offset": offset, "sort": sort}
    if author:
        params["author"] = author
    if category:
        params["category"] = category
    return Request("/papers", params)


def stats_request() -> Request:
    return Request("/stats")


def classify_status(status: int) -> ErrorKind | None:
    """Map an HTTP status to an error kind; ``None`` means the status is not an error (below 400)."""
    if status < 400:
        return None
    if status == 401:
        return ErrorKind.AUTH
    if status == 403:
        return ErrorKind.FORBIDDEN
    if status == 404:
        return ErrorKind.NOT_FOUND
    if status == 422:
        return ErrorKind.BAD_REQUEST
    return ErrorKind.SERVER


def classify_exception(exc: BaseException) -> ErrorKind:
    """Map a transport exception to ``TIMEOUT`` (httpx timeouts) or ``UNREACHABLE`` (anything else)."""
    return ErrorKind.TIMEOUT if isinstance(exc, httpx.TimeoutException) else ErrorKind.UNREACHABLE


def error_message(what: str, kind: ErrorKind, status: int | None = None) -> str:
    """Short, actionable text for ``kind``. Only ``what`` and the numeric status are interpolated."""
    if kind is ErrorKind.TIMEOUT:
        return f"{what}: the paper API did not answer in time"
    if kind is ErrorKind.UNREACHABLE:
        return f"{what}: cannot reach the paper API (check PAPER_API_URL and that it is running)"
    if kind is ErrorKind.AUTH:
        return f"{what}: the API key is missing or invalid (set PAPER_API_KEY)"
    if kind is ErrorKind.FORBIDDEN:
        return f"{what}: the API key lacks the read scope"
    if kind is ErrorKind.NOT_FOUND:
        return f"{what}: not found"
    if kind is ErrorKind.BAD_REQUEST:
        return f"{what}: the API rejected the arguments"
    return f"{what}: the paper API failed" + (f" (HTTP {status})" if status is not None else "")
