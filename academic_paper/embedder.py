"""HTTP client for embedding service."""

import httpx

from academic_paper.config import get_settings
from academic_paper.http_client import client_or_temporary
from academic_paper.http_status import is_retryable_status
from academic_paper.retry import async_with_retry


class _RetryableStatusError(httpx.HTTPStatusError):
    """Raised for 5xx responses and 429 so retries target transient server errors only.

    Other 4xx responses still raise the plain httpx.HTTPStatusError and are never retried.
    """


class EmbeddingCountMismatchError(ValueError):
    """Raised when embedding-svc returns a vector count that does not match the input.

    A subclass of ValueError (not a plain one) so callers can distinguish an
    upstream/protocol failure from ordinary client-input validation errors (#336).
    """


class EmbeddingResponseError(Exception):
    """Raised when embedding-svc answers 200 but the body is unusable.

    Covers a non-JSON body (e.g. an HTML error page behind a proxy) and a missing
    or non-list 'vectors' field. Deliberately not a ValueError: it is an upstream
    protocol failure and must map to 502, not the ValueError -> 400 branch (#644).
    """


_EMBED_RETRYABLE = (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError, _RetryableStatusError)
_BATCH_MAX = 256  # embedding-svc /embed/batch hard limit


class EmbedderClient:
    """Client for embedding service API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.base_url = base_url or get_settings().embedding_svc_url
        self.api_key = api_key or get_settings().embedding_api_key
        # Injected persistent client (managed by lifespan); None → per-call client.
        self._client = client

    async def health(self, timeout: float = 3.0) -> None:
        """Probe embedding-svc /health with the API key; raise on any error status.

        Shared by the startup probe and /health so both use the same criteria —
        a 401/403 means ingest/search are down just as surely as a 5xx (#142).
        A dedicated short-timeout client is used rather than the injected one,
        whose timeout is sized for large embedding batches.
        """
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{self.base_url}/health", headers={"X-API-Key": self.api_key})
            resp.raise_for_status()

    async def embed(self, texts: list[str], mode: str = "index", collection: str = "facts") -> list[list[float]]:
        """Embed texts using /embed/batch, splitting into chunks of at most 256.

        Returns:
            List of embedding vectors in the same order as texts

        Raises:
            httpx.HTTPError: If request fails after retries
        """
        if not texts:
            return []
        results: list[list[float]] = []
        async with client_or_temporary(self._client, timeout=get_settings().embedding_timeout) as client:
            for i in range(0, len(texts), _BATCH_MAX):
                chunk = texts[i : i + _BATCH_MAX]
                vectors = await async_with_retry(
                    self._embed_batch,
                    client,
                    chunk,
                    mode,
                    collection,
                    attempts=3,
                    base_delay=1.0,
                    exceptions=_EMBED_RETRYABLE,
                )
                results.extend(vectors)
        return results

    async def _embed_batch(
        self, client: httpx.AsyncClient, texts: list[str], mode: str, collection: str
    ) -> list[list[float]]:
        response = await client.post(
            f"{self.base_url}/embed/batch",
            json={"texts": texts, "mode": mode, "collection": collection},
            headers={"X-API-Key": self.api_key},
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if is_retryable_status(response.status_code):
                raise _RetryableStatusError(str(exc), request=exc.request, response=exc.response) from exc
            raise
        try:
            vectors = response.json()["vectors"]
        except (ValueError, KeyError, TypeError) as exc:
            # ValueError covers json.JSONDecodeError / UnicodeDecodeError; TypeError
            # covers a non-dict top-level JSON value.
            raise EmbeddingResponseError("embedding-svc returned a non-JSON or malformed 200 response") from exc
        if not isinstance(vectors, list):
            raise EmbeddingResponseError("embedding-svc returned a non-list 'vectors' field")
        if len(vectors) != len(texts):
            raise EmbeddingCountMismatchError(
                f"embedding-svc returned {len(vectors)} vectors for {len(texts)} input texts"
            )
        return vectors

    async def embed_single(self, text: str, mode: str = "search", collection: str = "facts") -> list[float]:
        """Embed single text using embedding service."""
        results = await self.embed([text], mode=mode, collection=collection)
        return results[0]
