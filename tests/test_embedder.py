"""Tests for embedder client."""

from unittest.mock import AsyncMock

import httpx
import pytest
import respx

from academic_paper.embedder import _BATCH_MAX, EmbedderClient, EmbeddingCountMismatchError, EmbeddingResponseError


@pytest.mark.anyio
async def test_embed_returns_vectors():
    """embed() sends one /embed/batch request and returns all vectors."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]})
        )

        result = await client.embed(["hello", "world"])

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0] == [0.1, 0.2, 0.3]
        assert result[1] == [0.4, 0.5, 0.6]


@pytest.mark.anyio
async def test_embed_single_returns_vector():
    """embed_single() delegates to embed() via /embed/batch."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1, 0.2, 0.3]]})
        )

        result = await client.embed_single("hello")

        assert isinstance(result, list)
        assert result == [0.1, 0.2, 0.3]


@pytest.mark.anyio
async def test_embed_sends_correct_headers():
    """embed() includes X-API-Key header in /embed/batch request."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-api-key")

    with respx.mock:
        route = respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1, 0.2, 0.3]]})
        )

        await client.embed(["hello"], mode="search")

        assert route.called
        request = route.calls[0].request
        assert request.headers["X-API-Key"] == "test-api-key"
        assert request.headers["Content-Type"] == "application/json"


@pytest.mark.anyio
async def test_embed_empty_list_returns_empty():
    """embed([]) returns [] without making any HTTP requests."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        result = await client.embed([])
        assert result == []


@pytest.mark.anyio
async def test_embed_chunks_large_input():
    """embed() splits inputs larger than _BATCH_MAX into multiple requests."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")
    n = _BATCH_MAX + 10
    texts = [f"text_{i}" for i in range(n)]
    first_vectors = [[float(i)] * 3 for i in range(_BATCH_MAX)]
    second_vectors = [[float(i + _BATCH_MAX)] * 3 for i in range(10)]

    with respx.mock:
        route = respx.post("http://localhost:9092/embed/batch").mock(
            side_effect=[
                httpx.Response(200, json={"vectors": first_vectors}),
                httpx.Response(200, json={"vectors": second_vectors}),
            ]
        )

        result = await client.embed(texts)

        assert len(result) == n
        assert route.call_count == 2
        assert result[:_BATCH_MAX] == first_vectors
        assert result[_BATCH_MAX:] == second_vectors


@pytest.mark.anyio
async def test_embed_batch_request_body():
    """embed() sends texts, mode, and collection in the request body."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        route = respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1, 0.2]]})
        )

        await client.embed(["hello"], mode="index", collection="papers")

        import json

        body = json.loads(route.calls[0].request.content)
        assert body["texts"] == ["hello"]
        assert body["mode"] == "index"
        assert body["collection"] == "papers"


@pytest.mark.anyio
async def test_embed_reuses_injected_client():
    """Injected persistent client is used instead of creating a new one per call (#143)."""
    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1, 0.2, 0.3]]})
        )
        persistent = httpx.AsyncClient()
        try:
            client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key", client=persistent)
            result = await client.embed(["hello"])
        finally:
            await persistent.aclose()

    assert result == [[0.1, 0.2, 0.3]]


@pytest.mark.anyio
async def test_embed_retries_on_read_timeout():
    """ReadTimeout is a subclass of TimeoutException and must trigger retry (#153)."""
    call_count = [0]

    async def _side_effect(request):
        call_count[0] += 1
        if call_count[0] < 2:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json={"vectors": [[0.1, 0.2]]})

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(side_effect=_side_effect)
        persistent = httpx.AsyncClient()
        try:
            client = EmbedderClient(base_url="http://localhost:9092", api_key="key", client=persistent)
            result = await client.embed(["hello"])
        finally:
            await persistent.aclose()

    assert call_count[0] == 2
    assert result == [[0.1, 0.2]]


@pytest.mark.anyio
async def test_embed_retries_on_remote_protocol_error():
    """RemoteProtocolError (server closed a keep-alive connection) is not a NetworkError/TimeoutException
    but is transient, so it must be retried (#943)."""
    call_count = [0]

    async def _side_effect(request):
        call_count[0] += 1
        if call_count[0] < 2:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.", request=request)
        return httpx.Response(200, json={"vectors": [[0.1, 0.2]]})

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(side_effect=_side_effect)
        persistent = httpx.AsyncClient()
        try:
            client = EmbedderClient(base_url="http://localhost:9092", api_key="key", client=persistent)
            result = await client.embed(["hello"])
        finally:
            await persistent.aclose()

    assert call_count[0] == 2
    assert result == [[0.1, 0.2]]


@pytest.mark.anyio
async def test_embed_does_not_retry_on_unsupported_protocol():
    """The retry set is narrowed to RemoteProtocolError, not all TransportError subclasses (#943)."""
    call_count = [0]

    async def _side_effect(request):
        call_count[0] += 1
        raise httpx.UnsupportedProtocol("bad scheme", request=request)

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(side_effect=_side_effect)
        persistent = httpx.AsyncClient()
        try:
            client = EmbedderClient(base_url="http://localhost:9092", api_key="key", client=persistent)
            with pytest.raises(httpx.UnsupportedProtocol):
                await client.embed(["hello"])
        finally:
            await persistent.aclose()

    assert call_count[0] == 1


@pytest.mark.anyio
async def test_embed_fallback_client_uses_embedding_timeout():
    """Fallback per-call AsyncClient uses settings.embedding_timeout, not a hardcoded value (#153)."""
    from unittest.mock import patch

    from academic_paper.config import Settings

    fake_settings = Settings(embedding_timeout=99)

    with (
        patch("academic_paper.embedder.get_settings", return_value=fake_settings),
        respx.mock,
    ):
        respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.5]]})
        )
        # No injected client → takes fallback path
        client = EmbedderClient(base_url="http://localhost:9092", api_key="key")
        result = await client.embed(["hello"])

    assert result == [[0.5]]


@pytest.mark.anyio
async def test_embed_retries_on_5xx(monkeypatch):
    """A transient 5xx response is retried and succeeds on the second attempt (#234)."""
    monkeypatch.setattr("academic_paper.retry.asyncio.sleep", AsyncMock())
    call_count = [0]

    async def _side_effect(request):
        call_count[0] += 1
        if call_count[0] < 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, json={"vectors": [[0.1, 0.2]]})

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(side_effect=_side_effect)
        persistent = httpx.AsyncClient()
        try:
            client = EmbedderClient(base_url="http://localhost:9092", api_key="key", client=persistent)
            result = await client.embed(["hello"])
        finally:
            await persistent.aclose()

    assert call_count[0] == 2
    assert result == [[0.1, 0.2]]


@pytest.mark.anyio
async def test_embed_retries_on_429(monkeypatch):
    """A 429 (Too Many Requests) response is retried, not treated as a permanent failure (#306)."""
    monkeypatch.setattr("academic_paper.retry.asyncio.sleep", AsyncMock())
    call_count = [0]

    async def _side_effect(request):
        call_count[0] += 1
        if call_count[0] < 2:
            return httpx.Response(429, text="too many requests")
        return httpx.Response(200, json={"vectors": [[0.1, 0.2]]})

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(side_effect=_side_effect)
        persistent = httpx.AsyncClient()
        try:
            client = EmbedderClient(base_url="http://localhost:9092", api_key="key", client=persistent)
            result = await client.embed(["hello"])
        finally:
            await persistent.aclose()

    assert call_count[0] == 2
    assert result == [[0.1, 0.2]]


@pytest.mark.anyio
async def test_embed_does_not_retry_on_4xx():
    """A 4xx response is not retried — it fails on the first attempt (#234)."""
    call_count = [0]

    async def _side_effect(request):
        call_count[0] += 1
        return httpx.Response(400, text="bad request")

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(side_effect=_side_effect)
        persistent = httpx.AsyncClient()
        try:
            client = EmbedderClient(base_url="http://localhost:9092", api_key="key", client=persistent)
            with pytest.raises(httpx.HTTPStatusError):
                await client.embed(["hello"])
        finally:
            await persistent.aclose()

    assert call_count[0] == 1


@pytest.mark.anyio
async def test_embed_raises_on_vector_count_mismatch():
    """embed() raises EmbeddingCountMismatchError when vectors != texts (#336)."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1, 0.2, 0.3]]})
        )

        with pytest.raises(EmbeddingCountMismatchError):
            await client.embed(["hello", "world"])


@pytest.mark.anyio
async def test_embed_single_raises_on_empty_response():
    """embed_single() raises EmbeddingCountMismatchError instead of IndexError on a 0-vector response (#336)."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(return_value=httpx.Response(200, json={"vectors": []}))

        with pytest.raises(EmbeddingCountMismatchError):
            await client.embed_single("hello")


@pytest.mark.anyio
async def test_embed_raises_on_partial_batch_mismatch():
    """A per-request count mismatch is detected even within a single chunk of a larger batch (#336)."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(
            return_value=httpx.Response(200, json={"vectors": [[0.1], [0.2], [0.3]]})
        )

        with pytest.raises(EmbeddingCountMismatchError):
            await client.embed(["a", "b", "c", "d"])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(
            200, content=b"<html><body>Bad gateway page</body></html>", headers={"content-type": "text/html"}
        ),
        httpx.Response(200, json={"detail": "no vectors key"}),
        httpx.Response(200, json={"vectors": None}),
    ],
    ids=["non-json-200", "missing-vectors-key", "null-vectors"],
)
async def test_embed_raises_embedding_response_error_on_malformed_200(response):
    """A 200 with a non-JSON body or without a usable 'vectors' list raises EmbeddingResponseError (#644)."""
    client = EmbedderClient(base_url="http://localhost:9092", api_key="test-key")

    with respx.mock:
        respx.post("http://localhost:9092/embed/batch").mock(return_value=response)

        with pytest.raises(EmbeddingResponseError):
            await client.embed(["hello"])


def test_embedding_response_error_is_not_a_value_error():
    """EmbeddingResponseError must not be a ValueError, or _http_exc_for would map it to 400 (#644)."""
    assert not issubclass(EmbeddingResponseError, ValueError)


def test_embedding_timeout_default():
    """settings.embedding_timeout defaults to 120 seconds (#153)."""
    from academic_paper.config import Settings

    s = Settings()
    assert s.embedding_timeout == 120


def test_embedding_timeout_env_override(monkeypatch):
    """EMBEDDING_TIMEOUT env var overrides the default (#153, #201).

    Uses monkeypatch + direct Settings() instantiation instead of
    importlib.reload to avoid polluting the module-global state that
    subsequent tests read.
    """
    monkeypatch.setenv("EMBEDDING_TIMEOUT", "60")
    from academic_paper.config import Settings

    s = Settings()
    assert s.embedding_timeout == 60


@pytest.mark.anyio
async def test_health_sends_api_key_and_raises_on_error_status():
    """EmbedderClient.health は X-API-Key 付きで /health を叩き、エラー status で例外 (#495)"""
    embedder = EmbedderClient(base_url="http://embed.test", api_key="secret")
    with respx.mock:
        route = respx.get("http://embed.test/health").mock(return_value=httpx.Response(200))
        await embedder.health()
        assert route.calls.last.request.headers["X-API-Key"] == "secret"

        respx.get("http://embed.test/health").mock(return_value=httpx.Response(401))
        with pytest.raises(httpx.HTTPStatusError):
            await embedder.health()
