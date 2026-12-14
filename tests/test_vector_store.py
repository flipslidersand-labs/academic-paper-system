import asyncio
import uuid
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from academic_paper.vector_store import _QDRANT_RETRYABLE, QdrantStore, make_qdrant_id


def test_make_qdrant_id_is_deterministic():
    """同じ引数で同じIDが生成されることを確認"""
    id1 = make_qdrant_id("abc123", 0)
    id2 = make_qdrant_id("abc123", 0)
    assert id1 == id2, "make_qdrant_id should produce deterministic UUIDs"


def test_make_qdrant_id_golden_value():
    """既知の入力に対する ID を固定値で検証する。

    この値を変える(PAPER_NS や書式 "{file_hash}:{chunk_index}" の変更)と、
    既存の Qdrant の点と新しい点の ID が一致せず、古い点が孤立する。
    """
    assert make_qdrant_id("abc", 0) == "2cb1670e-e540-5a7e-ac6d-3b88c9bb70d7"


def test_make_qdrant_id_varies_with_inputs_and_is_valid_uuid():
    base = make_qdrant_id("abc", 0)
    assert make_qdrant_id("abc", 1) != base
    assert make_qdrant_id("abd", 0) != base
    assert str(uuid.UUID(base)) == base


def test_ensure_collection_creates_when_missing():
    """コレクションが存在しない場合にcreate_collectionが呼ばれることを確認"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        # Simulate no collections exist
        mock_client.get_collections.return_value.collections = []

        store = QdrantStore(url="http://test", collection="test-collection")
        store._ensure_collection()

        mock_client.create_collection.assert_called_once()
        call_kwargs = mock_client.create_collection.call_args[1]
        assert call_kwargs["collection_name"] == "test-collection"
        assert call_kwargs["vectors_config"].size == 768


def test_ensure_collection_skips_when_exists():
    """コレクションが既に存在する場合はcreate_collectionが呼ばれないことを確認"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        # Simulate collection already exists
        mock_collection = MagicMock()
        mock_collection.name = "test-collection"
        mock_client.get_collections.return_value.collections = [mock_collection]
        mock_client.get_collection.return_value.config.params.vectors.size = 768

        store = QdrantStore(url="http://test", collection="test-collection")
        store._ensure_collection()

        mock_client.create_collection.assert_not_called()


def test_ensure_collection_uses_configured_vector_size():
    """vector_size 指定がコレクション作成に反映される (#494)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        mock_client.get_collections.return_value.collections = []

        QdrantStore(url="http://test", collection="c", vector_size=1024)._ensure_collection()

        assert mock_client.create_collection.call_args[1]["vectors_config"].size == 1024


def test_ensure_collection_raises_on_dimension_mismatch():
    """既存コレクションの次元が不一致なら ValueError (#494)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        mock_collection = MagicMock()
        mock_collection.name = "c"
        mock_client.get_collections.return_value.collections = [mock_collection]
        mock_client.get_collection.return_value.config.params.vectors.size = 384

        store = QdrantStore(url="http://test", collection="c", vector_size=768)
        with pytest.raises(ValueError, match="vector size 384"):
            store._ensure_collection()


def _conflict_client(MockClient, existing_size):  # noqa: N803
    mock_client = MagicMock()
    MockClient.return_value = mock_client
    mock_client.get_collections.return_value.collections = []
    mock_client.create_collection.side_effect = UnexpectedResponse(
        status_code=409, reason_phrase="Conflict", content=b"", headers={}
    )
    mock_client.get_collection.return_value.config.params.vectors.size = existing_size
    return mock_client


def test_ensure_collection_treats_409_as_success_when_size_matches():
    """並行 ingest で create_collection が 409 でも、次元一致なら成功扱い・リトライなし (#647)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = _conflict_client(MockClient, 768)

        QdrantStore(url="http://test", collection="c", vector_size=768)._ensure_collection()

        assert mock_client.create_collection.call_count == 1
        mock_client.get_collection.assert_called_once_with("c")


def test_ensure_collection_409_with_dimension_mismatch_raises_value_error():
    """409 後に既存コレクションの次元が不一致なら ValueError (#647)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        _conflict_client(MockClient, 384)

        store = QdrantStore(url="http://test", collection="c", vector_size=768)
        with pytest.raises(ValueError, match="vector size 384"):
            store._ensure_collection()


def test_ensure_collection_passes_retry_params():
    """ensure_collection が with_retry に attempts=3 と retryable exceptions を渡すことを確認 (#266)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        with patch("academic_paper.vector_store.with_retry") as mock_retry:
            mock_retry.return_value = None

            store = QdrantStore(url="http://test", collection="test-collection")
            store._ensure_collection()

        mock_retry.assert_called_once()
        _, kw = mock_retry.call_args
        assert kw["attempts"] == 3
        assert kw["exceptions"] == _QDRANT_RETRYABLE


def test_search_with_paper_id_filter():
    """paper_id_filterを指定してsearchが呼ばれることを確認"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        # Simulate query_points results (qdrant-client 1.18+)
        mock_result = MagicMock()
        mock_result.id = "123"
        mock_result.score = 0.95
        mock_result.payload = {"paper_id": 1, "text": "test"}
        mock_query_response = MagicMock()
        mock_query_response.points = [mock_result]
        mock_client.query_points.return_value = mock_query_response

        store = QdrantStore(url="http://test", collection="test-collection")
        results = store._search([0.1] * 768, limit=10, paper_id_filter=1)

        # Verify query_points was called with filter
        assert mock_client.query_points.called
        call_kwargs = mock_client.query_points.call_args[1]
        assert call_kwargs["query_filter"] is not None
        assert len(results) == 1
        assert results[0]["score"] == 0.95


def test_upsert_calls_qdrant_client():
    """upsert がポイントを Qdrant に送信することを確認 (#201)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        store = QdrantStore(url="http://test", collection="test-collection")
        points = [
            {
                "id": "aaaaaaaa-0000-0000-0000-000000000001",
                "vector": [0.1] * 768,
                "payload": {"paper_id": 1, "chunk_index": 0, "text": "hello"},
            }
        ]
        store._upsert(points)

        mock_client.upsert.assert_called_once()
        call_kwargs = mock_client.upsert.call_args[1]
        assert call_kwargs["collection_name"] == "test-collection"
        assert len(call_kwargs["points"]) == 1


def test_upsert_splits_into_batches():
    """points が _UPSERT_BATCH_MAX を超える場合、複数回に分割して upsert されることを確認 (#236)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        store = QdrantStore(url="http://test", collection="test-collection")
        points = [
            {
                "id": f"aaaaaaaa-0000-0000-0000-{i:012d}",
                "vector": [0.1] * 768,
                "payload": {"paper_id": 1, "chunk_index": i, "text": "hello"},
            }
            for i in range(450)
        ]
        store._upsert(points)

        # 200件ずつ: 200, 200, 50 の3回に分割される
        assert mock_client.upsert.call_count == 3
        sizes = [len(call.kwargs["points"]) for call in mock_client.upsert.call_args_list]
        assert sizes == [200, 200, 50]
        for call in mock_client.upsert.call_args_list:
            assert call.kwargs["collection_name"] == "test-collection"


def test_upsert_single_batch_when_under_limit():
    """points が上限未満の場合は1回だけ upsert が呼ばれることを確認 (#236)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        store = QdrantStore(url="http://test", collection="test-collection")
        points = [
            {
                "id": f"aaaaaaaa-0000-0000-0000-{i:012d}",
                "vector": [0.1] * 768,
                "payload": {"paper_id": 1, "chunk_index": i, "text": "hello"},
            }
            for i in range(50)
        ]
        store._upsert(points)

        mock_client.upsert.assert_called_once()
        assert len(mock_client.upsert.call_args.kwargs["points"]) == 50


def test_upsert_passes_retry_params():
    """upsert が with_retry に attempts=3 と retryable exceptions を渡すことを確認 (#201)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        with patch("academic_paper.vector_store.with_retry") as mock_retry:
            mock_retry.return_value = None

            store = QdrantStore(url="http://test", collection="test-collection")
            points = [{"id": "aaa", "vector": [0.1] * 768, "payload": {}}]
            store._upsert(points)

        mock_retry.assert_called_once()
        _, kw = mock_retry.call_args
        assert kw["attempts"] == 3


def test_delete_by_paper_id_calls_qdrant_client():
    """delete_by_paper_id が paper_id フィルタで Qdrant を呼ぶことを確認 (#201)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        store = QdrantStore(url="http://test", collection="test-collection")
        store._delete_by_paper_id(42)

        mock_client.delete.assert_called_once()
        call_kwargs = mock_client.delete.call_args[1]
        assert call_kwargs["collection_name"] == "test-collection"
        # points_selector は FilterSelector で paper_id=42 フィルタを持つ
        assert call_kwargs["points_selector"] is not None


def test_delete_by_paper_id_retries_on_network_error():
    """delete_by_paper_id が NetworkError 時に with_retry でリトライすることを確認 (#201)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        with patch("academic_paper.vector_store.with_retry") as mock_retry:
            mock_retry.return_value = None

            store = QdrantStore(url="http://test", collection="test-collection")
            store._delete_by_paper_id(7)

        mock_retry.assert_called_once()
        _, kw = mock_retry.call_args
        assert kw["attempts"] == 3


def test_search_does_not_retry_on_4xx():
    """A 400 UnexpectedResponse (e.g. bad filter) is not retried — fails on the first attempt (#306)."""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        call_count = [0]

        def _raise(*args, **kwargs):
            call_count[0] += 1
            raise UnexpectedResponse(status_code=400, reason_phrase="Bad Request", content=b"", headers={})

        mock_client.query_points.side_effect = _raise

        store = QdrantStore(url="http://test", collection="test-collection")
        try:
            store._search([0.1] * 768, limit=10)
        except UnexpectedResponse:
            pass
        else:
            raise AssertionError("expected UnexpectedResponse to propagate")

        assert call_count[0] == 1


def test_search_retries_on_5xx():
    """A 500 UnexpectedResponse is retried up to `attempts` times (#306)."""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        call_count = [0]

        def _raise(*args, **kwargs):
            call_count[0] += 1
            raise UnexpectedResponse(status_code=500, reason_phrase="Server Error", content=b"", headers={})

        mock_client.query_points.side_effect = _raise

        with patch("academic_paper.retry.time.sleep"):
            store = QdrantStore(url="http://test", collection="test-collection")
            try:
                store._search([0.1] * 768, limit=10)
            except UnexpectedResponse as exc:
                # The internal retry marker must not leak; the original error surfaces (#472).
                assert exc.status_code == 500
            else:
                raise AssertionError("expected UnexpectedResponse to propagate after retries")

        assert call_count[0] == 3


def test_close_closes_underlying_qdrant_client():
    """close() が内部の QdrantClient.close() を呼ぶことを確認 (#228)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        store = QdrantStore(url="http://test", collection="test-collection")
        store.close()

        mock_client.close.assert_called_once()


def test_aclose_closes_underlying_qdrant_client():
    """aclose() が内部の QdrantClient.close() を呼ぶことを確認 (#228)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        store = QdrantStore(url="http://test", collection="test-collection")
        asyncio.run(store.aclose())

        mock_client.close.assert_called_once()


def test_aupsert_cancel_skips_remaining_batches():
    """#313: once the awaiting task is cancelled, the worker thread stops after the
    in-flight batch instead of upserting every remaining batch."""
    import threading

    from academic_paper.vector_store import _UPSERT_BATCH_MAX

    in_first = threading.Event()
    release = threading.Event()
    done = threading.Event()
    upserts = []

    def slow_upsert(**kwargs):
        upserts.append(1)
        in_first.set()
        release.wait(5)

    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        mock_client.upsert.side_effect = slow_upsert
        MockClient.return_value = mock_client
        store = QdrantStore(url="http://test", collection="c")

        points = [{"id": str(i), "vector": [0.0], "payload": {}} for i in range(_UPSERT_BATCH_MAX * 3)]

        async def scenario():
            task = asyncio.create_task(store.aupsert(points))
            await asyncio.to_thread(in_first.wait, 5)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            release.set()
            await asyncio.sleep(0.3)
            done.set()

        asyncio.run(scenario())

    assert done.is_set()
    assert len(upserts) == 1


def test_ping_and_count_points_use_store_collection():
    """ping/count_points は自身の client と self.collection を使う (#495)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        mock_client.get_collection.return_value.points_count = 7

        store = QdrantStore(url="http://test", collection="my-coll")
        store.ping()
        assert store.count_points() == 7

        mock_client.get_collections.assert_called_once()
        mock_client.get_collection.assert_called_once_with("my-coll")


# ---------------------------------------------------------------------------
# #674: 4xx 非リトライ / 5xx・不明ステータスのリトライ変換 / 非同期ラッパー委譲
# ---------------------------------------------------------------------------

_OPS = {
    "ensure_collection": (lambda s: s._ensure_collection(), "get_collections"),
    "upsert": (lambda s: s._upsert([{"id": "a", "vector": [0.1], "payload": {}}]), "upsert"),
    "delete_by_paper_id": (lambda s: s._delete_by_paper_id(1), "delete"),
}


@pytest.mark.parametrize(
    ("status", "expected_calls"),
    [(404, 1), (503, 3), (None, 3)],
    ids=["4xx-no-retry", "5xx-retried", "unknown-status-retried"],
)
@pytest.mark.parametrize("op", list(_OPS))
def test_qdrant_ops_retry_policy_by_status(op, status, expected_calls):
    """4xx は1回で再送出、5xx/status 不明は3回試行し元の UnexpectedResponse が出る (#306/#472/#674)"""
    run, client_method = _OPS[op]
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        mock_client.get_collections.return_value.collections = []
        error = UnexpectedResponse(status_code=status, reason_phrase="err", content=b"", headers={})
        getattr(mock_client, client_method).side_effect = error

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            with pytest.raises(UnexpectedResponse) as excinfo:
                run(store)

        assert excinfo.value is error  # _RetryableQdrantError は外に漏れない
        assert getattr(mock_client, client_method).call_count == expected_calls
        assert mock_sleep.call_count == max(expected_calls - 1, 0)


# ---------------------------------------------------------------------------
# #942: qdrant-client が httpx 例外を包む ResponseHandlingException のリトライ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", list(_OPS))
@pytest.mark.parametrize("cause", [httpx.ConnectError("x"), httpx.ReadTimeout("x")], ids=["connect", "timeout"])
def test_qdrant_retries_wrapped_transport_error(op, cause):
    """ResponseHandlingException(httpx の接続断/タイムアウト) は 3 回目で成功するまで再試行される (#942)"""
    run, client_method = _OPS[op]
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        mock_client.get_collections.return_value.collections = []
        getattr(mock_client, client_method).side_effect = [
            ResponseHandlingException(cause),
            ResponseHandlingException(cause),
            MagicMock(),
        ]

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            run(store)

        assert getattr(mock_client, client_method).call_count == 3
        assert mock_sleep.call_count == 2


def test_qdrant_search_retries_wrapped_transport_error_and_succeeds():
    """検索でも包まれた接続断を再試行し、成功した結果を返す (#942)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        point = MagicMock(id="p1", score=0.5, payload={"a": 1})
        mock_client.query_points.side_effect = [
            ResponseHandlingException(httpx.ConnectError("x")),
            ResponseHandlingException(httpx.ConnectError("x")),
            MagicMock(points=[point]),
        ]

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep"):
            result = store._search([0.1] * 768, limit=10)

        assert mock_client.query_points.call_count == 3
        assert result == [{"id": "p1", "score": 0.5, "payload": {"a": 1}}]


def test_qdrant_wrapped_transport_error_final_failure_raises_original():
    """3 回とも包まれた接続断なら、最終失敗は元の ResponseHandlingException (内部マーカーは漏れない) (#942)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        error = ResponseHandlingException(httpx.ConnectError("x"))
        mock_client.query_points.side_effect = error

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            with pytest.raises(ResponseHandlingException) as excinfo:
                store._search([0.1] * 768, limit=10)

        assert excinfo.value is error
        assert mock_client.query_points.call_count == 3
        assert mock_sleep.call_count == 2


@pytest.mark.parametrize(
    "cause",
    [ValidationError.from_exception_data("m", []), ValueError("x"), httpx.UnsupportedProtocol("x")],
    ids=["validation", "value-error", "non-network-transport"],
)
def test_qdrant_does_not_retry_wrapped_non_network_error(cause):
    """原因が接続断/タイムアウトでない ResponseHandlingException は 1 回で送出する (#942)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        error = ResponseHandlingException(cause)
        mock_client.query_points.side_effect = error

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            with pytest.raises(ResponseHandlingException) as excinfo:
                store._search([0.1] * 768, limit=10)

        assert excinfo.value is error
        assert mock_client.query_points.call_count == 1
        mock_sleep.assert_not_called()


# ---------------------------------------------------------------------------
# #976: RemoteProtocolError (サーバーが keep-alive 接続を閉じた) のリトライ
# ---------------------------------------------------------------------------

_REMOTE_PROTOCOL_MSG = "Server disconnected without sending a response."


@pytest.mark.parametrize("op", list(_OPS))
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "wrapped"])
def test_qdrant_retries_on_remote_protocol_error(op, wrapped):
    """RemoteProtocolError は直接でも ResponseHandlingException に包まれても 3 回目で成功まで再試行される (#976)"""
    run, client_method = _OPS[op]
    cause = httpx.RemoteProtocolError(_REMOTE_PROTOCOL_MSG)
    error = ResponseHandlingException(cause) if wrapped else cause
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        mock_client.get_collections.return_value.collections = []
        getattr(mock_client, client_method).side_effect = [error, error, MagicMock()]

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            run(store)

        assert getattr(mock_client, client_method).call_count == 3
        assert mock_sleep.call_count == 2


def test_qdrant_remote_protocol_error_final_failure_is_classified_503():
    """3 回とも RemoteProtocolError なら元の例外を送出し、503 (upstream_unavailable) に分類される (#976)"""
    from academic_paper.errors import classify_error

    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        error = httpx.RemoteProtocolError(_REMOTE_PROTOCOL_MSG)
        mock_client.query_points.side_effect = error

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            with pytest.raises(httpx.RemoteProtocolError) as excinfo:
                store._search([0.1] * 768, limit=10)

        assert excinfo.value is error
        assert mock_client.query_points.call_count == 3
        assert mock_sleep.call_count == 2
        info = classify_error(excinfo.value)
        assert (info.kind, info.status) == ("upstream_unavailable", 503)


def test_qdrant_wrapped_remote_protocol_error_final_failure_is_classified_503():
    """qdrant-client が包んだ RemoteProtocolError を使い切ると ResponseHandlingException が出て、503 に分類される (#976)

    実運用ではクライアントが例外を ResponseHandlingException に包むため、直接の例外だけを見るテストでは足りない。
    """
    from academic_paper.errors import classify_error

    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        error = ResponseHandlingException(httpx.RemoteProtocolError(_REMOTE_PROTOCOL_MSG))
        mock_client.query_points.side_effect = error

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            with pytest.raises(ResponseHandlingException) as excinfo:
                store._search([0.1] * 768, limit=10)

        assert excinfo.value is error
        assert mock_client.query_points.call_count == 3
        assert mock_sleep.call_count == 2
        info = classify_error(excinfo.value)
        assert (info.kind, info.status) == ("upstream_unavailable", 503)


def test_qdrant_does_not_retry_other_transport_errors():
    """TransportError 全体ではなく RemoteProtocolError だけを足す: UnsupportedProtocol は 1 回で送出 (#976)"""
    with patch("academic_paper.vector_store.QdrantClient") as MockClient:  # noqa: N806
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        error = httpx.UnsupportedProtocol("x")
        mock_client.query_points.side_effect = error

        store = QdrantStore(url="http://test", collection="c")
        with patch("academic_paper.retry.time.sleep") as mock_sleep:
            with pytest.raises(httpx.UnsupportedProtocol):
                store._search([0.1] * 768, limit=10)

        assert mock_client.query_points.call_count == 1
        mock_sleep.assert_not_called()


def test_reraise_qdrant_response_translates_status():
    """_reraise_qdrant_response: 4xx はそのまま、5xx/None は _RetryableQdrantError (#674)"""
    from academic_paper.vector_store import _reraise_qdrant_response, _RetryableQdrantError

    for status in (400, 404, 499):
        exc = UnexpectedResponse(status_code=status, reason_phrase="x", content=b"", headers={})
        with pytest.raises(UnexpectedResponse) as excinfo:
            _reraise_qdrant_response(exc)
        assert excinfo.value is exc
    for status in (500, 503, None):
        exc = UnexpectedResponse(status_code=status, reason_phrase="x", content=b"", headers={})
        with pytest.raises(_RetryableQdrantError) as excinfo:
            _reraise_qdrant_response(exc)
        assert excinfo.value.__cause__ is exc


@pytest.mark.parametrize(
    ("async_name", "sync_name", "args"),
    [
        ("aensure_collection", "_ensure_collection", ()),
        ("aupsert", "_upsert", ([{"id": "a", "vector": [0.1], "payload": {}}],)),
        ("adelete_by_paper_id", "_delete_by_paper_id", (42,)),
        ("asearch", "_search", ([0.1, 0.2], 5, 7)),
    ],
)
def test_async_wrappers_delegate_to_sync_once_with_args(async_name, sync_name, args):
    """a* ラッパーは対応する同期実装を引数付きで1回だけ呼ぶ(asearch は結果も返す) (#674)"""
    with patch("academic_paper.vector_store.QdrantClient"):
        store = QdrantStore(url="http://test", collection="c")
    sentinel = [{"id": "x"}]
    sync_mock = MagicMock(return_value=sentinel)
    with patch.object(store, sync_name, sync_mock):
        result = asyncio.run(getattr(store, async_name)(*args))

    sync_mock.assert_called_once_with(*args)
    if async_name == "asearch":
        assert result == sentinel
    else:
        assert result is None
