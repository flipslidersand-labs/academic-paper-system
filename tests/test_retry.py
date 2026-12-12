"""Tests for retry utility."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from academic_paper.retry import async_with_retry, total_backoff, with_retry


class _TransientError(Exception):
    pass


# ---------------------------------------------------------------------------
# total_backoff (#960)
# ---------------------------------------------------------------------------


def test_total_backoff_matches_with_retry_delays():
    # waits between attempts are base, base*2, ... (one fewer than attempts)
    assert total_backoff(3, 1.0) == 3.0
    assert total_backoff(4, 2.0) == 14.0
    assert total_backoff(1, 1.0) == 0.0


@pytest.mark.anyio
async def test_total_backoff_equals_actual_sleep_total(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("academic_paper.retry.asyncio.sleep", sleep)
    fn = AsyncMock(side_effect=_TransientError("x"))
    with pytest.raises(_TransientError):
        await async_with_retry(fn, attempts=4, base_delay=0.5, exceptions=(_TransientError,))
    assert sum(c.args[0] for c in sleep.call_args_list) == total_backoff(4, 0.5)


# ---------------------------------------------------------------------------
# with_retry (sync)
# ---------------------------------------------------------------------------


def test_with_retry_succeeds_first_try():
    fn = MagicMock(return_value=42)
    result = with_retry(fn, attempts=3, exceptions=(_TransientError,))
    assert result == 42
    fn.assert_called_once()


def test_with_retry_two_failures_then_success():
    fn = MagicMock(side_effect=[_TransientError("1st"), _TransientError("2nd"), "ok"])
    result = with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    assert result == "ok"
    assert fn.call_count == 3


def test_with_retry_all_failures_raises():
    fn = MagicMock(side_effect=_TransientError("boom"))
    with pytest.raises(_TransientError):
        with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    assert fn.call_count == 3


def test_with_retry_non_matching_exception_not_retried():
    fn = MagicMock(side_effect=ValueError("not retried"))
    with pytest.raises(ValueError):
        with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    fn.assert_called_once()


# --- #941: exponential backoff values and no sleep after the final attempt ---


def test_with_retry_backoff_delays_are_exponential(monkeypatch):
    sleeps = []
    monkeypatch.setattr("academic_paper.retry.time.sleep", sleeps.append)
    fn = MagicMock(side_effect=_TransientError("boom"))
    with pytest.raises(_TransientError):
        with_retry(fn, attempts=4, base_delay=2, exceptions=(_TransientError,))
    assert fn.call_count == 4
    assert sleeps == [2, 4, 8]


def test_with_retry_does_not_sleep_after_final_attempt(monkeypatch):
    sleeps = []
    monkeypatch.setattr("academic_paper.retry.time.sleep", sleeps.append)
    fn = MagicMock(side_effect=_TransientError("boom"))
    with pytest.raises(_TransientError):
        with_retry(fn, attempts=3, base_delay=1, exceptions=(_TransientError,))
    # 3 attempts -> 2 waits (between attempts only), none after the last failure
    assert fn.call_count == 3
    assert len(sleeps) == 2


def test_with_retry_success_after_retry_sleeps_only_before_retries(monkeypatch):
    sleeps = []
    monkeypatch.setattr("academic_paper.retry.time.sleep", sleeps.append)
    fn = MagicMock(side_effect=[_TransientError("1st"), _TransientError("2nd"), "ok"])
    assert with_retry(fn, attempts=5, base_delay=3, exceptions=(_TransientError,)) == "ok"
    assert sleeps == [3, 6]


def test_final_failure_logs_exception(caplog):
    fn = MagicMock(side_effect=_TransientError("boom"))
    with caplog.at_level("WARNING", logger="academic_paper.retry"):
        with pytest.raises(_TransientError):
            with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    final = [r for r in caplog.records if "Final failure after 3 attempts" in r.getMessage()]
    assert len(final) == 1
    # logger.exception: ERROR level with the traceback attached
    assert final[0].levelname == "ERROR"
    assert final[0].exc_info is not None
    # only the two non-final attempts are logged as retries
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 2


# ---------------------------------------------------------------------------
# async_with_retry
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_async_with_retry_succeeds_first_try():
    fn = AsyncMock(return_value=99)
    result = await async_with_retry(fn, attempts=3, exceptions=(_TransientError,))
    assert result == 99
    fn.assert_awaited_once()


@pytest.mark.anyio
async def test_async_with_retry_two_failures_then_success():
    fn = AsyncMock(side_effect=[_TransientError("1st"), _TransientError("2nd"), "ok"])
    result = await async_with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    assert result == "ok"
    assert fn.await_count == 3


@pytest.mark.anyio
async def test_async_with_retry_all_failures_raises():
    fn = AsyncMock(side_effect=_TransientError("boom"))
    with pytest.raises(_TransientError):
        await async_with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    assert fn.await_count == 3


@pytest.mark.anyio
async def test_async_with_retry_non_matching_exception_not_retried():
    fn = AsyncMock(side_effect=ValueError("not retried"))
    with pytest.raises(ValueError):
        await async_with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    fn.assert_awaited_once()


@pytest.mark.anyio
async def test_async_with_retry_backoff_delays_are_exponential(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("academic_paper.retry.asyncio.sleep", sleep)
    fn = AsyncMock(side_effect=_TransientError("boom"))
    with pytest.raises(_TransientError):
        await async_with_retry(fn, attempts=4, base_delay=2, exceptions=(_TransientError,))
    assert fn.await_count == 4
    # 4 attempts -> 3 waits (2, 4, 8), none after the final failure
    assert [c.args[0] for c in sleep.call_args_list] == [2, 4, 8]


@pytest.mark.anyio
async def test_async_final_failure_logs_exception(monkeypatch, caplog):
    monkeypatch.setattr("academic_paper.retry.asyncio.sleep", AsyncMock())
    fn = AsyncMock(side_effect=_TransientError("boom"))
    with caplog.at_level("WARNING", logger="academic_paper.retry"):
        with pytest.raises(_TransientError):
            await async_with_retry(fn, attempts=3, base_delay=0, exceptions=(_TransientError,))
    final = [r for r in caplog.records if "Final failure after 3 attempts" in r.getMessage()]
    assert len(final) == 1
    assert final[0].levelname == "ERROR"
    assert final[0].exc_info is not None


# --- #313: cooperative cancellation for to_thread work ---------------------


@pytest.mark.anyio
async def test_cancel_stops_retries_in_worker_thread():
    """Cancelling the awaiting task must stop with_retry from issuing further attempts."""
    import asyncio
    import threading

    from academic_paper.retry import to_thread_cancellable

    calls = []
    started = threading.Event()
    finished = threading.Event()

    def always_fails():
        calls.append(1)
        started.set()
        raise ConnectionError("boom")

    def run():
        try:
            return with_retry(always_fails, attempts=5, base_delay=30.0, exceptions=(ConnectionError,))
        finally:
            finished.set()

    task = asyncio.create_task(to_thread_cancellable(run))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The thread was waiting out a 30s backoff; cancel must wake it and end it promptly.
    assert await asyncio.to_thread(finished.wait, 5)
    assert len(calls) == 1


@pytest.mark.anyio
async def test_raise_if_cancelled_noop_without_cancel_and_raises_after():
    from academic_paper.retry import OperationCancelledError, _cancel_event, raise_if_cancelled

    raise_if_cancelled()  # no event: no-op
    import threading

    ev = threading.Event()
    token = _cancel_event.set(ev)
    try:
        raise_if_cancelled()
        ev.set()
        with pytest.raises(OperationCancelledError):
            raise_if_cancelled()
    finally:
        _cancel_event.reset(token)
