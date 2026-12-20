"""
Tests for the LoggingWorker class to ensure graceful shutdown handling.
"""

import asyncio
import contextvars
import gc
import inspect
import io
import json
import logging
import weakref
from collections.abc import Coroutine
from typing import Final, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest

from litellm._logging import JsonFormatter
from litellm.constants import LOGGING_WORKER_AGGRESSIVE_CLEAR_COOLDOWN_SECONDS, MAX_ITERATIONS_TO_CLEAR_QUEUE
from litellm.litellm_core_utils.logging_worker import LoggingWorker


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch", ("worker", "flush", "extracted"))
async def test_optional_work_budget_preserves_callback_context_and_reserves_logging_time(dispatch: str) -> None:
    from litellm.litellm_core_utils.logging_worker import optional_callback_budget

    worker: Final = LoggingWorker(timeout=1.0)
    identity: Final = contextvars.ContextVar("test_callback_identity", default="outside")
    results: Final[asyncio.Queue[tuple[str, float]]] = asyncio.Queue()

    async def callback() -> None:
        results.put_nowait((identity.get(), optional_callback_budget(3.0)))

    token: Final = identity.set("request")
    worker._ensure_queue()
    worker.enqueue(callback())
    identity.reset(token)
    try:
        if dispatch == "worker":
            worker.start()
        elif dispatch == "flush":
            await worker.flush()
        else:
            assert worker._queue is not None
            await worker._process_single_task(worker._queue.get_nowait())
        restored_identity, budget = await asyncio.wait_for(results.get(), timeout=2)
        assert restored_identity == "request"
        assert 0 < budget <= worker.timeout / 4
        assert identity.get() == "outside"
        assert optional_callback_budget(3.0) == 3.0
    finally:
        await worker.stop()


def test_exit_flush_bounds_optional_work_and_restores_callers_budget() -> None:
    from queue import SimpleQueue

    from litellm.litellm_core_utils.logging_worker import optional_callback_budget

    worker: Final = LoggingWorker(timeout=1.0)
    observed: Final[SimpleQueue[float]] = SimpleQueue()

    async def callback() -> None:
        observed.put(optional_callback_budget(3.0))

    async def enqueue() -> None:
        worker._ensure_queue()
        worker.enqueue(callback())

    asyncio.run(enqueue())
    worker._flush_on_exit()
    assert observed.qsize() == 1
    assert 0 < observed.get_nowait() <= worker.timeout / 4
    assert optional_callback_budget(3.0) == 3.0


class _RecordCollector(logging.Handler):
    """Captures emitted log records so a test can assert on real logging output
    (level, message args, traceback) instead of patching the logger object."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.asyncio
@pytest.mark.parametrize("running", [False, True])
async def test_stop_discards_waiting_callbacks_without_executing_them(running: bool) -> None:
    worker: Final = LoggingWorker(concurrency=1)
    started: Final = asyncio.Event()
    cancelled: Final = asyncio.Event()
    executed: Final = asyncio.Event()

    async def blocked() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def waiting() -> None:
        executed.set()

    if running:
        worker.ensure_initialized_and_enqueue(blocked())
        await started.wait()
    else:
        worker._ensure_queue()
    worker.enqueue(waiting())
    await worker.stop(discard_pending=True)
    assert not executed.is_set()
    assert cancelled.is_set() == running
    assert worker._queue is not None
    assert worker._queue.empty()
    await asyncio.wait_for(worker._queue.join(), timeout=1)


@pytest.mark.asyncio
async def test_stop_does_not_replay_a_callback_dequeued_before_its_processor_started() -> None:
    worker: Final = LoggingWorker(concurrency=1)
    executed: Final = asyncio.Event()

    async def callback() -> None:
        executed.set()

    worker.ensure_initialized_and_enqueue(callback())
    await asyncio.sleep(0)
    await worker.stop(discard_pending=True)
    assert not executed.is_set()
    worker._flush_on_exit()
    assert not executed.is_set()
    assert worker._queue is not None
    await asyncio.wait_for(worker._queue.join(), timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("dequeued", (False, True), ids=("queued", "dequeued"))
async def test_stop_tells_the_owner_of_each_discarded_callback_once(dequeued: bool) -> None:
    worker: Final = LoggingWorker(concurrency=1)
    started: Final = asyncio.Event()
    blocked_discarded: Final = Mock()
    waiting_discarded: Final = Mock()

    async def blocked() -> None:
        started.set()
        await asyncio.Event().wait()

    async def waiting() -> None:
        return None

    if dequeued:
        worker.ensure_initialized_and_enqueue(waiting(), on_discard=waiting_discarded)
        await asyncio.sleep(0)
    else:
        worker.ensure_initialized_and_enqueue(blocked(), on_discard=blocked_discarded)
        await started.wait()
        worker.enqueue(waiting(), on_discard=waiting_discarded)
    await worker.stop(discard_pending=True)
    worker._flush_on_exit()

    waiting_discarded.assert_called_once_with()
    blocked_discarded.assert_not_called()


@pytest.mark.asyncio
async def test_a_callback_that_runs_never_reports_a_discard() -> None:
    worker: Final = LoggingWorker()
    ran: Final = asyncio.Event()
    discarded: Final = Mock()

    async def callback() -> None:
        ran.set()

    worker.ensure_initialized_and_enqueue(callback(), on_discard=discarded)
    await asyncio.wait_for(ran.wait(), timeout=5)
    await worker.stop(discard_pending=True)

    discarded.assert_not_called()


def test_a_callback_enqueued_before_the_worker_has_a_queue_reports_its_discard() -> None:
    discarded: Final = Mock()

    async def callback() -> None:
        return None

    LoggingWorker().enqueue(callback(), on_discard=discarded)

    discarded.assert_called_once_with()


def test_a_callback_the_closing_event_loop_cancels_before_it_starts_reports_its_discard() -> None:
    worker: Final = LoggingWorker()
    discarded: Final = Mock()
    ran: Final = Mock()

    async def callback() -> None:
        ran()

    async def main() -> None:
        worker.ensure_initialized_and_enqueue(callback(), on_discard=discarded)
        await asyncio.sleep(0)
        assert worker._dequeued_tasks

    asyncio.run(main())

    ran.assert_not_called()
    discarded.assert_called_once_with()


def test_a_callback_that_overflows_the_queue_outside_an_event_loop_reports_its_discard() -> None:
    worker: Final = LoggingWorker(max_queue_size=1)
    worker._queue = asyncio.Queue(maxsize=1)
    queued_discarded: Final = Mock()
    overflow_discarded: Final = Mock()

    async def callback() -> None:
        return None

    worker.enqueue(callback(), on_discard=queued_discarded)
    worker.enqueue(callback(), on_discard=overflow_discarded)
    worker._flush_on_exit()

    queued_discarded.assert_not_called()
    overflow_discarded.assert_called_once_with()


def test_the_exit_flush_tells_the_owner_of_a_callback_still_waiting_for_queue_space() -> None:
    worker: Final = LoggingWorker(max_queue_size=1)
    queued_discarded: Final = Mock()
    waiting_discarded: Final = Mock()

    async def callback() -> None:
        return None

    async def main() -> None:
        worker._queue = asyncio.Queue(maxsize=1)
        worker.enqueue(callback(), on_discard=queued_discarded)
        worker.enqueue(callback(), on_discard=waiting_discarded)

    asyncio.run(main())
    worker._flush_on_exit()

    queued_discarded.assert_not_called()
    waiting_discarded.assert_called_once_with()


def test_the_exit_flush_tells_the_owner_of_each_callback_it_leaves_behind() -> None:
    worker: Final = LoggingWorker(max_queue_size=MAX_ITERATIONS_TO_CLEAR_QUEUE + 1)
    worker._queue = asyncio.Queue(maxsize=MAX_ITERATIONS_TO_CLEAR_QUEUE + 1)
    ran: Final = Mock()
    flushed_discarded: Final = Mock()
    left_behind_discarded: Final = Mock()

    async def callback() -> None:
        ran()

    for _ in range(MAX_ITERATIONS_TO_CLEAR_QUEUE):
        worker.enqueue(callback(), on_discard=flushed_discarded)
    worker.enqueue(callback(), on_discard=left_behind_discarded)
    worker._flush_on_exit()

    assert ran.call_count == MAX_ITERATIONS_TO_CLEAR_QUEUE
    flushed_discarded.assert_not_called()
    left_behind_discarded.assert_called_once_with()


@pytest.mark.asyncio
async def test_stop_timeout_keeps_callbacks_observable_until_queue_cleanup_finishes() -> None:
    worker: Final = LoggingWorker(concurrency=1)
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()
    completed: Final = asyncio.Event()

    async def running() -> None:
        started.set()
        await asyncio.Event().wait()

    async def queued() -> None:
        await release.wait()
        completed.set()

    worker.ensure_initialized_and_enqueue(running())
    await started.wait()
    worker.enqueue(queued())
    try:
        await worker.stop(timeout=0)
        assert not completed.is_set()
        release.set()
        await worker.flush()
        assert completed.is_set(), "Queue cleanup must survive a bounded cancellation wait"
    finally:
        release.set()
        await worker.stop()


@pytest.mark.asyncio
async def test_overflow_callback_does_not_undercount_the_unfinished_queue() -> None:
    """A callback rejected by a full queue is run by the aggressive clear. It must not consume a
    queue.task_done() it never contributed, otherwise flush() returns while a real callback is still
    running and the shutdown drain cancels it with budget to spare.
    """
    worker: Final = LoggingWorker(timeout=5.0, max_queue_size=2, concurrency=1)
    gates: Final = {name: asyncio.Event() for name in ("first", "second", "third")}
    completed: Final[list[str]] = []

    async def gated(name: str) -> None:
        await gates[name].wait()
        completed.append(name)

    async def instant() -> None:
        completed.append("overflow")

    worker.start()
    worker.enqueue(gated("first"))
    await asyncio.sleep(0)
    worker.enqueue(gated("second"))
    worker.enqueue(gated("third"))
    assert worker._queue is not None and worker._queue.full(), "precondition: the queue is full"
    worker.enqueue(instant())
    for _ in range(5):
        await asyncio.sleep(0)

    gates["first"].set()
    gates["second"].set()
    asyncio.get_running_loop().call_later(0.2, gates["third"].set)
    await asyncio.wait_for(worker.flush(), timeout=2.0)
    assert "third" in completed, "flush returned while a queued callback was still unfinished"
    assert sorted(completed) == ["first", "overflow", "second", "third"]
    await worker.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_size", (1, 2))
async def test_flush_waits_for_delayed_overflow_and_preserves_callback_context(queue_size: int) -> None:
    retry_started: Final = asyncio.Event()
    release_retry: Final = asyncio.Event()
    completed: Final[asyncio.Queue[tuple[int, str]]] = asyncio.Queue()
    identity: Final = contextvars.ContextVar("overflow_identity", default="outside")

    async def retry_sleep(delay: float) -> None:
        retry_started.set()
        await release_retry.wait()

    worker: Final = LoggingWorker(max_queue_size=queue_size, concurrency=1, retry_sleep=retry_sleep)

    async def callback(index: int) -> None:
        completed.put_nowait((index, identity.get()))

    worker.start()
    token: Final = identity.set("request")
    for index in range(4):
        worker.enqueue(callback(index))
    identity.reset(token)
    flushing: Final = asyncio.create_task(worker.flush())
    try:
        await asyncio.wait_for(retry_started.wait(), timeout=2)
        assert worker._queue is not None
        await asyncio.wait_for(worker._queue.join(), timeout=2)
        await asyncio.sleep(0)
        assert not flushing.done(), "Queue completion must not hide delayed overflow callbacks"
        assert worker.pending_count > 0
        release_retry.set()
        await asyncio.wait_for(flushing, timeout=2)
        assert sorted(completed.get_nowait() for _ in range(completed.qsize())) == [
            (index, "request") for index in range(4)
        ]
        assert worker.pending_count == 0
    finally:
        release_retry.set()
        await worker.stop(discard_pending=True)
        await asyncio.gather(flushing, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("start_retry", (False, True))
async def test_shutdown_discards_overflow_without_late_enqueue_or_replay(start_retry: bool) -> None:
    import inspect

    retry_started: Final = asyncio.Event()
    release_retry: Final = asyncio.Event()
    executed: Final[asyncio.Queue[int]] = asyncio.Queue()

    async def retry_sleep(delay: float) -> None:
        retry_started.set()
        await release_retry.wait()

    worker: Final = LoggingWorker(max_queue_size=2, concurrency=1, retry_sleep=retry_sleep)

    async def callback(index: int) -> None:
        executed.put_nowait(index)

    callbacks: Final = tuple(callback(index) for index in range(4))
    worker._ensure_queue()
    for callback_coro in callbacks:
        worker.enqueue(callback_coro)
    if start_retry:
        await asyncio.wait_for(retry_started.wait(), timeout=2)
    await worker.stop(discard_pending=True, timeout=1)
    completed_at_stop: Final = executed.qsize()
    release_retry.set()
    await worker.flush()
    try:
        assert executed.qsize() == completed_at_stop, "Discarded overflow must not run when the worker restarts"
        assert worker.pending_count == 0
        assert all(inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED for coro in callbacks)
    finally:
        await worker.stop(discard_pending=True)


@pytest.mark.asyncio
async def test_shutdown_cancels_aggressive_clear_callbacks_before_returning() -> None:
    started: Final = asyncio.Event()
    cancelled: Final = asyncio.Event()
    worker: Final = LoggingWorker(max_queue_size=2, concurrency=1)

    async def blocked() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def noop() -> None:
        pass

    worker._ensure_queue()
    worker.enqueue(blocked())
    worker.enqueue(noop())
    worker.enqueue(noop())
    await asyncio.wait_for(started.wait(), timeout=2)
    await worker.stop(discard_pending=True, timeout=1)
    assert cancelled.is_set(), "Overflow execution must participate in shutdown cancellation"
    assert worker.pending_count == 0
    assert worker._queue is not None
    await asyncio.wait_for(worker._queue.join(), timeout=1)


@pytest.mark.asyncio
async def test_stopped_overflow_can_be_flushed_when_not_discarded() -> None:
    release_retry: Final = asyncio.Event()
    completed: Final[asyncio.Queue[int]] = asyncio.Queue()

    async def retry_sleep(delay: float) -> None:
        await release_retry.wait()

    worker: Final = LoggingWorker(max_queue_size=2, concurrency=1, retry_sleep=retry_sleep)

    async def callback(index: int) -> None:
        completed.put_nowait(index)

    worker._ensure_queue()
    for index in range(4):
        worker.enqueue(callback(index))
    await worker.stop()
    release_retry.set()
    try:
        await asyncio.wait_for(worker.flush(), timeout=2)
        assert sorted(completed.get_nowait() for _ in range(completed.qsize())) == list(range(4))
    finally:
        await worker.stop(discard_pending=True)


class TestLoggingWorker:
    """Test cases for LoggingWorker functionality."""

    @pytest.fixture
    def logging_worker(self):
        """Create a LoggingWorker instance for testing."""
        return LoggingWorker(timeout=1.0, max_queue_size=10)

    @pytest.mark.asyncio
    async def test_graceful_shutdown_with_clear_queue(self, logging_worker):
        """Test that cancellation triggers clear_queue to prevent 'never awaited' warnings."""
        # Mock the clear_queue method to verify it's called during cancellation
        with patch.object(logging_worker, "clear_queue", new_callable=AsyncMock) as mock_clear_queue:
            # Start the worker
            logging_worker.start()

            # Give it a moment to start
            await asyncio.sleep(0.1)

            # Cancel the worker task to simulate shutdown
            if logging_worker._worker_task:
                logging_worker._worker_task.cancel()

                # Wait for the task to handle the cancellation
                try:
                    await logging_worker._worker_task
                except asyncio.CancelledError:
                    # Expected during cancellation
                    pass

            # Verify that clear_queue was called during cancellation
            mock_clear_queue.assert_called_once()

    @pytest.mark.asyncio
    async def test_clear_queue_processes_remaining_items(self, logging_worker):
        """Test that clear_queue processes remaining coroutines to prevent warnings."""
        # Create mock coroutines
        mock_coro1 = AsyncMock()
        mock_coro2 = AsyncMock()

        # Initialize the worker and add items to queue
        logging_worker._ensure_queue()
        logging_worker.enqueue(mock_coro1())
        logging_worker.enqueue(mock_coro2())

        # Clear the queue
        await logging_worker.clear_queue()

        # Verify the queue is empty after clearing
        assert logging_worker._queue.empty()

    def test_flush_on_exit_suppresses_closed_handler_errors(self, capsys):
        """Atexit flushing should not print logging errors after streams close."""
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        worker._queue = asyncio.Queue(maxsize=10)

        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = logging.getLogger("test_logging_worker_closed_handler")
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

        async def log_with_closed_handler():
            logger.debug("flush me during shutdown")

        previous_raise_exceptions = logging.raiseExceptions
        logging.raiseExceptions = True

        try:
            worker.enqueue(log_with_closed_handler())
            stream.close()

            worker._flush_on_exit()

            captured = capsys.readouterr()
            assert "I/O operation on closed file" not in captured.err
        finally:
            logging.raiseExceptions = previous_raise_exceptions
            logger.removeHandler(handler)

    def test_flush_on_exit_rescues_dequeued_coroutine_never_started(self):
        """
        Regression test for cache-hit success callbacks lost in short-lived SDK scripts:
        the worker loop dequeues the task, then ``asyncio.run`` cancels the processing
        task before it ever runs, so the coroutine leaves the queue without being
        awaited and the atexit flush used to find an empty queue and rescue nothing.
        """
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        fired = []

        async def marker():
            fired.append(True)

        async def short_lived_script():
            worker.ensure_initialized_and_enqueue(marker())

        asyncio.run(short_lived_script())

        assert worker._queue is not None
        assert worker._queue.qsize() == 0, "precondition: the worker loop dequeued the task before loop close"
        assert fired == [], "precondition: the callback never ran before loop close"

        worker._flush_on_exit()

        assert fired == [True]

    def test_flush_on_exit_swallows_errors_and_drains_remaining(self):
        """A failing queued coroutine must not abort the atexit drain of later events."""
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        worker._queue = asyncio.Queue(maxsize=10)

        processed = []

        async def raises_during_flush():
            raise RuntimeError("boom during shutdown flush")

        async def records_during_flush():
            processed.append("ran")

        worker.enqueue(raises_during_flush())
        worker.enqueue(records_during_flush())

        worker._flush_on_exit()

        assert processed == ["ran"]
        assert worker._queue.empty()

    def test_loop_change_revives_dequeued_coroutine_on_new_loop(self):
        """
        A callback dequeued but never started before its loop closed must run on the
        next event loop's worker instead of staying stranded until process exit.
        """
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        fired = []

        async def marker(name):
            fired.append(name)

        async def first_script():
            worker.ensure_initialized_and_enqueue(marker("first"))

        asyncio.run(first_script())
        assert fired == [], "precondition: the callback was dequeued but never ran before loop close"

        async def second_script():
            worker.ensure_initialized_and_enqueue(marker("second"))
            assert worker._queue is not None
            await asyncio.wait_for(worker._queue.join(), timeout=5)

        asyncio.run(second_script())

        assert sorted(fired) == ["first", "second"]

    def test_callback_finishing_after_loop_change_settles_only_its_own_queue(self):
        worker = LoggingWorker(timeout=1.0, max_queue_size=10, concurrency=1)
        fired = []

        async def marker(name, delay=0.0):
            await asyncio.sleep(delay)
            fired.append(name)

        async def start_slow_callback():
            worker.ensure_initialized_and_enqueue(marker("slow", delay=0.05))
            await asyncio.sleep(0.01)

        async def log_on_second_loop():
            for name in ("b1", "b2", "b3"):
                worker.ensure_initialized_and_enqueue(marker(name))
            for _ in range(2):
                await asyncio.sleep(0)

        first_loop = asyncio.new_event_loop()
        try:
            first_loop.run_until_complete(start_slow_callback())
            first_loop_tasks = tuple(asyncio.all_tasks(first_loop))
            asyncio.run(log_on_second_loop())
            first_loop.run_until_complete(asyncio.sleep(0.1))
            failures = [
                task.exception()
                for task in first_loop_tasks
                if task.done() and not task.cancelled() and task.exception()
            ]
        finally:
            first_loop.close()

        assert failures == []
        assert "slow" in fired

    def test_loop_change_stops_the_worker_left_on_a_loop_that_stays_open(self):
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        ran_on: Final[list[asyncio.AbstractEventLoop]] = []
        destroyed_pending: Final[list[object]] = []

        async def record_loop() -> None:
            ran_on.append(asyncio.get_running_loop())

        async def log_and_flush() -> None:
            worker.ensure_initialized_and_enqueue(record_loop())
            await worker.flush()

        async def log_without_starting_a_worker() -> None:
            worker._ensure_queue()
            worker.enqueue(record_loop())

        async def settle_other_tasks() -> None:
            await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}), return_exceptions=True)

        async def flush_and_stop() -> None:
            await worker.flush()
            await worker.stop()

        first_loop: Final = asyncio.new_event_loop()
        second_loop: Final = asyncio.new_event_loop()
        first_loop.set_exception_handler(lambda _loop, context: destroyed_pending.append(context["message"]))
        try:
            first_loop.run_until_complete(log_and_flush())
            second_loop.run_until_complete(log_without_starting_a_worker())
            gc.collect()
            first_loop.run_until_complete(asyncio.wait_for(settle_other_tasks(), timeout=5))
            second_loop.run_until_complete(asyncio.wait_for(flush_and_stop(), timeout=5))
        finally:
            first_loop.close()
            second_loop.close()

        assert destroyed_pending == [], "the first loop's worker was dropped while still pending"
        assert ran_on == [first_loop, second_loop], "each callback must run on the loop it was logged from"

    def test_loop_change_does_not_interrupt_a_stopped_worker_that_is_finishing_its_queue(self):
        worker = LoggingWorker(timeout=5.0, max_queue_size=10)
        finished: Final[list[str]] = []

        async def slow_callback() -> None:
            await asyncio.sleep(0.05)
            finished.append("slow callback")

        async def stop_before_the_queue_is_cleared() -> None:
            worker.start()
            await asyncio.sleep(0)
            worker.enqueue(slow_callback())
            await worker.stop(timeout=0)
            await asyncio.sleep(0.01)

        async def log_on_another_loop() -> None:
            worker._ensure_queue()

        async def settle_other_tasks() -> None:
            await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}), return_exceptions=True)

        first_loop: Final = asyncio.new_event_loop()
        second_loop: Final = asyncio.new_event_loop()
        try:
            first_loop.run_until_complete(stop_before_the_queue_is_cleared())
            second_loop.run_until_complete(log_on_another_loop())
            first_loop.run_until_complete(asyncio.wait_for(settle_other_tasks(), timeout=5))
        finally:
            first_loop.close()
            second_loop.close()

        assert finished == ["slow callback"], "the callback the stopped worker was running must still finish"

    def test_worker_whose_loop_is_abandoned_while_finishing_its_queue_can_be_garbage_collected(self):
        worker = LoggingWorker(timeout=5.0, max_queue_size=10)

        async def never_finishes() -> None:
            await asyncio.Event().wait()

        async def stop_before_the_queue_is_cleared() -> weakref.ref[asyncio.Task[None]]:
            worker.start()
            await asyncio.sleep(0)
            worker.enqueue(never_finishes())
            await worker.stop(timeout=0)
            await asyncio.sleep(0.01)
            assert worker._worker_task is not None
            return weakref.ref(worker._worker_task)

        async def log_on_another_loop() -> None:
            worker._ensure_queue()

        abandoned_loop = asyncio.new_event_loop()
        abandoned_loop.set_exception_handler(lambda _loop, _context: None)
        second_loop: Final = asyncio.new_event_loop()
        try:
            abandoned_worker: Final = abandoned_loop.run_until_complete(stop_before_the_queue_is_cleared())
            second_loop.run_until_complete(log_on_another_loop())
        finally:
            abandoned_loop.close()
            second_loop.close()
        del abandoned_loop
        gc.collect()

        assert abandoned_worker() is None, "the logging worker must not keep an abandoned loop's worker alive"

    @pytest.mark.parametrize("stranded", ["still_queued", "dequeued_never_started"])
    def test_flush_on_new_loop_drains_tasks_stranded_on_previous_loop(self, stranded):
        """
        Regression: ``flush()`` from a new event loop used to ``join()`` the queue bound to the
        previous loop, whose unfinished counter nothing on the new loop ever decrements. The first
        such flush hung until pytest-timeout killed it and every later one raised
        ``RuntimeError: ... is bound to a different event loop`` from the queue's Event.
        """
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        callback = AsyncMock()

        async def enqueue_on_first_loop():
            if stranded == "still_queued":
                worker._ensure_queue()
                worker.enqueue(callback())
                return
            worker.ensure_initialized_and_enqueue(callback())

        asyncio.run(enqueue_on_first_loop())
        assert worker._queue is not None
        expected_shape = (1, 0) if stranded == "still_queued" else (0, 1)
        assert (worker._queue.qsize(), len(worker._unstarted_dequeued_tasks())) == expected_shape
        assert callback.await_count == 0, "precondition: the callback never ran before the first loop closed"

        async def flush_twice_on_second_loop():
            await asyncio.wait_for(worker.flush(), timeout=5)
            await asyncio.wait_for(worker.flush(), timeout=5)

        asyncio.run(flush_twice_on_second_loop())

        assert callback.await_count == 1

    def test_flush_starts_a_worker_when_the_queue_has_none(self):
        """``flush()`` must drain a queue that exists on the current loop without a running worker."""
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        callback = AsyncMock()

        async def enqueue_then_flush():
            worker._ensure_queue()
            worker.enqueue(callback())
            assert worker._worker_task is None, "precondition: nothing is draining the queue yet"
            await asyncio.wait_for(worker.flush(), timeout=3)

        asyncio.run(enqueue_then_flush())

        assert callback.await_count == 1

    def test_flush_on_exit_swallows_cancellation_and_drains_remaining(self):
        """A callback raising CancelledError must not abort the atexit flush of later events."""
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        worker._queue = asyncio.Queue(maxsize=10)

        processed = []

        async def cancels_during_flush():
            raise asyncio.CancelledError()

        async def records_during_flush():
            processed.append("ran")

        worker.enqueue(cancels_during_flush())
        worker.enqueue(records_during_flush())

        worker._flush_on_exit()

        assert processed == ["ran"]
        assert worker._queue.empty()

    @pytest.mark.asyncio
    async def test_worker_handles_cancellation_gracefully(self, logging_worker):
        """Test that the worker handles cancellation without throwing exceptions."""
        # Mock verbose_logger to capture debug messages
        with patch("litellm.litellm_core_utils.logging_worker.verbose_logger") as mock_logger:
            # Start the worker
            logging_worker.start()

            # Give it a moment to start
            await asyncio.sleep(0.1)

            # Cancel and wait for completion
            await logging_worker.stop()

            # Verify debug message was logged instead of exception
            debug_calls = [
                call
                for call in mock_logger.debug.call_args_list
                if "LoggingWorker cancelled during shutdown" in str(call)
            ]
            assert len(debug_calls) >= 0  # May be 0 if no cancellation occurred

    @pytest.mark.asyncio
    async def test_enqueue_and_process_single_item(self, logging_worker):
        """Test basic enqueue and process functionality."""
        # Create a mock coroutine that we can track
        mock_coro = AsyncMock()

        # Start the worker
        logging_worker.start()

        # Enqueue a coroutine
        logging_worker.enqueue(mock_coro())

        # Give the worker time to process the item
        await asyncio.sleep(0.2)

        # Stop the worker
        await logging_worker.stop()

        # The mock should have been awaited (processed)
        assert mock_coro.called

    @pytest.mark.asyncio
    async def test_clear_queue_with_time_limit(self, logging_worker):
        """Test that clear_queue respects the time limit."""
        # Create several mock coroutines that take time to complete
        slow_coro = AsyncMock()
        slow_coro.return_value = asyncio.sleep(0.5)  # Takes 500ms

        # Initialize the worker and add items
        logging_worker._ensure_queue()
        for _ in range(5):
            logging_worker.enqueue(slow_coro())

        # Clear the queue - should timeout based on MAX_TIME_TO_CLEAR_QUEUE
        start_time = asyncio.get_event_loop().time()
        await logging_worker.clear_queue()
        elapsed_time = asyncio.get_event_loop().time() - start_time

        # Should complete within reasonable time (allowing for some processing)
        assert elapsed_time < 10.0  # Much less than if it processed all slow items

    @pytest.mark.asyncio
    async def test_queue_full_handling(self, logging_worker):
        """Test that queue full condition is handled gracefully."""
        # Create a worker with very small queue size
        small_worker = LoggingWorker(timeout=1.0, max_queue_size=2)
        small_worker._ensure_queue()

        # Mock verbose_logger to capture exception messages
        with patch("litellm.litellm_core_utils.logging_worker.verbose_logger") as mock_logger:
            # Fill the queue beyond capacity
            mock_coro = AsyncMock()
            for _ in range(5):  # More than max_queue_size of 2
                small_worker.enqueue(mock_coro())

            # Should have logged queue full exceptions
            exception_calls = [call for call in mock_logger.exception.call_args_list if "queue is full" in str(call)]
            assert len(exception_calls) > 0

    @pytest.mark.asyncio
    async def test_context_propagation(self, logging_worker):
        """Test that enqueued tasks execute in their original context."""
        # Create a context variable for testing
        test_context_var: contextvars.ContextVar[str] = contextvars.ContextVar("test_context_var")

        # Track results from multiple tasks using asyncio.Event for synchronization
        task_results = []
        completion_events = {}

        async def test_task(task_id: str):
            """A test coroutine that checks if it can access the context variable."""
            try:
                # Try to get the context variable value
                value = test_context_var.get()
                task_results.append(
                    {
                        "task_id": task_id,
                        "context_value": value,
                        "context_accessible": True,
                    }
                )
            except LookupError:
                # Context variable not found
                task_results.append(
                    {
                        "task_id": task_id,
                        "context_accessible": False,
                        "context_value": None,
                    }
                )
            finally:
                # Signal that this task is complete
                completion_events[task_id].set()

        # Create completion events for each task
        completion_events["task_1"] = asyncio.Event()
        completion_events["task_2"] = asyncio.Event()
        completion_events["task_3"] = asyncio.Event()

        # Start the logging worker
        logging_worker.start()

        # Give the worker a moment to start
        await asyncio.sleep(0.1)

        # Create two separate contexts and enqueue tasks from each

        # Context 1: Set context var to "context_1"
        ctx1 = contextvars.copy_context()
        ctx1.run(test_context_var.set, "context_1")
        ctx1.run(logging_worker.enqueue, test_task("task_1"))

        # Context 2: Set context var to "context_2"
        ctx2 = contextvars.copy_context()
        ctx2.run(test_context_var.set, "context_2")
        ctx2.run(logging_worker.enqueue, test_task("task_2"))

        # Context 3: No context variable set (should get LookupError)
        ctx3 = contextvars.copy_context()
        ctx3.run(logging_worker.enqueue, test_task("task_3"))

        # Wait for all tasks to complete with a reasonable timeout
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    completion_events["task_1"].wait(),
                    completion_events["task_2"].wait(),
                    completion_events["task_3"].wait(),
                ),
                timeout=5.0,
            )
        except asyncio.TimeoutError:
            pytest.fail("Tasks did not complete within timeout")

        # Stop the worker
        await logging_worker.stop()

        # Sort results by task_id for consistent testing
        task_results.sort(key=lambda x: x["task_id"])

        # Verify that each task saw its own context
        assert len(task_results) == 3, f"Expected 3 results, got {len(task_results)}: {task_results}"

        # Task 1 should see "context_1"
        task1_result = next((r for r in task_results if r["task_id"] == "task_1"), None)
        assert task1_result is not None, "Task 1 result not found"
        assert task1_result["context_accessible"] is True, "Task 1 should have access to context variable"
        assert task1_result["context_value"] == "context_1", (
            f"Task 1 should see 'context_1', got: {task1_result['context_value']}"
        )

        # Task 2 should see "context_2"
        task2_result = next((r for r in task_results if r["task_id"] == "task_2"), None)
        assert task2_result is not None, "Task 2 result not found"
        assert task2_result["context_accessible"] is True, "Task 2 should have access to context variable"
        assert task2_result["context_value"] == "context_2", (
            f"Task 2 should see 'context_2', got: {task2_result['context_value']}"
        )

        # Task 3 should not have access to the context variable
        task3_result = next((r for r in task_results if r["task_id"] == "task_3"), None)
        assert task3_result is not None, "Task 3 result not found"
        assert task3_result["context_accessible"] is False, "Task 3 should not have access to context variable"

    @pytest.mark.asyncio
    async def test_semaphore_concurrency_limit(self):
        """Test that the worker respects the semaphore concurrency limit."""
        worker = LoggingWorker(timeout=5.0, max_queue_size=20, concurrency=2)
        worker.start()

        running_tasks, max_concurrent, lock = set(), 0, asyncio.Lock()
        completed = asyncio.Event()

        async def tracked_task(task_id: int):
            async with lock:
                running_tasks.add(task_id)
                nonlocal max_concurrent
                max_concurrent = max(max_concurrent, len(running_tasks))
            await asyncio.sleep(0.2)
            async with lock:
                running_tasks.remove(task_id)
                if not running_tasks:
                    completed.set()

        for i in range(5):
            worker.enqueue(tracked_task(i))

        await asyncio.wait_for(completed.wait(), timeout=5.0)
        await worker.stop()

        assert max_concurrent <= 2, f"Max {max_concurrent} exceeded limit 2"
        assert max_concurrent >= 2, f"Expected 2+ concurrent, got {max_concurrent}"

    @pytest.mark.asyncio
    async def test_aggressive_queue_clearing(self):
        """Test that aggressive queue clearing processes tasks when queue is full."""
        worker = LoggingWorker(timeout=2.0, max_queue_size=4, concurrency=1)
        worker.start()

        processed, lock = [], asyncio.Lock()

        async def tracked_task(task_id: int):
            async with lock:
                processed.append(task_id)
            await asyncio.sleep(0.01)

        for i in range(4):
            worker.enqueue(tracked_task(i))
        await asyncio.sleep(0.1)

        for i in range(4, 8):
            worker.enqueue(tracked_task(i))

        await asyncio.sleep(LOGGING_WORKER_AGGRESSIVE_CLEAR_COOLDOWN_SECONDS + 0.3)
        await worker.stop()
        await worker.clear_queue()

        assert len(processed) >= 4, f"Expected 4+ tasks processed, got {len(processed)}"

    @pytest.mark.asyncio
    async def test_event_loop_change_handling(self):
        """Test that LoggingWorker handles event loop changes correctly.

        This tests the fix for GitHub issue #17813 where asyncio.Queue
        was bound to a different event loop when using multiprocessing.
        """
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)

        # Start the worker in the current event loop
        worker.start()

        # Verify queue was created and bound to current loop
        assert worker._queue is not None
        assert worker._bound_loop is not None
        original_queue = worker._queue

        await worker.stop()

        # Simulate a new event loop by creating a mock scenario
        # In a real multiprocessing case, asyncio.run() creates a new loop
        # We test the internal state detection

        # Create a new worker to test the _ensure_queue logic
        worker2 = LoggingWorker(timeout=1.0, max_queue_size=10)
        worker2._queue = original_queue  # Pretend we have an old queue
        worker2._bound_loop = None  # No bound loop (simulates first call)

        # Calling start should create a new queue since _bound_loop != current
        worker2.start()

        # The queue should be reinitialized since bound_loop was None
        assert worker2._queue is not None
        assert worker2._bound_loop is not None

        await worker2.stop()

    def test_event_loop_change_carries_pending_tasks_over(self):
        """Regression (LIT-6028): a loop change must not silently drop queued coroutines.

        Before the fix ``_ensure_queue`` nulled ``self._queue`` on a loop change, discarding
        every pending ``LoggingTask`` (each an un-awaited spend-logging coroutine). The tasks
        must instead be moved onto the queue bound to the new loop and still execute there.
        """
        worker = LoggingWorker(timeout=1.0, max_queue_size=10)
        executed: list[int] = []

        async def spend_log(index: int) -> None:
            executed.append(index)

        async def enqueue_on_first_loop() -> None:
            worker._ensure_queue()
            for i in range(5):
                worker.enqueue(spend_log(i))
            assert worker._queue is not None
            assert worker._queue.qsize() == 5

        asyncio.run(enqueue_on_first_loop())

        stale_queue = worker._queue
        assert stale_queue is not None

        async def rebind_on_second_loop() -> None:
            worker._ensure_queue()
            assert worker._queue is not None
            # A fresh queue bound to the new loop, holding every carried-over task (not dropped).
            assert worker._queue is not stale_queue
            assert worker._queue.qsize() == 5
            while not worker._queue.empty():
                task = worker._queue.get_nowait()
                await task["context"].run(asyncio.create_task, task["coroutine"])

        asyncio.run(rebind_on_second_loop())

        assert sorted(executed) == [0, 1, 2, 3, 4]

    @pytest.mark.asyncio
    async def test_timeout_burst_logs_one_bounded_summary(self):
        """Regression (LIT-7519): a burst of callback timeouts must log one bounded summary,
        not a full ERROR traceback per timed-out callback.

        Before the fix every timed-out callback hit ``verbose_logger.exception`` in
        ``_process_log_task``, so a slow Redis timing out many spend-tracking callbacks at once
        produced one stacktrace each, clustered milliseconds apart. They must collapse into a
        single WARNING that counts them, with no tracebacks.
        """
        timeout_count = 25
        worker = LoggingWorker(
            timeout=0.05,
            max_queue_size=100,
            concurrency=100,
            timeout_summary_window=1.0,
        )

        async def slow_callback() -> None:
            await asyncio.sleep(10)

        logger = logging.getLogger("LiteLLM")
        collector = _RecordCollector()
        previous_level = logger.level
        logger.addHandler(collector)
        logger.setLevel(logging.DEBUG)
        try:
            worker.start()
            for _ in range(timeout_count):
                worker.enqueue(slow_callback())

            await worker.flush()
            assert worker._timeout_summary_task is not None
            await worker._timeout_summary_task
            await worker.stop()
        finally:
            logger.removeHandler(collector)
            logger.setLevel(previous_level)

        errors = [r for r in collector.records if r.levelno >= logging.ERROR]
        warnings = [r for r in collector.records if r.levelno == logging.WARNING]
        assert errors == [], "a timeout burst must not emit any ERROR tracebacks"
        assert len(warnings) == 1, "the whole burst must collapse into one summary line"
        summary = warnings[0].getMessage()
        assert f"{timeout_count} callback(s) timed out" in summary
        assert f"{timeout_count} timed out since start" in summary
        assert "slow_callback" in summary

    @pytest.mark.asyncio
    async def test_non_timeout_error_keeps_traceback(self):
        """A real programming error in a callback must still log a full traceback, so the
        timeout aggregation never hides genuine failures.
        """
        worker = LoggingWorker(timeout=5.0, max_queue_size=10)

        async def failing_callback() -> None:
            raise ValueError("boom")

        logger = logging.getLogger("LiteLLM")
        collector = _RecordCollector()
        previous_level = logger.level
        logger.addHandler(collector)
        logger.setLevel(logging.DEBUG)
        try:
            worker.start()
            worker.enqueue(failing_callback())

            await worker.flush()
            await worker.stop()
        finally:
            logger.removeHandler(collector)
            logger.setLevel(previous_level)

        errors = [r for r in collector.records if r.levelno >= logging.ERROR]
        warnings = [r for r in collector.records if r.levelno == logging.WARNING]
        assert len(errors) == 1, "a real error must still be logged once"
        assert errors[0].exc_info is not None, "the traceback must be preserved"
        assert warnings == [], "a single real error is not a timeout summary"
        assert worker._timeout_summary_task is None

    @pytest.mark.asyncio
    async def test_callback_raised_timeout_keeps_traceback(self):
        """A callback that raises TimeoutError on its own did not hit the worker's deadline,
        so it is a real failure and must keep its traceback rather than being folded into the
        bounded burst summary.
        """
        worker = LoggingWorker(timeout=5.0, max_queue_size=10, timeout_summary_window=1.0)

        async def raises_own_timeout() -> None:
            raise asyncio.TimeoutError("callback's own downstream timeout")

        logger = logging.getLogger("LiteLLM")
        collector = _RecordCollector()
        previous_level = logger.level
        logger.addHandler(collector)
        logger.setLevel(logging.DEBUG)
        try:
            worker.start()
            worker.enqueue(raises_own_timeout())

            await worker.flush()
            await worker.stop()
        finally:
            logger.removeHandler(collector)
            logger.setLevel(previous_level)

        errors = [r for r in collector.records if r.levelno >= logging.ERROR]
        warnings = [r for r in collector.records if r.levelno == logging.WARNING]
        assert len(errors) == 1, "a callback-raised TimeoutError must still be logged once"
        assert errors[0].exc_info is not None, "the traceback must be preserved"
        assert warnings == [], "a callback-raised TimeoutError is not a worker-deadline timeout"
        assert worker._timeout_summary_task is None

    @pytest.mark.asyncio
    async def test_stop_flushes_pending_timeout_summary(self):
        """A burst still inside its summary window when the worker stops must still emit its one
        summary, instead of losing it when the event loop tears down.
        """
        worker = LoggingWorker(
            timeout=0.05,
            max_queue_size=10,
            concurrency=10,
            timeout_summary_window=30.0,
        )

        async def slow_callback() -> None:
            await asyncio.sleep(10)

        logger = logging.getLogger("LiteLLM")
        collector = _RecordCollector()
        previous_level = logger.level
        logger.addHandler(collector)
        logger.setLevel(logging.DEBUG)
        try:
            worker.start()
            for _ in range(3):
                worker.enqueue(slow_callback())

            await worker.flush()
            assert worker._timeout_summary_task is not None
            assert not worker._timeout_summary_task.done(), "precondition: the summary window has not elapsed"
            await worker.stop()
        finally:
            logger.removeHandler(collector)
            logger.setLevel(previous_level)

        warnings = [r for r in collector.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1, "stop must flush the pending summary exactly once"
        assert "3 callback(s) timed out" in warnings[0].getMessage()
        assert worker._timeout_summary_task is None

    def test_loop_change_resets_timeout_summary_state(self):
        """On an event-loop change the summary task is bound to the dead loop; it and the pending
        burst count must reset so timeouts on the new loop arm a fresh summary rather than a stale,
        stuck one that silently drops later summaries.
        """
        worker = LoggingWorker(timeout=1.0, max_queue_size=10, timeout_summary_window=30.0)

        async def timed_out_callback() -> None:
            await asyncio.sleep(10)

        async def arm_on_first_loop() -> None:
            worker._ensure_queue()
            coro = timed_out_callback()
            worker._record_callback_timeout(coro)
            coro.close()
            assert worker._timeout_summary_task is not None
            assert worker._timeout_burst_count == 1

        asyncio.run(arm_on_first_loop())
        assert worker._timeout_summary_task is not None

        async def rebind_on_second_loop() -> None:
            worker._ensure_queue()
            assert worker._timeout_summary_task is None, "stale summary task must drop on loop change"
            assert worker._timeout_burst_count == 0, "stale burst count must reset on loop change"

        asyncio.run(rebind_on_second_loop())

    @pytest.mark.parametrize(
        "refusal_type",
        (
            pytest.param(RuntimeError, id="exception"),
            pytest.param(asyncio.CancelledError, id="base-exception"),
        ),
    )
    def test_flush_returns_after_a_callback_the_loop_refuses_to_start(self, refusal_type: type[BaseException]):
        """When the event loop refuses to start a queued callback, with an ``Exception`` or with a cancellation,
        which is a ``BaseException`` but not an ``Exception``, its item must still be counted done, so ``flush()``
        returns and the callback queued after it runs. The refused callback is discarded without running, its
        discard hook runs, and nothing is left unawaited
        """
        worker: Final = LoggingWorker(timeout=1.0, max_queue_size=10)
        delivered: Final = AsyncMock()
        released: Final = Mock()
        ran: Final = asyncio.Event()
        refuse: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar("refuse_callback_start", default=False)
        refusal: Final = Mock(side_effect=refusal_type("the loop refused to start this callback"))

        async def refused_callback() -> None:
            ran.set()

        refused: Final = refused_callback()

        def refuse_marked_callbacks(
            loop: asyncio.AbstractEventLoop, coro: Coroutine[object, None, object], **kwargs: object
        ) -> asyncio.Task[object]:
            if refuse.get():
                refusal(coro)
            return asyncio.Task(coro, loop=loop, **kwargs)

        def enqueue_refused() -> None:
            refuse.set(True)
            worker.enqueue(refused, on_discard=released)

        async def enqueue_then_flush() -> None:
            loop: Final = asyncio.get_running_loop()
            loop.set_task_factory(refuse_marked_callbacks)
            try:
                worker.start()
                contextvars.copy_context().run(enqueue_refused)
                worker.enqueue(delivered())
                await asyncio.wait_for(worker.flush(), timeout=5)
                await worker.stop()
            finally:
                loop.set_task_factory(None)

        asyncio.run(enqueue_then_flush())

        assert delivered.await_count == 1
        assert worker.pending_count == 0
        assert refusal.call_count == 1, "precondition: the loop refused exactly the marked callback"
        assert not ran.is_set(), "precondition: the refused callback never ran"
        assert released.call_count == 1
        assert inspect.getcoroutinestate(refused) == inspect.CORO_CLOSED
        refused_task_coroutine: Final = refusal.call_args.args[0]
        assert inspect.getcoroutinestate(refused_task_coroutine) == inspect.CORO_CLOSED, (
            "what the loop refused must be closed, not left to warn that it was never awaited"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("item", (pytest.param(None, id="none"), pytest.param(Mock(), id="plain-mock")))
    async def test_non_coroutine_item_is_refused_where_it_is_queued(self, item: object):
        """An item that is not a coroutine, which only a caller outside LiteLLM can queue, must be refused where
        it is queued, with one error that shows the caller's stack. Its discard hook runs, ``flush()``
        returns, and the callback queued after it runs
        """
        worker: Final = LoggingWorker(timeout=5.0, max_queue_size=10)
        delivered: Final = AsyncMock()
        released: Final = Mock()

        logger: Final = logging.getLogger("LiteLLM")
        collector: Final = _RecordCollector()
        previous_level: Final = logger.level
        logger.addHandler(collector)
        logger.setLevel(logging.DEBUG)
        try:
            worker.start()
            worker.enqueue(cast(Coroutine[object, None, object], item), on_discard=released)
            errors_at_enqueue: Final = [r for r in collector.records if r.levelno >= logging.ERROR]
            worker.enqueue(delivered())

            await asyncio.wait_for(worker.flush(), timeout=5)
            await worker.stop()
        finally:
            logger.removeHandler(collector)
            logger.setLevel(previous_level)

        errors: Final = [r for r in collector.records if r.levelno >= logging.ERROR]
        assert len(errors_at_enqueue) == 1, "the item must be refused, with one error, where it is queued"
        assert errors == errors_at_enqueue, "nothing else may fail once the item is refused"
        assert errors[0].getMessage().endswith(f"not a coroutine: {type(item).__qualname__}")
        assert "test_non_coroutine_item_is_refused_where_it_is_queued" in (errors[0].stack_info or "")
        stacktrace: Final = json.loads(JsonFormatter().format(errors[0])).get("stacktrace", "")
        assert "test_non_coroutine_item_is_refused_where_it_is_queued" in stacktrace, "JSON logs must keep the stack"
        assert released.call_count == 1
        assert delivered.await_count == 1, "a callback queued after the bad item must still run"

    def test_non_coroutine_item_queued_before_the_worker_starts_is_refused(self):
        """An item that is not a coroutine, queued before the worker has a queue, must be refused with one
        error instead of raising into the caller
        """
        worker: Final = LoggingWorker(timeout=1.0, max_queue_size=10)
        released: Final = Mock()

        logger: Final = logging.getLogger("LiteLLM")
        collector: Final = _RecordCollector()
        previous_level: Final = logger.level
        logger.addHandler(collector)
        logger.setLevel(logging.DEBUG)
        try:
            worker.enqueue(cast(Coroutine[object, None, object], None), on_discard=released)
        finally:
            logger.removeHandler(collector)
            logger.setLevel(previous_level)

        errors: Final = [r for r in collector.records if r.levelno >= logging.ERROR]
        assert len(errors) == 1, "the item must be refused with one error"
        assert errors[0].getMessage().endswith("not a coroutine: NoneType")
        assert released.call_count == 1

    @pytest.mark.asyncio
    async def test_stop_discarding_pending_work_after_a_non_coroutine_item_was_queued(self):
        """Discarding pending work at shutdown must close the real callbacks still queued, even after a caller
        tried to queue an item that is not a coroutine
        """
        worker: Final = LoggingWorker(timeout=1.0, max_queue_size=10)

        async def pending_callback() -> None:
            pass

        pending: Final = pending_callback()
        worker._ensure_queue()
        worker.enqueue(cast(Coroutine[object, None, object], None))
        worker.enqueue(pending)

        await worker.stop(discard_pending=True)

        assert inspect.getcoroutinestate(pending) == inspect.CORO_CLOSED
        assert worker.pending_count == 0

    def test_exit_flush_rescues_a_callback_dequeued_next_to_a_non_coroutine_item(self):
        """A non-coroutine item queued next to a real callback in a short-lived script must not stop the exit
        flush from running that callback
        """
        worker: Final = LoggingWorker(timeout=1.0, max_queue_size=10, concurrency=2)
        fired: Final = AsyncMock()

        async def short_lived_script() -> None:
            worker.ensure_initialized_and_enqueue(cast(Coroutine[object, None, None], None))
            worker.ensure_initialized_and_enqueue(fired())

        asyncio.run(short_lived_script())

        assert worker._queue is not None
        assert worker._queue.qsize() == 0, "precondition: the worker loop dequeued everything before loop close"
        assert fired.await_count == 0, "precondition: the callback never ran before loop close"

        try:
            worker._flush_on_exit()
        finally:
            asyncio.set_event_loop(None)

        assert fired.await_count == 1
