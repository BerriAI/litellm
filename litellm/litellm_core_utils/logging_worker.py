# This file may be a good candidate to be the first one to be refactored into a separate process,
# for the sake of performance and scalability.

import asyncio
import atexit
import contextvars
import inspect
import logging
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from typing import Final

from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.constants import (
    LOGGING_WORKER_AGGRESSIVE_CLEAR_COOLDOWN_SECONDS,
    LOGGING_WORKER_CLEAR_PERCENTAGE,
    LOGGING_WORKER_CONCURRENCY,
    LOGGING_WORKER_MAX_QUEUE_SIZE,
    LOGGING_WORKER_MAX_TIME_PER_COROUTINE,
    LOGGING_WORKER_TIMEOUT_SUMMARY_WINDOW_SECONDS,
    MAX_ITERATIONS_TO_CLEAR_QUEUE,
    MAX_TIME_TO_CLEAR_QUEUE,
)

_CALLBACK_DEADLINE: Final[contextvars.ContextVar[float | None]] = contextvars.ContextVar(
    "logging_callback_deadline", default=None
)


def optional_callback_budget(maximum: float, *, fraction: float = 0.25) -> float:
    deadline: Final = _CALLBACK_DEADLINE.get()
    return (
        maximum
        if deadline is None
        else max(0.0, min(maximum, (deadline - asyncio.get_running_loop().time()) * fraction))
    )


async def _run_callback(coroutine: Coroutine[object, None, object]) -> object:
    return await coroutine


def _coroutine_name(coroutine: Coroutine[object, None, object]) -> str:
    return getattr(coroutine, "__qualname__", None) or getattr(coroutine, "__name__", None) or type(coroutine).__name__


class LoggingTask(TypedDict):
    """
    A logging task with its associated context to ensure logging is executed in
    the original task's context.
    """

    coroutine: Coroutine[object, None, object]
    context: contextvars.Context
    on_discard: ReadOnly[Callable[[], None] | None]


class LoggingWorker:
    """
    A simple, async logging worker that processes log coroutines in the background.
    Designed to be best-effort with bounded queues to prevent backpressure.

    This leads to a +200 RPS performance improvement when using LiteLLM Python SDK or Proxy Server.
    - Use this to queue coroutine tasks that are not critical to the main flow of the application. e.g Success/Error callbacks, logging, etc.
    """

    def __init__(
        self,
        timeout: float = LOGGING_WORKER_MAX_TIME_PER_COROUTINE,
        max_queue_size: int = LOGGING_WORKER_MAX_QUEUE_SIZE,
        concurrency: int = LOGGING_WORKER_CONCURRENCY,
        timeout_summary_window: float = LOGGING_WORKER_TIMEOUT_SUMMARY_WINDOW_SECONDS,
        *,
        retry_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.timeout = timeout
        self.max_queue_size = max_queue_size
        self.concurrency = concurrency
        self.timeout_summary_window = timeout_summary_window
        self._queue: asyncio.Queue[LoggingTask] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._running_tasks: set[asyncio.Task[None]] = set()
        self._workers_clearing_their_queue: weakref.WeakSet[asyncio.Task[None]] = weakref.WeakSet()
        self._overflow_tasks: set[asyncio.Task[None]] = set()  # mutable-ok: done callbacks discard refs
        self._pending_enqueues: dict[int, LoggingTask] = {}  # mutable-ok: retries and shutdown share callback ownership
        self._retry_sleep = retry_sleep
        self._dequeued_tasks: dict[int, LoggingTask] = {}  # mutable-ok: refs so flush can rescue never-started tasks
        self._sem: asyncio.Semaphore | None = None
        self._bound_loop: asyncio.AbstractEventLoop | None = None
        self._last_aggressive_clear_time: float = 0.0
        self._aggressive_clear_in_progress: bool = False
        self._timeout_total: int = 0
        self._timeout_burst_count: int = 0
        self._timeout_last_callback: str | None = None
        self._timeout_summary_task: asyncio.Task[None] | None = None

        self._after_exit_flush: list[Callable[[], None]] = []  # mutable-ok: loggers register as they start
        # Register cleanup handler to flush remaining events on exit
        atexit.register(self._exit)

    def _track_dequeued(self, task: LoggingTask) -> None:
        self._dequeued_tasks[id(task)] = task

    def _untrack_dequeued(self, task: LoggingTask) -> None:
        self._dequeued_tasks.pop(id(task), None)

    def _unstarted_dequeued_tasks(self) -> tuple[LoggingTask, ...]:
        return tuple(
            task
            for task in self._dequeued_tasks.values()
            if inspect.getcoroutinestate(task["coroutine"]) == inspect.CORO_CREATED
        )

    def _requeue_unstarted_dequeued(self, new_queue: "asyncio.Queue[LoggingTask]") -> int:
        revived: Final = self._unstarted_dequeued_tasks()
        self._dequeued_tasks.clear()
        for index, revived_task in enumerate(revived):
            try:
                new_queue.put_nowait(revived_task)
            except asyncio.QueueFull:
                for leftover in revived[index:]:
                    self._track_dequeued(leftover)
                return index
        return len(revived)

    def _run_coroutine_silently(
        self, loop: asyncio.AbstractEventLoop, coroutine: Coroutine[object, None, object]
    ) -> bool:
        token: Final = _CALLBACK_DEADLINE.set(loop.time() + self.timeout)
        try:
            loop.run_until_complete(asyncio.wait_for(coroutine, timeout=self.timeout))
        except (Exception, asyncio.CancelledError):  # noqa: BLE001  # atexit flush must never break the user's program
            return False
        finally:
            _CALLBACK_DEADLINE.reset(token)
        return True

    def _create_callback_task(self, task: LoggingTask) -> asyncio.Task[object]:
        context: Final = task["context"].copy()
        context.run(_CALLBACK_DEADLINE.set, asyncio.get_running_loop().time() + self.timeout)
        return context.run(asyncio.create_task, _run_callback(task["coroutine"]))

    def _discard_if_unstarted(self, task: LoggingTask) -> None:
        if inspect.getcoroutinestate(task["coroutine"]) == inspect.CORO_CREATED:
            self._discard(task)

    @staticmethod
    def _drain_pending(queue: "asyncio.Queue[LoggingTask]") -> tuple[LoggingTask, ...]:
        """Pop every task still queued, without awaiting them, so they can be moved to another queue."""

        def _pop_until_empty() -> Iterator[LoggingTask]:
            while True:
                try:
                    yield queue.get_nowait()
                except asyncio.QueueEmpty:
                    return

        return tuple(_pop_until_empty())

    def _ensure_queue(self) -> None:
        """Initialize the queue if it doesn't exist or if event loop has changed."""
        try:
            current_loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop, can't initialize
            return

        # The queue, semaphore and worker task are all bound to the loop that created them. On a
        # loop change we hand the still-pending tasks to a fresh queue instead of dropping them,
        # so queued spend-logging coroutines are not silently discarded (and never left un-awaited).
        if self._queue is not None and self._bound_loop is not current_loop:
            carried_over: Final = self._drain_pending(self._queue)
            new_queue: Final[asyncio.Queue[LoggingTask]] = asyncio.Queue(maxsize=self.max_queue_size)
            for carried_task in carried_over:
                new_queue.put_nowait(carried_task)
            revived_count: Final = self._requeue_unstarted_dequeued(new_queue)
            if carried_over or revived_count:
                verbose_logger.warning(
                    "LoggingWorker: event loop changed; carried %d pending and revived %d dequeued logging task(s) onto the new loop",
                    len(carried_over),
                    revived_count,
                )
            else:
                verbose_logger.debug("LoggingWorker: Event loop changed, reinitializing queue and worker")
            self._sem = None
            self._cancel_worker_left_on_previous_loop()
            self._worker_task = None
            self._running_tasks.clear()
            self._overflow_tasks.clear()
            self._timeout_summary_task = None
            self._timeout_burst_count = 0
            self._queue = new_queue
            self._bound_loop = current_loop
            return

        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self.max_queue_size)
            self._bound_loop = current_loop

    def _cancel_worker_left_on_previous_loop(self) -> None:
        worker_task: Final = self._worker_task
        previous_loop: Final = self._bound_loop
        if worker_task is None or worker_task.done():
            return
        if previous_loop is None or previous_loop.is_closed():
            return
        previous_loop.call_soon_threadsafe(self._cancel_worker_unless_clearing_its_queue, worker_task)

    def _cancel_worker_unless_clearing_its_queue(self, worker_task: asyncio.Task[None]) -> None:
        if worker_task not in self._workers_clearing_their_queue:
            worker_task.cancel()

    def start(self) -> None:
        """Start the logging worker. Idempotent - safe to call multiple times."""
        self._ensure_queue()
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.concurrency)
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())
        if not self._overflow_tasks:
            self._aggressive_clear_in_progress = False
            for pending in tuple(self._pending_enqueues.values()):
                self._schedule_delayed_enqueue_retry(pending)

    async def _process_log_task(
        self, task: LoggingTask, sem: asyncio.Semaphore, queue: "asyncio.Queue[LoggingTask]"
    ) -> None:
        """Runs the logging task and handles cleanup. Releases semaphore when done."""
        try:
            if self._queue is not None:
                # Run the coroutine in its original context
                callback_task: Final = self._create_callback_task(task)
                try:
                    await asyncio.wait_for(callback_task, timeout=self.timeout)
                except asyncio.TimeoutError as e:
                    if callback_task.cancelled():
                        self._record_callback_timeout(task["coroutine"])
                    else:
                        verbose_logger.exception("LoggingWorker error: %s", e)
                except Exception as e:
                    verbose_logger.exception("LoggingWorker error: %s", e)
                finally:
                    self._discard_if_unstarted(task)
                    self._untrack_dequeued(task)
                    queue.task_done()
        finally:
            # Always release semaphore, even if queue is None
            sem.release()

    def _record_callback_timeout(self, coroutine: Coroutine[object, None, object]) -> None:
        """Count a callback timeout and arm a debounced summary, so a burst of timeouts
        (e.g. a slow Redis timing out many callbacks at once) logs one bounded line rather
        than a full ERROR stacktrace per callback."""
        self._timeout_total += 1
        self._timeout_burst_count += 1
        self._timeout_last_callback = _coroutine_name(coroutine)
        if self._timeout_summary_task is None or self._timeout_summary_task.done():
            self._timeout_summary_task = asyncio.create_task(self._flush_timeout_summary())

    async def _flush_timeout_summary(self) -> None:
        """After the burst settles, log one bounded summary covering every timeout in it."""
        await asyncio.sleep(self.timeout_summary_window)
        self._emit_timeout_summary()

    def _emit_timeout_summary(self) -> None:
        """Log one bounded summary for the current burst and reset the burst counter."""
        burst_count: Final = self._timeout_burst_count
        self._timeout_burst_count = 0
        if burst_count <= 0:
            return
        verbose_logger.warning(
            "LoggingWorker: %d callback(s) timed out after %ss (callback: %s); %d timed out since start",
            burst_count,
            self.timeout,
            self._timeout_last_callback,
            self._timeout_total,
        )

    async def _worker_loop(self) -> None:
        """Main worker loop that gets tasks and schedules them to run concurrently."""
        queue: Final = self._queue
        try:
            if queue is None or self._sem is None:
                return

            while True:
                # Acquire semaphore before removing task from queue to prevent
                # unbounded growth of waiting tasks
                await self._sem.acquire()
                try:
                    task = await queue.get()
                    self._track_dequeued(task)
                    # Track each spawned coroutine so we can cancel on shutdown.
                    processing_task = asyncio.create_task(self._process_log_task(task, self._sem, queue))
                    self._running_tasks.add(processing_task)
                    processing_task.add_done_callback(self._running_tasks.discard)
                except Exception:
                    # If task creation fails, release semaphore to prevent deadlock
                    self._sem.release()
                    raise

        except asyncio.CancelledError:
            verbose_logger.debug("LoggingWorker cancelled during shutdown")
            # Attempt to clear remaining items to prevent "never awaited" warnings
            worker_task: Final = asyncio.current_task()
            if worker_task is not None:
                self._workers_clearing_their_queue.add(worker_task)
            try:
                await self.clear_queue(queue)
            finally:
                if worker_task is not None:
                    self._workers_clearing_their_queue.discard(worker_task)

    def enqueue(self, coroutine: Coroutine[object, None, object], on_discard: Callable[[], None] | None = None) -> None:
        """
        Add a coroutine to the logging queue.
        Hot path: never blocks, aggressively clears queue if full.
        """
        # Capture the current context when enqueueing
        task: Final = LoggingTask(coroutine=coroutine, context=contextvars.copy_context(), on_discard=on_discard)
        if self._queue is None:
            self._discard(task)
            return

        self._enqueue_task(task)

    @staticmethod
    def _discard(task: LoggingTask) -> None:
        task["coroutine"].close()
        on_discard: Final = task["on_discard"]
        if on_discard is not None:
            on_discard()

    def _discard_pending_enqueues(self) -> int:
        rejected: Final = tuple(self._pending_enqueues.values())
        self._pending_enqueues.clear()
        for task in rejected:
            self._discard(task)
        return len(rejected)

    def _enqueue_task(self, task: LoggingTask) -> None:
        if self._queue is None:
            return
        try:
            self._queue.put_nowait(task)
        except asyncio.QueueFull:
            verbose_logger.exception("LoggingWorker queue is full")
            self._pending_enqueues[id(task)] = task
            self._handle_queue_full(task)
        else:
            self._pending_enqueues.pop(id(task), None)

    def _start_overflow_task(self, coroutine: Coroutine[object, object, None]) -> None:
        task: Final = asyncio.create_task(coroutine)
        self._overflow_tasks.add(task)
        task.add_done_callback(self._overflow_tasks.discard)

    def _should_start_aggressive_clear(self) -> bool:
        """
        Check if we should start a new aggressive clear operation.
        Returns True if cooldown period has passed and no clear is in progress.
        """
        if self._aggressive_clear_in_progress:
            return False

        try:
            loop: Final = asyncio.get_running_loop()
            current_time: Final = loop.time()
            time_since_last_clear: Final = current_time - self._last_aggressive_clear_time

            if time_since_last_clear < LOGGING_WORKER_AGGRESSIVE_CLEAR_COOLDOWN_SECONDS:
                return False

            return True
        except RuntimeError:
            # No event loop running, drop the task
            return False

    def _mark_aggressive_clear_started(self) -> None:
        """
        Mark that an aggressive clear operation has started.

        Note: This should only be called after _should_start_aggressive_clear()
        returns True, which guarantees an event loop exists.
        """
        loop: Final = asyncio.get_running_loop()
        self._last_aggressive_clear_time = loop.time()
        self._aggressive_clear_in_progress = True

    def _handle_queue_full(self, task: LoggingTask) -> None:
        """
        Handle queue full condition by either starting an aggressive clear
        or scheduling a delayed retry.
        """

        if self._should_start_aggressive_clear():
            self._mark_aggressive_clear_started()
            # Schedule clearing as async task so enqueue returns immediately (non-blocking)
            self._start_overflow_task(self._aggressively_clear_queue_async(task))
        else:
            # Cooldown active or clear in progress, schedule a delayed retry
            self._schedule_delayed_enqueue_retry(task)

    def _calculate_retry_delay(self) -> float:
        """
        Calculate the delay before retrying an enqueue operation.
        Returns the delay in seconds.
        """
        try:
            loop: Final = asyncio.get_running_loop()
            current_time: Final = loop.time()
            time_since_last_clear: Final = current_time - self._last_aggressive_clear_time
            remaining_cooldown: Final = max(
                0.0,
                LOGGING_WORKER_AGGRESSIVE_CLEAR_COOLDOWN_SECONDS - time_since_last_clear,
            )
            # Add a small buffer (10% of cooldown or 50ms, whichever is larger) to ensure
            # cooldown has expired and aggressive clear has completed
            return remaining_cooldown + max(0.05, LOGGING_WORKER_AGGRESSIVE_CLEAR_COOLDOWN_SECONDS * 0.1)
        except RuntimeError:
            # No event loop, return minimum delay
            return 0.1

    def _schedule_delayed_enqueue_retry(self, task: LoggingTask) -> None:
        """
        Schedule a delayed retry to enqueue the task after cooldown expires.
        This prevents dropping tasks when the queue is full during cooldown.
        Preserves the original task context.
        """
        try:
            # Check that we have a running event loop (will raise RuntimeError if not)
            asyncio.get_running_loop()
            delay: Final = self._calculate_retry_delay()

            # Schedule the retry as a background task
            self._start_overflow_task(self._retry_enqueue_task(task, delay))
        except RuntimeError:
            # No event loop, drop the task as we can't schedule a retry
            self._pending_enqueues.pop(id(task), None)
            self._discard(task)

    async def _retry_enqueue_task(self, task: LoggingTask, delay: float) -> None:
        """
        Retry enqueueing the task after delay, preserving original context.
        This is called as a background task from _schedule_delayed_enqueue_retry.
        """
        await self._retry_sleep(delay)
        self._enqueue_task(task)

    def _extract_tasks_from_queue(self) -> list[LoggingTask]:
        """
        Extract tasks from the queue to make room.
        Returns a list of extracted tasks based on percentage of queue size.
        """
        if self._queue is None:
            return []

        # Calculate items based on percentage of queue size
        items_to_extract = (self.max_queue_size * LOGGING_WORKER_CLEAR_PERCENTAGE) // 100
        # Use actual queue size to avoid unnecessary iterations
        actual_size: Final = self._queue.qsize()
        if actual_size == 0:
            return []
        items_to_extract = min(items_to_extract, actual_size)

        # Extract tasks from queue (using list comprehension would require wrapping in try/except)
        extracted_tasks: Final[list[LoggingTask]] = []
        for _ in range(items_to_extract):
            try:
                extracted_tasks.append(extracted := self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
            self._track_dequeued(extracted)

        return extracted_tasks

    async def _aggressively_clear_queue_async(self, new_task: LoggingTask | None = None) -> None:
        """
        Aggressively clear the queue by extracting and processing items.
        This is called when the queue is full to prevent dropping logs.
        Fully async and non-blocking - runs in background task.
        """
        try:
            if self._queue is None:
                return

            extracted_tasks: Final = self._extract_tasks_from_queue()
            if new_task is not None:
                self._enqueue_task(new_task)
            if extracted_tasks:
                await asyncio.gather(*(self._process_single_task(task) for task in extracted_tasks))
        except Exception as e:
            verbose_logger.exception("LoggingWorker error during aggressive clear: %s", e)
        finally:
            # Always reset the flag even if an error occurs
            self._aggressive_clear_in_progress = False

    async def _process_single_task(self, task: LoggingTask) -> None:
        """Process a task extracted from the queue and mark it done."""
        if self._queue is None:
            return

        try:
            await asyncio.wait_for(
                self._create_callback_task(task),
                timeout=self.timeout,
            )
        except Exception:
            # Suppress errors during processing to ensure we keep going
            pass
        finally:
            self._discard_if_unstarted(task)
            self._untrack_dequeued(task)
            self._queue.task_done()

    def ensure_initialized_and_enqueue(
        self, async_coroutine: Coroutine[object, None, None], on_discard: Callable[[], None] | None = None
    ) -> None:
        """
        Ensure the logging worker is initialized and enqueue the coroutine.
        """
        self.start()
        self.enqueue(async_coroutine, on_discard)

    @property
    def pending_count(self) -> int:
        return (
            (self._queue.qsize() if self._queue is not None else 0)
            + len(self._dequeued_tasks)
            + len(self._pending_enqueues)
        )

    async def stop(self, *, discard_pending: bool = False, timeout: float | None = None) -> None:
        """Stop the logging worker and clean up resources."""
        if discard_pending and self._queue is not None:
            discarded: Final = self._drain_pending(self._queue)
            for task in discarded:
                self._discard(task)
                self._queue.task_done()
            if discarded:
                verbose_logger.warning("LoggingWorker shutdown: %d queued callbacks discarded", len(discarded))
        if self._timeout_summary_task is not None:
            self._timeout_summary_task.cancel()
            self._timeout_summary_task = None
        self._emit_timeout_summary()

        if discard_pending:
            rejected: Final = self._discard_pending_enqueues()
            if rejected:
                verbose_logger.warning("LoggingWorker shutdown: %d overflow callbacks discarded", rejected)

        tasks_to_cancel: Final = (
            *self._running_tasks,
            *self._overflow_tasks,
            *((self._worker_task,) if self._worker_task is not None else ()),
        )
        if not tasks_to_cancel:
            return

        for task in tasks_to_cancel:
            # Propagate cancellation to every pending task.
            task.cancel()

        # Wait for cancellation to settle; ignore errors raised during shutdown.
        done, pending = await asyncio.wait(tasks_to_cancel, timeout=timeout)
        await asyncio.gather(*done, return_exceptions=True)
        if pending:
            verbose_logger.warning("LoggingWorker shutdown: %d tasks still alive after cancellation", len(pending))

        if discard_pending and self._queue is not None:
            for task in self._unstarted_dequeued_tasks():
                self._discard(task)
                self._untrack_dequeued(task)
                self._queue.task_done()
        if self._worker_task is not None and self._worker_task.done():
            self._worker_task = None
        # Drop references to completed tasks so we can restart cleanly.
        self._running_tasks.difference_update(done)

    async def flush(self) -> None:
        """Flush the logging queue.

        Waits until every enqueued task has completed. ``queue.join()`` blocks
        on the queue's unfinished-task counter (decremented by ``task_done()``),
        so it correctly handles items that have been dequeued but whose
        callback hasn't finished yet — ``queue.empty()`` would return True in
        that window and cause us to skip the wait.

        ``start()`` runs first so a queue left behind by a previous event loop
        is carried onto this one and drained here instead of joined forever.
        """
        if self._queue is None:
            return
        self.start()
        await self._queue.join()
        while self._overflow_tasks:
            await asyncio.wait(tuple(self._overflow_tasks))
            await self._queue.join()

    async def clear_queue(self, worker_queue: asyncio.Queue[LoggingTask] | None = None) -> None:
        """
        Clear the queue with a maximum time limit.
        """
        queue: Final = worker_queue if worker_queue is not None else self._queue
        if queue is None:
            return

        start_time: Final = asyncio.get_event_loop().time()

        for _ in range(MAX_ITERATIONS_TO_CLEAR_QUEUE):
            # Check if we've exceeded the maximum time
            if asyncio.get_event_loop().time() - start_time >= MAX_TIME_TO_CLEAR_QUEUE:
                verbose_logger.warning("clear_queue exceeded max_time of %ss, stopping early", MAX_TIME_TO_CLEAR_QUEUE)
                break

            try:
                task = queue.get_nowait()
                # Await the coroutine to properly execute and avoid "never awaited" warnings
                try:
                    await asyncio.wait_for(
                        self._create_callback_task(task),
                        timeout=self.timeout,
                    )
                except Exception:
                    # Suppress errors during cleanup
                    pass
                finally:
                    self._discard_if_unstarted(task)
                    # Clear reference to prevent memory leaks
                    task = None
                queue.task_done()
            except asyncio.QueueEmpty:
                break

    def _safe_log(self, level: str, message: str) -> None:
        """
        Safely log a message during shutdown, suppressing errors if logging is closed.
        """
        # Check if logger has valid handlers before attempting to log
        # During shutdown, handlers may be closed, causing ValueError when writing
        if not hasattr(verbose_logger, "handlers") or not verbose_logger.handlers:
            return

        # Check if any handler has a valid stream
        has_valid_handler = False
        for handler in verbose_logger.handlers:
            try:
                if hasattr(handler, "stream") and handler.stream and not handler.stream.closed:
                    has_valid_handler = True
                    break
                elif not hasattr(handler, "stream"):
                    # Non-stream handlers (like NullHandler) are always valid
                    has_valid_handler = True
                    break
            except (AttributeError, ValueError):
                continue

        if not has_valid_handler:
            return

        try:
            if level == "debug":
                verbose_logger.debug(message)
            elif level == "info":
                verbose_logger.info(message)
            elif level == "warning":
                verbose_logger.warning(message)
            elif level == "error":
                verbose_logger.error(message)
        except (ValueError, OSError, AttributeError):
            # Logging handlers may be closed during shutdown
            # Silently ignore logging errors to prevent breaking shutdown
            pass

    def run_after_exit_flush(self, flush: Callable[[], None]) -> None:
        """Runs ``flush`` at exit once the queued callbacks have run, so a logger batching what they hand
        it sends the last of it. Exit hooks run newest first, so one a logger registers itself runs
        before this worker's."""
        self._after_exit_flush.append(flush)

    def forget_exit_flush(self, flush: Callable[[], None]) -> None:
        """Undoes :meth:`run_after_exit_flush`, for a logger that is replaced or closed."""
        if flush in self._after_exit_flush:
            self._after_exit_flush.remove(flush)

    def _exit(self) -> None:
        try:
            self._flush_on_exit()
        finally:
            for flush in self._after_exit_flush:
                try:
                    flush()
                except Exception as error:  # noqa: BLE001  # one logger's failure must not stop the others' flush
                    self._safe_log("warning", f"[LoggingWorker] atexit: a logger's flush failed: {error!r}")

    def _flush_on_exit(self):
        """
        Flush remaining events synchronously before process exit.
        Called automatically via atexit handler.

        This ensures callbacks queued by async completions are processed
        even when the script exits before the worker loop can handle them.

        Note: All logging in this method is wrapped to handle cases where
        logging handlers are closed during shutdown.
        """
        if self._queue is None:
            self._safe_log("debug", "[LoggingWorker] atexit: No queue initialized")
            return

        self._discard_pending_enqueues()
        unstarted_dequeued: Final = self._unstarted_dequeued_tasks()
        if self._queue.empty() and not unstarted_dequeued:
            self._safe_log("debug", "[LoggingWorker] atexit: Queue is empty")
            return

        queue_size: Final = self._queue.qsize() + len(unstarted_dequeued)
        self._safe_log("info", f"[LoggingWorker] atexit: Flushing {queue_size} remaining events...")

        # Create a new event loop since the original is closed
        loop: Final = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            # Process remaining queue items with time limit
            processed = 0
            start_time: Final = loop.time()

            # logging.raiseExceptions is a process-wide global; scope the
            # suppression to just the drain loop, where shutdown callbacks may
            # log to already-closed handler streams, so other threads keep their
            # logging error reporting for as little of the window as possible.
            previous_raise_exceptions: Final = logging.raiseExceptions
            logging.raiseExceptions = False
            try:
                for pending in unstarted_dequeued:
                    if (
                        processed >= MAX_ITERATIONS_TO_CLEAR_QUEUE
                        or loop.time() - start_time >= MAX_TIME_TO_CLEAR_QUEUE
                    ):
                        break
                    if self._run_coroutine_silently(loop, pending["coroutine"]):
                        processed += 1
                    self._untrack_dequeued(pending)

                while not self._queue.empty() and processed < MAX_ITERATIONS_TO_CLEAR_QUEUE:
                    if loop.time() - start_time >= MAX_TIME_TO_CLEAR_QUEUE:
                        self._safe_log(
                            "warning",
                            f"[LoggingWorker] atexit: Reached time limit ({MAX_TIME_TO_CLEAR_QUEUE}s), stopping flush",
                        )
                        break

                    try:
                        task = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break

                    # Run the coroutine synchronously in new loop
                    # Note: We run the coroutine directly, not via create_task,
                    # since we're in a new event loop context
                    try:
                        if self._run_coroutine_silently(loop, task["coroutine"]):
                            processed += 1
                    finally:
                        # Clear reference to prevent memory leaks
                        task = None
                for leftover in (*self._unstarted_dequeued_tasks(), *self._drain_pending(self._queue)):
                    self._discard(leftover)
            finally:
                logging.raiseExceptions = previous_raise_exceptions

            self._safe_log(
                "info",
                f"[LoggingWorker] atexit: Successfully flushed {processed} events!",
            )

        finally:
            loop.close()


# Global instance for backward compatibility
GLOBAL_LOGGING_WORKER: Final = LoggingWorker()
