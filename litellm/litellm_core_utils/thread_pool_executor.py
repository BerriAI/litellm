import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Final, ParamSpec, TypeVar

from litellm._logging import verbose_logger
from litellm.constants import (
    LOGGING_EXECUTOR_DROPPED_TASK_LOG_INTERVAL_SECONDS,
    LOGGING_EXECUTOR_MAX_PENDING_TASKS,
    LOGGING_EXECUTOR_MAX_THREADS,
)

MAX_THREADS: Final = LOGGING_EXECUTOR_MAX_THREADS

_P = ParamSpec("_P")
_T = TypeVar("_T")


class _RateLimitedCount:
    def __init__(self, interval_seconds: float) -> None:
        self._interval_seconds: Final = interval_seconds
        self._lock: Final = threading.Lock()
        self._since_last_report = 0
        self._last_report_time = 0.0

    def add_one(self) -> int | None:
        """Count one event and return the count since the last report, or None while within the interval."""
        with self._lock:
            self._since_last_report += 1
            now: Final = time.monotonic()
            if now - self._last_report_time < self._interval_seconds:
                return None
            count: Final = self._since_last_report
            self._since_last_report = 0
            self._last_report_time = now
            return count


class BoundedLoggingThreadPoolExecutor(ThreadPoolExecutor):
    """ThreadPoolExecutor with a cap on queued-plus-running tasks.

    The default ThreadPoolExecutor work queue is unbounded, and every queued
    logging task pins its request/response payload in memory, so a sustained
    burst of sync callbacks slower than request arrival grows memory without
    bound. Logging is best-effort: once the cap is reached, new submissions
    are dropped with a rate-limited warning instead of queueing forever.
    A submission the executor refuses once it or the interpreter is shutting
    down is dropped too, with its own rate-limited warning, so logging never
    fails the call it logs. When a new logging thread cannot start, the task
    is already queued, so a running logging thread still picks it up.
    """

    def __init__(
        self,
        max_workers: int,
        max_pending_tasks: int,
        drop_log_interval_seconds: float = LOGGING_EXECUTOR_DROPPED_TASK_LOG_INTERVAL_SECONDS,
        logger: logging.Logger = verbose_logger,
    ) -> None:
        super().__init__(max_workers=max_workers, thread_name_prefix="litellm-logging")
        self._max_pending_tasks: Final = max_pending_tasks
        self._logger: Final = logger
        self._pending_slots: Final = threading.Semaphore(max_pending_tasks)
        self._backlog_drops: Final = _RateLimitedCount(drop_log_interval_seconds)
        self._shutdown_refusals: Final = _RateLimitedCount(drop_log_interval_seconds)

    def submit(self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> Future[_T]:
        if not self._pending_slots.acquire(blocking=False):
            self._record_drop()
            dropped_future: Final[Future[_T]] = Future()
            dropped_future.cancel()
            return dropped_future
        try:
            future: Final = super().submit(fn, *args, **kwargs)
        except RuntimeError:
            self._pending_slots.release()
            if self._shutdown or not threading.main_thread().is_alive():
                self._record_shutdown_refusal()
            refused_future: Final[Future[_T]] = Future()
            refused_future.cancel()
            return refused_future
        except BaseException:
            self._pending_slots.release()
            raise
        future.add_done_callback(lambda _: self._pending_slots.release())
        return future

    def _record_drop(self) -> None:
        dropped_count: Final = self._backlog_drops.add_one()
        if dropped_count is None:
            return
        self._logger.warning(
            "litellm logging executor backlog is full (max_pending_tasks=%s); dropped %s logging task(s) "
            "since the last warning. Set LOGGING_EXECUTOR_MAX_PENDING_TASKS to raise the cap.",
            self._max_pending_tasks,
            dropped_count,
        )

    def _record_shutdown_refusal(self) -> None:
        refused_count: Final = self._shutdown_refusals.add_one()
        if refused_count is None:
            return
        self._logger.warning(
            "litellm logging executor refused %s logging task(s) since the last warning because it or the "
            "interpreter is shutting down. The calls still returned, but those logging callbacks did not run.",
            refused_count,
        )


executor: Final = BoundedLoggingThreadPoolExecutor(
    max_workers=MAX_THREADS,
    max_pending_tasks=LOGGING_EXECUTOR_MAX_PENDING_TASKS,
)
