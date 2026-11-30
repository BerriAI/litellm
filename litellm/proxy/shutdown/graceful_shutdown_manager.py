"""
Application-level graceful shutdown coordination for the LiteLLM proxy.

Kubernetes terminates a pod by sending ``SIGTERM`` and, after
``terminationGracePeriodSeconds``, ``SIGKILL``. On ``SIGTERM`` uvicorn stops
accepting connections and waits up to ``GRACEFUL_SHUTDOWN_TIMEOUT`` for open
ones, cancelling whatever is still running, before the lifespan teardown that
runs this drain. The lifespan registers a SIGTERM wrapper before serving
requests so callback draining can subtract the preceding connection drain.

A fixed ``preStop`` sleep can not solve this: it has to be sized for the
*worst-case* request, so it either wastes time on every routine shutdown or is
too short for a long-running request. This manager instead drains based on the
*actual* in-flight request counter (already tracked by
``InFlightRequestsMiddleware``), so a pod terminates as soon as its real
in-flight work is done — and never waits longer than ``GRACEFUL_SHUTDOWN_TIMEOUT``.

During the drain each HTTP/1.x response that starts carries ``Connection: close``,
so clients open their next connection to another pod. With
``GRACEFUL_SHUTDOWN_MIN_SECONDS`` set, the ``/health/drain`` wait also holds that
long after the drain starts and after the last response sent without that header
ended. The lifespan teardown's wait at ``SIGTERM`` does not hold it, because
uvicorn starts that teardown only after it closed every connection.

The state is process-scoped (class-level), matching the per-uvicorn-worker
granularity of ``InFlightRequestsMiddleware``.
"""

import asyncio
import math
import os
import signal
import threading
import time
from collections.abc import Awaitable, Callable, Generator, Iterable
from contextlib import contextmanager
from functools import cached_property
from types import FrameType
from typing import Final

from fastapi import FastAPI
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from litellm._logging import verbose_proxy_logger
from litellm.proxy.middleware.in_flight_requests_middleware import (
    get_in_flight_requests,
)

# Keep below terminationGracePeriodSeconds so the process exits before SIGKILL.
DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT: Final = 30.0
_DRAIN_POLL_INTERVAL: Final = 0.1
_DRAIN_LOG_INTERVAL: Final = 5.0
_CONNECTION: Final = b"connection"
_CONNECTION_CLOSE: Final = (_CONNECTION, b"close")
_HTTP1_VERSIONS: Final = frozenset(("1.0", "1.1"))


def _parse_float(raw: str) -> float | None:
    try:
        return float(raw)
    except ValueError:
        return None


class GracefulShutdownManager:
    """
    Process-scoped singleton that tracks whether the worker is draining and
    blocks until in-flight requests reach zero (or a timeout elapses).
    """

    _is_shutting_down: bool = False
    _shutdown_started_at: float | None = None
    _drain_performed: bool = False
    _sigterm_handler: Callable[[int, FrameType | None], None] | None = None
    _open_kept_alive_responses: int = 0
    _last_kept_alive_response_ended_at: float | None = None

    @classmethod
    def is_shutting_down(cls) -> bool:
        """Whether this worker has begun graceful shutdown."""
        return cls._is_shutting_down

    @classmethod
    def get_timeout(cls) -> float:
        """
        Read GRACEFUL_SHUTDOWN_TIMEOUT (seconds) from the environment on each
        call so deployments can tune it without code changes. Falls back to the
        default on an unset or malformed value.
        """
        raw: Final = os.getenv("GRACEFUL_SHUTDOWN_TIMEOUT")
        if raw is None:
            return DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT
        value: Final = _parse_float(raw)
        if value is not None:
            return value
        verbose_proxy_logger.warning(
            "GRACEFUL_SHUTDOWN_TIMEOUT=%r is not a number; using default %ss",
            raw,
            DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT,
        )
        return DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT

    @classmethod
    def get_min_seconds(cls) -> float:
        """
        Read GRACEFUL_SHUTDOWN_MIN_SECONDS (seconds) from the environment on each
        call. Unset means no minimum; a value that is not a finite number >= 0 is
        logged and treated as 0.
        """
        raw: Final = os.getenv("GRACEFUL_SHUTDOWN_MIN_SECONDS")
        if raw is None:
            return 0.0
        value: Final = _parse_float(raw)
        if value is not None and math.isfinite(value) and value >= 0:
            return value
        verbose_proxy_logger.warning(
            "GRACEFUL_SHUTDOWN_MIN_SECONDS=%r is not a finite number >= 0; using 0s",
            raw,
        )
        return 0.0

    @classmethod
    def open_kept_alive_responses(cls) -> int:
        """HTTP responses sent without ``Connection: close`` that have not ended yet."""
        return cls._open_kept_alive_responses

    @classmethod
    def last_kept_alive_response_ended_at(cls) -> float | None:
        """Clock reading at which the last response sent without ``Connection: close`` ended."""
        return cls._last_kept_alive_response_ended_at

    @classmethod
    def kept_alive_response_started(cls) -> None:
        cls._open_kept_alive_responses += 1

    @classmethod
    def kept_alive_response_ended(cls, ended_at: float) -> None:
        cls._open_kept_alive_responses -= 1
        cls._last_kept_alive_response_ended_at = ended_at

    @classmethod
    def start_shutdown(cls, clock: Callable[[], float] = time.monotonic) -> None:
        """
        Mark the worker as draining. Idempotent — repeated calls (e.g. SIGTERM
        followed by a preStop hit on /health/drain) do not reset the clock.
        """
        if cls._is_shutting_down:
            return
        cls._is_shutting_down = True
        cls._shutdown_started_at = clock()
        verbose_proxy_logger.info(
            "graceful_shutdown_started in_flight_requests=%s",
            get_in_flight_requests(),
        )

    @classmethod
    def remaining(cls, cap: float | None = None, *, clock: Callable[[], float] = time.monotonic) -> float:
        elapsed: Final = 0.0 if cls._shutdown_started_at is None else clock() - cls._shutdown_started_at
        remaining: Final = max(0.0, cls.get_timeout() - elapsed)
        return remaining if cap is None else min(max(0.0, cap), remaining)

    @classmethod
    @contextmanager
    def capture_sigterm(cls, clock: Callable[[], float] = time.monotonic) -> Generator[None, None, None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous: Final = signal.getsignal(signal.SIGTERM)
        if not callable(previous) or previous is cls._sigterm_handler:
            yield
            return

        def handle_sigterm(signum: int, frame: FrameType | None) -> None:
            cls.start_shutdown(clock)
            previous(signum, frame)

        cls._sigterm_handler = handle_sigterm
        signal.signal(signal.SIGTERM, handle_sigterm)
        try:
            yield
        finally:
            if signal.getsignal(signal.SIGTERM) is handle_sigterm:
                signal.signal(signal.SIGTERM, previous)
            cls._sigterm_handler = None

    @classmethod
    async def wait_for_drain(
        cls,
        timeout: float | None = None,
        exclude_self: bool = False,
        count_fn: Callable[[], int] | None = None,
        poll_interval: float = _DRAIN_POLL_INTERVAL,
        log_interval: float = _DRAIN_LOG_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
        *,
        min_seconds: float = 0.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> int:
        """
        Poll the in-flight request counter until it reaches the drain target and
        ``min_seconds`` no longer holds the drain, or until ``timeout`` seconds
        elapse.

        Args:
            timeout: Max seconds to wait. Defaults to the remaining shutdown budget.
            exclude_self: When the caller is itself an in-flight HTTP request
                (the /health/drain endpoint), set this so the caller's own
                request is not counted as outstanding work.
            count_fn: Source of the current in-flight count. Defaults to the
                live ``InFlightRequestsMiddleware`` counter; injectable for tests.
            poll_interval: Seconds between counter polls.
            log_interval: Minimum seconds between ``drain_waiting`` log lines.
            min_seconds: Hold the drain until this many seconds passed since the
                shutdown started and since the last kept-alive response ended,
                with none still open; the /health/drain endpoint passes
                ``get_min_seconds()``.
            clock: Monotonic clock shared with the shutdown timestamp.
            sleep: Waits between polls; injectable for tests.

        Returns:
            Number of requests that drained while waiting (>= 0).
        """
        # A preStop /health/drain hook and the lifespan SIGTERM handler both
        # drain; once one has run, the other must not wait again, otherwise the
        # effective window is 2x the timeout and terminationGracePeriodSeconds
        # has to be doubled to avoid a mid-drain SIGKILL.
        if cls._drain_performed:
            return 0
        cls._drain_performed = True

        if timeout is None:
            timeout = cls.remaining(clock=clock)
        if count_fn is None:
            count_fn = get_in_flight_requests

        # The /health/drain HTTP request flows through InFlightRequestsMiddleware
        # and so counts itself; treat <=1 as "drained" in that case.
        target: Final = 1 if exclude_self else 0

        start: Final = clock()
        initial: Final = count_fn()
        last_log = start

        if timeout <= 0:
            return max(0, initial - target)

        drain_start: Final = start if cls._shutdown_started_at is None else cls._shutdown_started_at

        while True:
            current = count_fn()
            now = clock()
            if current <= target and not cls._held_by_minimum(min_seconds, drain_start, now):
                drained = max(0, initial - current)
                verbose_proxy_logger.info(
                    "graceful_shutdown_complete drained_requests=%s elapsed_s=%.2f",
                    drained,
                    now - start,
                )
                return drained

            elapsed = now - start
            if elapsed >= timeout:
                verbose_proxy_logger.warning(
                    "graceful_shutdown_timeout in_flight_requests=%s elapsed_s=%.2f "
                    "timeout_s=%s — proceeding with teardown",
                    current,
                    elapsed,
                    timeout,
                )
                return max(0, initial - current)

            if now - last_log >= log_interval:
                verbose_proxy_logger.info(
                    "drain_waiting in_flight_requests=%s elapsed_s=%.2f",
                    current,
                    elapsed,
                )
                last_log = now

            await sleep(poll_interval)

    @classmethod
    def _held_by_minimum(cls, min_seconds: float, drain_start: float, now: float) -> bool:
        if min_seconds == 0:
            return False
        last_end: Final = cls._last_kept_alive_response_ended_at
        return (
            now - drain_start < min_seconds
            or cls._open_kept_alive_responses > 0
            or (last_end is not None and now - last_end < min_seconds)
        )

    @classmethod
    def reset(cls) -> None:
        """Reset state. Intended for use in tests."""
        cls._is_shutting_down = False
        cls._shutdown_started_at = None
        cls._drain_performed = False
        cls._open_kept_alive_responses = 0
        cls._last_kept_alive_response_ended_at = None


def _closes_connection(headers: Iterable[tuple[bytes, bytes]]) -> bool:
    return any((name.lower(), value.strip().lower()) == _CONNECTION_CLOSE for name, value in headers)


def _with_connection_close(message: Message) -> Message:
    headers: Final[Iterable[tuple[bytes, bytes]]] = message.get("headers", ())
    return {
        **message,
        "headers": [*(header for header in headers if header[0].lower() != _CONNECTION), _CONNECTION_CLOSE],
    }


class _DrainAwareSend:
    def __init__(self, send: Send, http1: bool, clock: Callable[[], float]) -> None:
        self._send = send
        self._http1 = http1
        self._clock = clock
        self._kept_alive_open = False

    async def __call__(self, message: Message) -> None:
        if message["type"] == "http.response.start":
            await self._start(message)
            return
        await self._send(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            self.end()

    async def _start(self, message: Message) -> None:
        if self._http1 and GracefulShutdownManager.is_shutting_down():
            await self._send(_with_connection_close(message))
            return
        headers: Final[Iterable[tuple[bytes, bytes]]] = message.get("headers", ())
        if not _closes_connection(headers):
            self._kept_alive_open = True
            GracefulShutdownManager.kept_alive_response_started()
        await self._send(message)

    def end(self) -> None:
        if not self._kept_alive_open:
            return
        self._kept_alive_open = False
        GracefulShutdownManager.kept_alive_response_ended(self._clock())


class DrainConnectionCloseMiddleware:
    """
    ASGI middleware that adds ``Connection: close`` to each HTTP/1.x response
    that starts during the drain, and tracks how long the responses sent
    without that header stay open.
    """

    def __init__(self, app: ASGIApp, clock: Callable[[], float] = time.monotonic) -> None:
        self.app = app
        self._clock = clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response_send: Final = _DrainAwareSend(send, scope.get("http_version", "1.1") in _HTTP1_VERSIONS, self._clock)
        try:
            await self.app(scope, receive, response_send)
        finally:
            response_send.end()


class DrainingFastAPI(FastAPI):
    """
    Runs DrainConnectionCloseMiddleware outside every middleware layer, so the
    500 that ServerErrorMiddleware sends gets the header too.
    """

    @cached_property
    def _drain_connection_close(self) -> DrainConnectionCloseMiddleware:
        return DrainConnectionCloseMiddleware(super().__call__)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._drain_connection_close(scope, receive, send)
