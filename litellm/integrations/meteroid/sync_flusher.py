"""Sends the events of synchronous SDK calls from a background thread, so a call never waits on Meteroid."""

import threading
from collections import deque
from collections.abc import Callable, Sequence
from typing import Final, TypeAlias

from litellm._logging import verbose_logger
from litellm.types.integrations.meteroid import MeteroidEvent, MeteroidIngestFailure

Send: TypeAlias = Callable[[Sequence[MeteroidEvent]], MeteroidIngestFailure | None]


class SyncFlusher:
    def __init__(self, send: Send, batch_size: int, flush_interval: float, max_queue_size: int) -> None:
        self.send: Final = send
        self.batch_size: Final = batch_size
        self.flush_interval: Final = flush_interval
        self.max_queue_size: Final = max_queue_size
        self.pending: Final[deque[MeteroidEvent]] = deque()  # mutable-ok: shared with the thread, under self.wake
        self.wake: Final = threading.Condition()
        self._stopped: bool = False
        self._thread: threading.Thread | None = None

    def put(self, events: Sequence[MeteroidEvent]) -> None:
        with self.wake:
            self.pending.extend(events)
            self._drop_overflow()
            if len(self.pending) >= self.batch_size:
                self.wake.notify()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="meteroid-sync-flush", daemon=True)
                self._thread.start()

    def _drop_overflow(self) -> None:
        overflow: Final = len(self.pending) - self.max_queue_size
        if overflow <= 0:
            return
        for _ in range(overflow):
            self.pending.popleft()
        verbose_logger.warning("Meteroid: queue over %s events, dropped the oldest unsent", self.max_queue_size)

    def _take(self) -> tuple[MeteroidEvent, ...]:
        with self.wake:
            self.wake.wait_for(lambda: self._stopped or len(self.pending) >= self.batch_size, self.flush_interval)
            if self._stopped:
                return ()
            return tuple(self.pending.popleft() for _ in range(min(self.batch_size, len(self.pending))))

    def _run(self) -> None:
        while not self._stopped:
            batch = self._take()
            if batch and not self._sent(batch):
                self._back_off()

    def _back_off(self) -> None:
        with self.wake:
            if not self._stopped:
                self.wake.wait(self.flush_interval)

    def _sent(self, batch: tuple[MeteroidEvent, ...]) -> bool:
        """False when Meteroid could not take the batch now, which then goes back first in line."""
        failure: Final = self.send(batch)
        if failure is None:
            return True
        if not failure.retryable:
            verbose_logger.error("Meteroid: dropping %s events, %s", len(batch), failure.detail)
            return True
        verbose_logger.warning("Meteroid: %s, %s events kept for the next flush", failure.detail, len(batch))
        with self.wake:
            self.pending.extendleft(reversed(batch))
            self._drop_overflow()
        return False

    def drain(self) -> None:
        """Stops the thread, then sends what is left, as the process exits."""
        with self.wake:
            self._stopped = True
            self.wake.notify_all()
        if self._thread is not None:
            self._thread.join()
        with self.wake:
            left: Final = tuple(self.pending)
            self.pending.clear()
        for start in range(0, len(left), self.batch_size):
            failure = self.send(left[start : start + self.batch_size])
            if failure is not None:
                verbose_logger.error("Meteroid: %s events lost at exit, %s", len(left) - start, failure.detail)
                return
