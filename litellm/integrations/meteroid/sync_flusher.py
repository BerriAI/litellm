"""Sends the usage of synchronous SDK calls from a background thread, so a call never waits on Meteroid."""

import threading
from collections import deque
from collections.abc import Callable, Sequence
from itertools import accumulate, islice
from typing import Final, TypeAlias

from litellm._logging import verbose_logger
from litellm.integrations.meteroid.client import IngestOutage, ingest_batches
from litellm.types.integrations.meteroid import IngestBatch, MeteroidIngestFailure, QueuedCall

Send: TypeAlias = Callable[[IngestBatch], MeteroidIngestFailure | None]


class SyncFlusher:
    def __init__(self, send: Send, batch_size: int, flush_interval: float, max_queue_size: int) -> None:
        self.send: Final = send
        self.batch_size: Final = batch_size
        self.flush_interval: Final = flush_interval
        self.max_queue_size: Final = max_queue_size
        self.pending: Final[deque[QueuedCall]] = deque()  # mutable-ok: shared with the thread, under self.wake
        self.wake: Final = threading.Condition()
        self.outage: Final = IngestOutage()
        self._stopped: bool = False
        self._thread: threading.Thread | None = None

    def put(self, calls: Sequence[QueuedCall]) -> None:
        with self.wake:
            self.pending.extend(calls)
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
        verbose_logger.warning("Meteroid: queue over %s calls, dropped the oldest unsent", self.max_queue_size)

    def _take(self) -> tuple[QueuedCall, ...]:
        """The next request's calls: from the head of the line, logged with the same sources."""
        with self.wake:
            self.wake.wait_for(lambda: self._stopped or len(self.pending) >= self.batch_size, self.flush_interval)
            if self._stopped or not self.pending:
                return ()
            head: Final = self.pending[0].customer_sources
            ahead: Final = tuple(islice(self.pending, self.batch_size))
            count: Final = next(
                (index for index, call in enumerate(ahead) if call.customer_sources != head), len(ahead)
            )
            return tuple(self.pending.popleft() for _ in range(count))

    def _run(self) -> None:
        while not self._stopped:
            batch = self._take()
            if batch and not self._sent(batch):
                self._back_off()

    def _back_off(self) -> None:
        with self.wake:
            if not self._stopped:
                self.wake.wait(self.flush_interval)

    def _sent(self, batch: tuple[QueuedCall, ...]) -> bool:
        """False when Meteroid could not take the batch now, which then goes back first in line."""
        failure: Final = self.send(next(ingest_batches(batch, len(batch))))
        if failure is None:
            self.outage.clear()
            return True
        if not failure.retryable:
            verbose_logger.error("Meteroid: dropping %s calls, %s", len(batch), failure.detail)
            return True
        with self.wake:
            self.pending.extendleft(reversed(batch))
            self._drop_overflow()
            waiting: Final = len(self.pending)
        self.outage.report(failure, waiting)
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
        batches: Final = tuple(ingest_batches(left, self.batch_size))
        for batch, start in zip(batches, accumulate((len(batch.calls) for batch in batches), initial=0)):
            failure = self.send(batch)
            if failure is not None:
                verbose_logger.error("Meteroid: %s calls lost at exit, %s", len(left) - start, failure.detail)
                return
