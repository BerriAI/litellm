import time
from collections.abc import Callable
from threading import Lock
from typing import Final

EMISSARY_BREAKER_THRESHOLD: Final = 3


class ConsecutiveFailureBreaker:
    """Process-local breaker that opens after `threshold` consecutive failures.

    After the cooldown exactly one caller is admitted as the recovery probe; the lock makes
    that transition atomic when several request tasks arrive together.
    """

    CLOSED: Final = "closed"
    OPEN: Final = "open"
    HALF_OPEN: Final = "half_open"

    def __init__(self, threshold: int, cooldown_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._threshold = threshold
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._state = self.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._lock = Lock()

    def allow(self) -> bool:
        with self._lock:
            if self._state == self.CLOSED:
                return True
            now: Final = self._clock()
            if now - self._opened_at >= self._cooldown_seconds:
                self._state = self.HALF_OPEN
                self._opened_at = now
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            if self._state == self.OPEN:
                return
            self._state = self.CLOSED
            self._failures = 0

    def record_failure(self) -> None:
        with self._lock:
            if self._state == self.OPEN:
                return
            self._failures += 1
            if self._state == self.HALF_OPEN or self._failures >= self._threshold:
                self._state = self.OPEN
                self._opened_at = self._clock()
