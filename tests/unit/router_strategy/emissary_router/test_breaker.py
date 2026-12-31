from typing import Final

from litellm.router_strategy.emissary_router.breaker import (
    EMISSARY_BREAKER_THRESHOLD,
    ConsecutiveFailureBreaker,
)

COOLDOWN: Final = 30.0


def _make_breaker() -> tuple[ConsecutiveFailureBreaker, list[float]]:
    now: Final = [0.0]
    breaker: Final = ConsecutiveFailureBreaker(EMISSARY_BREAKER_THRESHOLD, COOLDOWN, clock=lambda: now[0])
    return breaker, now


def _open(breaker: ConsecutiveFailureBreaker) -> None:
    for _ in range(EMISSARY_BREAKER_THRESHOLD):
        breaker.record_failure()


def test_two_failures_do_not_trip() -> None:
    breaker, _ = _make_breaker()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.allow() is True


def test_success_resets_the_count() -> None:
    breaker, _ = _make_breaker()
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.allow() is True


def test_three_consecutive_failures_open_until_cooldown() -> None:
    breaker, now = _make_breaker()
    _open(breaker)
    assert breaker.allow() is False
    now[0] = 29.9
    assert breaker.allow() is False


def test_one_probe_after_cooldown() -> None:
    breaker, now = _make_breaker()
    _open(breaker)
    now[0] = 30.0
    assert breaker.allow() is True
    assert breaker.allow() is False


def test_probe_success_closes() -> None:
    breaker, now = _make_breaker()
    _open(breaker)
    now[0] = 30.0
    assert breaker.allow() is True
    breaker.record_success()
    assert breaker.allow() is True
    assert breaker.allow() is True


def test_probe_failure_reopens() -> None:
    breaker, now = _make_breaker()
    _open(breaker)
    now[0] = 30.0
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.allow() is False
    now[0] = 59.9
    assert breaker.allow() is False
    now[0] = 60.0
    assert breaker.allow() is True


def test_unrecorded_probe_is_reissued_after_cooldown() -> None:
    breaker, now = _make_breaker()
    _open(breaker)
    now[0] = 30.0
    assert breaker.allow() is True
    now[0] = 59.9
    assert breaker.allow() is False
    now[0] = 60.0
    assert breaker.allow() is True
    assert breaker.allow() is False
