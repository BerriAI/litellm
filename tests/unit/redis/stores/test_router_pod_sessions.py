import pytest
from typing import Final

from litellm.constants import KUBERNETES_POD_ATTEMPT_TTL_SECONDS, KUBERNETES_POD_SESSION_TTL_SECONDS
from litellm.redis.stores.router_pod_sessions import PodReservation, RouterPodSessionStore, _LOCAL_PIN_LIMIT


class _Clock:
    def __init__(self) -> None:
        self._now = 1.0

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def _reserve(
    store: RouterPodSessionStore,
    session: str | None,
    pods: tuple[str, ...],
    retry: int,
    attempt: str,
    *,
    pool: str = "pool",
    cooled: frozenset[str] = frozenset(),
    failed_ip: str | None = None,
) -> PodReservation:
    result: Final = store.reserve(pool, session, pods, retry, attempt, cooled=cooled, failed_ip=failed_ip)
    assert isinstance(result, PodReservation), result
    return result


def test_pod_pins_slide_and_follow_each_retry_to_the_next_pod() -> None:
    clock: Final = _Clock()
    store: Final = RouterPodSessionStore(clock)
    pods: Final = ("a", "b", "c")
    assert _reserve(store, "session", pods, 0, "first").ip == "a"
    clock.advance(KUBERNETES_POD_SESSION_TTL_SECONDS / 2)
    assert _reserve(store, "session", pods, 1, "retry").ip == "b"
    clock.advance(KUBERNETES_POD_SESSION_TTL_SECONDS / 2 + 1)
    assert _reserve(store, "session", pods, 0, "followup").ip == "b"
    assert _reserve(store, "session", pods, 1, "first retry").ip == "c"
    assert _reserve(store, "session", pods, 2, "second retry").ip == "a"
    assert _reserve(store, "session", pods, 0, "next").ip == "a"


def test_overlapping_calls_that_failed_on_the_pinned_pod_all_retry_on_the_pod_the_first_retry_moved_to() -> None:
    store: Final = RouterPodSessionStore(_Clock())
    pods: Final = ("a", "b")
    first_attempts: Final = tuple(_reserve(store, "session", pods, 0, f"first-{call}").ip for call in range(3))
    retries: Final = tuple(_reserve(store, "session", pods, 1, f"retry-{call}", failed_ip="a").ip for call in range(3))
    assert (first_attempts, retries) == (("a", "a", "a"), ("b", "b", "b"))
    assert _reserve(store, "session", pods, 2, "second retry", failed_ip="b").ip == "a"


def test_a_retry_after_the_pinned_pod_left_the_candidates_lands_on_the_new_pin() -> None:
    store: Final = RouterPodSessionStore(_Clock())
    assert _reserve(store, "session", ("a", "b", "c"), 0, "first").ip == "a"
    retry: Final = _reserve(store, "session", ("b", "c"), 1, "retry")
    assert _reserve(store, "session", ("b", "c"), 0, "next").ip == retry.ip


def test_a_retry_whose_pinned_pod_cooled_tries_the_untried_pod_even_when_it_is_the_busiest() -> None:
    store: Final = RouterPodSessionStore(_Clock())
    ranked: Final = ("a", "b", "c")
    for busy in range(3):
        assert _reserve(store, f"busy-{busy}", ("c",), 0, f"busy-{busy}").ip == "c"
    cooled_before_each_attempt: Final = (frozenset[str](), frozenset[str](), frozenset({"b"}))

    tried: Final = [
        _reserve(store, "session", ranked, retry, f"retry-{retry}", cooled=cooled).ip
        for retry, cooled in enumerate(cooled_before_each_attempt)
    ]

    assert tried == ["a", "b", "c"]


@pytest.mark.parametrize("pinned", ["a", "b", "c"])
@pytest.mark.parametrize(
    "cools", ["first", "second"], ids=["first failure cools its pod", "second failure cools its pod"]
)
def test_a_pinned_sessions_retries_try_all_three_pods_wherever_the_pin_sits(pinned: str, cools: str) -> None:
    store: Final = RouterPodSessionStore(_Clock())
    ranked: Final = ("a", "b", "c")
    for busy, pod in enumerate(pod for pod in ranked if pod != pinned):
        assert _reserve(store, f"busy-{busy}", (pod,), 0, f"busy-{busy}").ip == pod
    assert _reserve(store, "session", ranked, 0, "earlier request").ip == pinned

    first: Final = _reserve(store, "session", ranked, 0, "attempt").ip
    cooled_after_first: Final = frozenset({first}) if cools == "first" else frozenset[str]()
    second: Final = _reserve(store, "session", ranked, 1, "retry-1", cooled=cooled_after_first).ip
    cooled_after_second: Final = cooled_after_first if cools == "first" else frozenset({second})
    third: Final = _reserve(store, "session", ranked, 2, "retry-2", cooled=cooled_after_second).ip

    assert (first, sorted((first, second, third))) == (pinned, ["a", "b", "c"])


def test_abandoned_attempt_expires_even_if_the_pod_remains_busy() -> None:
    clock: Final = _Clock()
    store: Final = RouterPodSessionStore(clock)
    pods: Final = ("a", "b")
    crashed: Final = _reserve(store, None, ("a",), 0, "crashed")
    assert _reserve(store, "new", pods, 0, "other").ip == "b"
    clock.advance(KUBERNETES_POD_ATTEMPT_TTL_SECONDS - 1)
    still_running: Final = _reserve(store, None, ("b",), 0, "still-running")
    clock.advance(2)
    assert _reserve(store, "after-expiry", pods, 0, "after-expiry").ip == "a"
    _ = store.release(crashed)
    assert _reserve(store, "after-late-release", tuple(reversed(pods)), 0, "after-late-release").ip == "b"
    _ = store.release(still_running)


def test_local_placement_ignores_expired_candidate_leases_behind_unrelated_leases() -> None:
    clock: Final = _Clock()
    store: Final = RouterPodSessionStore(clock)
    _ = _reserve(store, None, ("removed",), 0, "unrelated")
    _ = _reserve(store, None, ("a",), 0, "crashed-one")
    _ = _reserve(store, None, ("a",), 0, "crashed-two")
    clock.advance(KUBERNETES_POD_ATTEMPT_TTL_SECONDS)
    assert _reserve(store, "new", ("a", "b"), 0, "arriving").ip == "a"


@pytest.mark.parametrize(
    "cooled_before_each_attempt",
    [
        (frozenset[str](), frozenset[str](), frozenset[str](), frozenset[str]()),
        (frozenset[str](), frozenset[str](), frozenset({"b"}), frozenset({"b"})),
        (frozenset[str](), frozenset({"a"}), frozenset({"a"}), frozenset({"a"})),
    ],
    ids=["no pod cools", "the second pod cools after failing", "the first pod cools after failing"],
)
def test_full_local_store_retries_reach_every_live_pod_for_an_unpinned_session(
    cooled_before_each_attempt: tuple[frozenset[str], ...],
) -> None:
    store: Final = RouterPodSessionStore(_Clock())
    for index in range(_LOCAL_PIN_LIMIT):
        assert store.release(_reserve(store, str(index), ("a",), 0, "fill")) is None

    tried: Final = [
        _reserve(
            store,
            "overflow",
            ("a", "b", "c"),
            retry,
            f"retry-{retry}",
            pool="other",
            cooled=cooled,
        ).ip
        for retry, cooled in enumerate(cooled_before_each_attempt)
    ]

    assert tried[:3] == ["a", "b", "c"]


def test_full_local_store_routes_overflow_without_evicting_or_pinning_it() -> None:
    clock: Final = _Clock()
    store: Final = RouterPodSessionStore(clock)
    for index in range(_LOCAL_PIN_LIMIT):
        assert store.release(_reserve(store, str(index), ("a",), 0, "fill")) is None

    busy: Final = _reserve(store, None, ("a",), 0, "busy", pool="other")
    overflow: Final = _reserve(store, "overflow", ("a", "b"), 0, "overflow", pool="other")
    assert overflow.ip == "a"
    assert store.release(busy) is None
    assert store.release(overflow) is None

    clock.advance(KUBERNETES_POD_SESSION_TTL_SECONDS / 2)
    refreshed: Final = _reserve(store, "0", ("b", "a"), 0, "refresh")
    assert refreshed.ip == "a"
    assert store.release(refreshed) is None
    retry: Final = _reserve(store, "overflow", ("a", "b"), 1, "retry", pool="other")
    assert retry.ip == "b"
    assert store.release(retry) is None
    reconsidered: Final = _reserve(store, "overflow", ("a", "b"), 0, "reconsidered", pool="other")
    assert reconsidered.ip == "a"
    assert store.release(reconsidered) is None
    assert len(store._pins) == _LOCAL_PIN_LIMIT

    clock.advance(KUBERNETES_POD_SESSION_TTL_SECONDS / 2)
    assert _reserve(store, "0", ("b", "a"), 0, "retained").ip == "a"

    busy_after_expiry: Final = _reserve(store, None, ("a",), 0, "busy-after-expiry", pool="other")
    admitted: Final = _reserve(store, "overflow", ("a", "b"), 0, "admitted", pool="other")
    assert admitted.ip == "b"
    assert store.release(busy_after_expiry) is None
    assert store.release(admitted) is None
    assert _reserve(store, "overflow", ("a", "b"), 0, "now-pinned", pool="other").ip == "b"


def test_local_reservation_prunes_multiple_expired_pins_without_evicting_live_pins() -> None:
    clock: Final = _Clock()
    store: Final = RouterPodSessionStore(clock)
    for session in ("old-a", "old-b", "old-c"):
        _ = _reserve(store, session, ("a",), 0, session)
    clock.advance(KUBERNETES_POD_SESSION_TTL_SECONDS / 2)
    _ = _reserve(store, "live", ("a",), 0, "live")

    clock.advance(KUBERNETES_POD_SESSION_TTL_SECONDS / 2)
    _ = _reserve(store, None, ("b",), 0, "prune")
    assert len(store._pins) == 1
    assert _reserve(store, "live", ("b", "a"), 0, "reuse").ip == "a"
