import asyncio
import threading
from decimal import Decimal
from typing import Final

import pytest

from litellm.exceptions import Timeout
from litellm.timeout import timeout

HANG_GUARD_SECONDS: Final = 5.0
SHORTEST_TIMEOUT_SECONDS: Final = 1e-9


async def _never_returns(**_kwargs: object) -> str:
    await asyncio.Event().wait()
    return "never"


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_times_out_at_the_shorter_per_call_timeout(timeout_kwarg: str) -> None:
    decorated: Final = timeout(timeout_duration=600.0)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(
            decorated(model="test-model", **{timeout_kwarg: SHORTEST_TIMEOUT_SECONDS}), timeout=HANG_GUARD_SECONDS
        )

    assert f"longer than {SHORTEST_TIMEOUT_SECONDS} second(s)" in str(raised.value), str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_outlives_the_decorator_timeout_with_a_longer_per_call_timeout(timeout_kwarg: str) -> None:
    @timeout(timeout_duration=0)
    async def finishes_after_the_decorator_timeout(**_kwargs: object) -> str:
        await asyncio.sleep(0)
        return "completed"

    result: Final = await finishes_after_the_decorator_timeout(model="test-model", **{timeout_kwarg: 600.0})

    assert result == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_with_a_none_per_call_timeout_keeps_the_decorator_timeout(timeout_kwarg: str) -> None:
    decorated: Final = timeout(timeout_duration=0)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(decorated(model="test-model", **{timeout_kwarg: None}), timeout=HANG_GUARD_SECONDS)

    assert "longer than 0 second(s)" in str(raised.value), str(raised.value)


@pytest.mark.asyncio
async def test_async_call_prefers_force_timeout_over_request_timeout() -> None:
    decorated: Final = timeout(timeout_duration=600.0)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(
            decorated(model="test-model", force_timeout=SHORTEST_TIMEOUT_SECONDS, request_timeout=600.0),
            timeout=HANG_GUARD_SECONDS,
        )

    assert f"longer than {SHORTEST_TIMEOUT_SECONDS} second(s)" in str(raised.value), str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
@pytest.mark.parametrize("not_a_duration", ["0", False, object(), 10**400, Decimal("sNaN"), 0, -1])
async def test_async_call_ignores_a_per_call_timeout_that_is_not_a_duration(
    timeout_kwarg: str, not_a_duration: object
) -> None:
    @timeout(timeout_duration=600.0)
    async def finishes_after_one_loop_yield(**_kwargs: object) -> str:
        await asyncio.sleep(0)
        return "completed"

    result: Final = await asyncio.wait_for(
        finishes_after_one_loop_yield(model="test-model", **{timeout_kwarg: not_a_duration}),
        timeout=HANG_GUARD_SECONDS,
    )

    assert result == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_honors_a_per_call_timeout_that_converts_to_seconds(timeout_kwarg: str) -> None:
    decorated: Final = timeout(timeout_duration=600.0)(_never_returns)

    with pytest.raises(Timeout):
        await asyncio.wait_for(
            decorated(model="test-model", **{timeout_kwarg: Decimal(str(SHORTEST_TIMEOUT_SECONDS))}),
            timeout=HANG_GUARD_SECONDS,
        )


@pytest.mark.asyncio
async def test_async_call_without_a_model_still_raises_timeout() -> None:
    decorated: Final = timeout(timeout_duration=600.0)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(decorated(request_timeout=SHORTEST_TIMEOUT_SECONDS), timeout=HANG_GUARD_SECONDS)

    assert raised.value.model is None


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_with_a_nan_per_call_timeout_keeps_the_decorator_timeout(timeout_kwarg: str) -> None:
    decorated: Final = timeout(timeout_duration=0)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(
            decorated(model="test-model", **{timeout_kwarg: float("nan")}), timeout=HANG_GUARD_SECONDS
        )

    assert "longer than 0 second(s)" in str(raised.value), str(raised.value)


@pytest.mark.asyncio
async def test_async_call_with_a_none_force_timeout_uses_the_request_timeout() -> None:
    decorated: Final = timeout(timeout_duration=600.0)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(
            decorated(model="test-model", force_timeout=None, request_timeout=SHORTEST_TIMEOUT_SECONDS),
            timeout=HANG_GUARD_SECONDS,
        )

    assert f"longer than {SHORTEST_TIMEOUT_SECONDS} second(s)" in str(raised.value), str(raised.value)


def test_sync_call_cleans_up_loop_thread_when_function_raises() -> None:
    @timeout(timeout_duration=5.0)
    def raises_value_error(**_kwargs: object) -> str:
        raise ValueError("boom")

    threads_before: Final = threading.active_count()
    with pytest.raises(ValueError, match="boom"):
        raises_value_error(model="test-model")

    assert threading.active_count() == threads_before


def test_sync_call_without_a_model_still_raises_timeout() -> None:
    release: Final = threading.Event()

    @timeout(timeout_duration=600.0)
    def waits_for_release(**_kwargs: object) -> str:
        release.wait(timeout=HANG_GUARD_SECONDS)
        return "done"

    try:
        with pytest.raises(Timeout) as raised:
            waits_for_release(request_timeout=SHORTEST_TIMEOUT_SECONDS)
    finally:
        release.set()

    assert raised.value.model is None


@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
def test_sync_call_times_out_at_the_shorter_per_call_timeout(timeout_kwarg: str) -> None:
    release: Final = threading.Event()

    @timeout(timeout_duration=600.0)
    def waits_for_release(**_kwargs: object) -> str:
        release.wait(timeout=HANG_GUARD_SECONDS)
        return "done"

    try:
        with pytest.raises(Timeout) as raised:
            waits_for_release(model="test-model", **{timeout_kwarg: SHORTEST_TIMEOUT_SECONDS})
    finally:
        release.set()

    assert f"longer than {SHORTEST_TIMEOUT_SECONDS} second(s)" in str(raised.value), str(raised.value)


def test_sync_call_prefers_force_timeout_over_request_timeout() -> None:
    release: Final = threading.Event()

    @timeout(timeout_duration=600.0)
    def waits_for_release(**_kwargs: object) -> str:
        release.wait(timeout=HANG_GUARD_SECONDS)
        return "done"

    try:
        with pytest.raises(Timeout) as raised:
            waits_for_release(model="test-model", force_timeout=SHORTEST_TIMEOUT_SECONDS, request_timeout=600.0)
    finally:
        release.set()

    assert f"longer than {SHORTEST_TIMEOUT_SECONDS} second(s)" in str(raised.value), str(raised.value)


@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
@pytest.mark.parametrize("not_a_duration", ["0", False, object(), 10**400, Decimal("sNaN"), 0, -1])
def test_sync_call_ignores_a_per_call_timeout_that_is_not_a_duration(
    timeout_kwarg: str, not_a_duration: object
) -> None:
    @timeout(timeout_duration=600.0)
    def returns_immediately(**_kwargs: object) -> str:
        return "completed"

    result: Final = returns_immediately(model="test-model", **{timeout_kwarg: not_a_duration})

    assert result == "completed"


@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
def test_sync_call_honors_a_per_call_timeout_that_converts_to_seconds(timeout_kwarg: str) -> None:
    release: Final = threading.Event()

    @timeout(timeout_duration=600.0)
    def waits_for_release(**_kwargs: object) -> str:
        release.wait(timeout=HANG_GUARD_SECONDS)
        return "done"

    try:
        with pytest.raises(Timeout):
            waits_for_release(model="test-model", **{timeout_kwarg: Decimal(str(SHORTEST_TIMEOUT_SECONDS))})
    finally:
        release.set()


def test_sync_call_with_a_none_force_timeout_uses_the_request_timeout() -> None:
    release: Final = threading.Event()

    @timeout(timeout_duration=600.0)
    def waits_for_release(**_kwargs: object) -> str:
        release.wait(timeout=HANG_GUARD_SECONDS)
        return "done"

    try:
        with pytest.raises(Timeout) as raised:
            waits_for_release(model="test-model", force_timeout=None, request_timeout=SHORTEST_TIMEOUT_SECONDS)
    finally:
        release.set()

    assert f"longer than {SHORTEST_TIMEOUT_SECONDS} second(s)" in str(raised.value), str(raised.value)
