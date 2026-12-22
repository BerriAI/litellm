import asyncio
from typing import Final

import pytest

from litellm.exceptions import Timeout
from litellm.timeout import timeout

HANG_GUARD_SECONDS: Final = 5.0


async def _never_returns(**_kwargs: object) -> str:
    await asyncio.Event().wait()
    return "never"


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_times_out_at_the_shorter_per_call_timeout(timeout_kwarg: str) -> None:
    decorated: Final = timeout(timeout_duration=600.0)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(decorated(model="test-model", **{timeout_kwarg: 0.001}), timeout=HANG_GUARD_SECONDS)

    assert "longer than 0.001 second(s)" in str(raised.value), str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_outlives_the_decorator_timeout_with_a_longer_per_call_timeout(timeout_kwarg: str) -> None:
    @timeout(timeout_duration=0.001)
    async def finishes_after_the_decorator_timeout(**_kwargs: object) -> str:
        await asyncio.sleep(0.05)
        return "completed"

    result: Final = await finishes_after_the_decorator_timeout(model="test-model", **{timeout_kwarg: 600.0})

    assert result == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kwarg", ["request_timeout", "force_timeout"])
async def test_async_call_with_a_none_per_call_timeout_keeps_the_decorator_timeout(timeout_kwarg: str) -> None:
    decorated: Final = timeout(timeout_duration=0.001)(_never_returns)

    with pytest.raises(Timeout) as raised:
        await asyncio.wait_for(decorated(model="test-model", **{timeout_kwarg: None}), timeout=HANG_GUARD_SECONDS)

    assert "longer than 0.001 second(s)" in str(raised.value), str(raised.value)
