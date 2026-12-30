import asyncio
from typing import Final

import pytest

from litellm.litellm_core_utils.asyncify import run_async_function


async def _answer() -> str:
    return "answered"


def test_run_async_function_leaves_the_callers_event_loop_in_place():
    caller_loop: Final = asyncio.new_event_loop()
    asyncio.set_event_loop(caller_loop)
    try:
        assert run_async_function(_answer) == "answered"
        assert asyncio.get_event_loop() is caller_loop
        assert caller_loop.run_until_complete(_answer()) == "answered"
    finally:
        asyncio.set_event_loop(None)
        caller_loop.close()


@pytest.mark.asyncio
async def test_run_async_function_inside_a_running_loop_raises_the_functions_own_error_once():
    calls: Final[list[str]] = []

    async def fail() -> None:
        calls.append("called")
        raise RuntimeError("the function's own error")

    with pytest.raises(RuntimeError, match="the function's own error"):
        run_async_function(fail)
    assert calls == ["called"]
