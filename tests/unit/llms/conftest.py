import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from functools import partial
from typing import Final

import pytest
import pytest_asyncio

import litellm
from tests.unit.llms.reject_then_hold_host import StartRejectThenHoldHost, started_reject_then_hold_host


@pytest_asyncio.fixture(loop_scope="function")
async def reject_then_hold_host(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[StartRejectThenHoldHost]:
    monkeypatch.delenv("DISABLE_AIOHTTP_TRANSPORT", raising=False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    released: Final = asyncio.Event()
    async with AsyncExitStack() as stack:
        yield partial(started_reject_then_hold_host, stack, released)
        released.set()
    litellm.in_memory_llm_clients_cache.flush_cache()
