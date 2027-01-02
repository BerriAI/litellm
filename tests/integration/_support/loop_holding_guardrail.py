"""User guardrails whose during runs work on the event loop the way an in-process filter scans, spinning for
``SECONDS`` before they log, so the model or MCP tool call beside them cannot go out until they are done. One spins in
its own hook; the other hands the spin to a task of its own, the way a guardrail that fans its checks out does."""

import asyncio
import time
from typing import Final

from litellm.integrations.custom_guardrail import CustomGuardrail, log_guardrail_information

SECONDS: Final = 0.4


def _hold_the_loop() -> None:
    deadline: Final = time.perf_counter() + SECONDS
    while time.perf_counter() < deadline:
        pass


class LoopHoldingGuardrail(CustomGuardrail):
    @log_guardrail_information
    async def async_moderation_hook(self, data: dict[str, object], user_api_key_dict: object, call_type: str) -> None:
        _hold_the_loop()


class ChildTaskHoldingGuardrail(CustomGuardrail):
    @log_guardrail_information
    async def async_moderation_hook(self, data: dict[str, object], user_api_key_dict: object, call_type: str) -> None:
        async def scan() -> None:
            _hold_the_loop()

        await asyncio.gather(scan())
