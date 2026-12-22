"""User guardrails whose during runs work on the event loop the way an in-process filter scans, spinning for
``SECONDS`` before they log, so the model or MCP tool call beside them cannot go out until they are done. One spins
from the start; the other first yields once, the way a quick cache read does."""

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


class PausingThenHoldingGuardrail(CustomGuardrail):
    @log_guardrail_information
    async def async_moderation_hook(self, data: dict[str, object], user_api_key_dict: object, call_type: str) -> None:
        await asyncio.sleep(0)
        _hold_the_loop()
