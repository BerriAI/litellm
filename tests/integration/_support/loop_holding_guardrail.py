"""A user guardrail whose during run works on the event loop without yielding, the way an in-process filter scans: it
spins for ``SECONDS`` before it logs, so the model or MCP tool call beside it cannot go out until it is done."""

import time
from typing import Final

from litellm.integrations.custom_guardrail import CustomGuardrail, log_guardrail_information

SECONDS: Final = 0.4


class LoopHoldingGuardrail(CustomGuardrail):
    @log_guardrail_information
    async def async_moderation_hook(self, data: dict[str, object], user_api_key_dict: object, call_type: str) -> None:
        deadline: Final = time.perf_counter() + SECONDS
        while time.perf_counter() < deadline:
            pass
