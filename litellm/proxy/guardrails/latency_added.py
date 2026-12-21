"""The wait a during_call or during_mcp_call guardrail adds: only the part of its run past the end of the call it runs
beside, since the caller waits for both."""

import asyncio
import time
from collections.abc import Mapping
from typing import Final, TypeVar

from litellm.proxy.policy_engine.pipeline_executor import recorded_guardrail_information
from litellm.types.guardrails import GuardrailEventHooks

_T = TypeVar("_T")
_DURING_MODES: Final = (GuardrailEventHooks.during_call, GuardrailEventHooks.during_mcp_call)


class CallBeside:
    """The model or MCP tool call that during guardrails run beside, and when it ended."""

    __slots__ = ("ended_at",)

    def __init__(self) -> None:
        self.ended_at: float | None = None

    def watch(self, call: "asyncio.Task[_T]") -> "asyncio.Task[_T]":
        call.add_done_callback(self._end)
        return call

    def _end(self, _: "asyncio.Task[_T]") -> None:
        self.ended_at = time.time()

    def _wait_past_call(self, start: object, end: float) -> float:
        if self.ended_at is None:
            return 0.0
        counted_from: Final = max(start, self.ended_at) if isinstance(start, float) else self.ended_at
        return max(0.0, end - counted_from)

    def record_latency_added(self, request_data: Mapping[str, object]) -> None:
        for run in recorded_guardrail_information(request_data):
            if not isinstance(run, dict):
                continue
            if run.get("guardrail_mode") in _DURING_MODES and isinstance(end := run.get("end_time"), float):
                run["latency_added"] = self._wait_past_call(run.get("start_time"), end)
