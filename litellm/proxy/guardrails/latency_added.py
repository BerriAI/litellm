"""The wait a during_call or during_mcp_call guardrail adds: only the part of its run past the end of the call it runs
beside, since the caller waits for both. A run that held the event loop the whole time also held that call back, so
it counts in full."""

import asyncio
import time
from collections.abc import Coroutine, Iterator, Mapping, Sequence
from itertools import chain
from typing import Final, TypeVar

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import during_records
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy.policy_engine.pipeline_executor import recorded_guardrail_information
from litellm.types.guardrails import GuardrailEventHooks

_T = TypeVar("_T")
_DURING_MODES: Final = (GuardrailEventHooks.during_call, GuardrailEventHooks.during_mcp_call)


def _records(
    runs: Sequence[object],
) -> Iterator[dict[str, object]]:  # mutable-ok: the logged record is stamped in place
    return (run for run in runs if is_str_keyed_dict(run))


def _hooks_in(mode: object) -> Sequence[object]:
    modes: Final = as_object_list(mode)
    return (mode,) if modes is None else modes


def _runs_during(mode: object) -> bool:
    """A logged mode is one hook, a list of hooks, or a tag mode whose default and each tag name one hook or a list."""
    tagged: Final = as_str_mapping(mode)
    if tagged is None:
        return any(hook in _DURING_MODES for hook in _hooks_in(mode))
    tags: Final = as_str_mapping(tagged.get("tags"))
    tag_modes: Final = () if tags is None else tags.values()
    hooks: Final = chain(_hooks_in(tagged.get("default")), *map(_hooks_in, tag_modes))
    return any(hook in _DURING_MODES for hook in hooks)


class LoopTurn:
    """Started just before a guardrail runs: if the event loop never ran its queued callback by the time the run
    ended, the run held the loop throughout."""

    __slots__ = ("turned",)

    def __init__(self) -> None:
        self.turned: bool = False
        _ = asyncio.get_running_loop().call_soon(self._turn)

    def _turn(self) -> None:
        self.turned = True

    def count_held_runs_in_full(self, request_data: Mapping[str, object], recorded_before: int) -> None:
        if self.turned:
            return
        for run in _records(recorded_guardrail_information(request_data)[recorded_before:]):
            if isinstance(duration := run.get("duration"), float):
                run["latency_added"] = duration


class CallBeside:
    """The model or MCP tool call that during guardrails run beside, and when it ended."""

    __slots__ = ("_collecting", "_during_runs", "ended_at", "opened_at")

    def __init__(self) -> None:
        self.opened_at: Final = time.time()
        self.ended_at: float | None = None
        self._collecting: bool = True
        self._during_runs: Final[list[object]] = []  # mutable-ok: the during hook task appends its records here

    def add(self, record: object) -> None:
        """Keep a record the during hook task logged, until its runs are stamped; a task it left running that logs
        later adds nothing."""
        if self._collecting:
            self._during_runs.append(record)

    def start_during(self, during: Coroutine[object, object, _T]) -> "asyncio.Task[_T]":
        """Start the during hook in a task whose guardrail runs report their records here; the call itself is
        started outside it, so records its own hooks log are never counted as during runs."""
        collecting: Final = during_records.set(self)
        try:
            return asyncio.create_task(during)
        finally:
            during_records.reset(collecting)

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

    def record_latency_added(self) -> None:
        """Stamp the during runs the hook task started by ``start_during`` logged. A list or tag mode is logged as
        is, so it counts as during when it names a during hook. A run whose end_time is not a wall-clock time after
        this call was set up, such as a monotonic clock reading, is left to count in full."""
        self._collecting = False
        for run in _records(self._during_runs):
            if "latency_added" in run or not _runs_during(run.get("guardrail_mode")):
                continue
            if isinstance(end := run.get("end_time"), float) and end >= self.opened_at:
                run["latency_added"] = self._wait_past_call(run.get("start_time"), end)
        self._during_runs.clear()
