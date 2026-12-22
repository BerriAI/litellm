"""The wait a during_call or during_mcp_call guardrail adds: the part of its run past the end of the call it runs
beside, since the caller waits for both, or the time its own steps held the event loop, which held that call back too,
whichever is larger."""

import asyncio
import math
import time
import types
from collections.abc import Awaitable, Coroutine, Generator, Iterator, Mapping, Sequence
from itertools import chain
from typing import Final, TypeVar

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import during_records
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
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


class CallBeside:
    """The model or MCP tool call that during guardrails run beside, and when it ended."""

    __slots__ = ("_collecting", "_during_runs", "_held", "ended_at", "opened_at")

    def __init__(self) -> None:
        self.opened_at: Final = time.time()
        self.ended_at: float | None = None
        self._collecting: bool = True
        self._during_runs: Final[list[object]] = []  # mutable-ok: the during hook task appends its records here
        self._held: Final[dict[int, float]] = {}  # mutable-ok: seconds each record's run held the loop, by identity

    def add(self, record: object) -> None:
        """Keep a record the during hook task logged, until its runs are stamped; a task it left running that logs
        later adds nothing."""
        if self._collecting:
            self._during_runs.append(record)

    def hold(self, records: Sequence[object], seconds: float) -> None:
        """Note how long the guardrail run that logged ``records`` held the event loop."""
        if self._collecting:
            self._held.update(dict.fromkeys(map(id, records), seconds))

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
            if not _runs_during(run.get("guardrail_mode")):
                continue
            if not isinstance(end := run.get("end_time"), float) or end < self.opened_at:
                continue
            if (added := self._latency_added(run, end)) is not None:
                run["latency_added"] = added
        self._during_runs.clear()
        self._held.clear()

    def _latency_added(self, run: Mapping[str, object], end: float) -> float | None:
        counted: Final = max(self._held.get(id(run), 0.0), self._wait_past_call(run.get("start_time"), end))
        whole: Final = run.get("duration")
        if isinstance(whole, float):
            return min(counted, whole)
        return None if math.isinf(counted) else counted


class GuardrailRun:
    """One during guardrail run beside a call: the records it logs, and how long its own steps held the event loop.
    A run that never yields holds the loop, and the call beside it, for its whole run."""

    __slots__ = ("_beside", "_collecting", "_records", "held", "yielded")

    def __init__(self, beside: CallBeside) -> None:
        self._beside: Final = beside
        self._collecting: bool = True
        self._records: Final[list[object]] = []  # mutable-ok: the records this run logs
        self.held: float = 0.0
        self.yielded: bool = False

    @classmethod
    def beside_a_call(cls) -> "GuardrailRun | None":
        beside: Final = during_records.get()
        return cls(beside) if isinstance(beside, CallBeside) else None

    def add(self, record: object) -> None:
        if self._collecting:
            self._records.append(record)
        self._beside.add(record)

    async def timed(self, run: Awaitable[_T]) -> _T:
        collecting: Final = during_records.set(self)
        try:
            return await self._timed_steps(run)
        finally:
            during_records.reset(collecting)
            self._collecting = False
            self._beside.hold(self._records, self.held if self.yielded else math.inf)

    @types.coroutine
    def _timed_steps(self, run: Awaitable[_T]) -> Generator[object, object, _T]:
        """Drive ``run`` one step at a time, adding the time each step kept the event loop to ``held``."""
        steps: Final[Generator[object, object, _T]] = run.__await__()
        reply: object = None  # rebind-ok: what the task sends back into each step
        error: BaseException | None = None  # rebind-ok: what the task throws into the next step
        while True:
            started = time.perf_counter()
            try:
                yielded = steps.send(reply) if error is None else steps.throw(error)
            except StopIteration as finished:
                result: _T = finished.value
                return result
            finally:
                self.held += time.perf_counter() - started
            self.yielded = True
            try:
                reply, error = (yield yielded), None
            except GeneratorExit:
                steps.close()
                raise
            except BaseException as thrown:  # noqa: BLE001 - every exception the task throws in is handed to the run
                reply, error = None, thrown
