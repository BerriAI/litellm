"""The wait a during_call or during_mcp_call guardrail adds: the part of its run past the end of the call it runs
beside, since the caller waits for both, plus the time its own steps held the event loop before that call ended, which
held the call back too. Only guardrails litellm ships are timed this way, and only runs that keep their work in the hook's own task, or in tasks
the run started alongside itself, whose steps it times as its own. Custom Code runs user code in tasks and threads of its
own, any other guardrail class may too, and a shipped run that waits on any other task or on gathered tasks hands its
work to them. Step timing cannot see that work, so those runs count their whole duration."""

import asyncio
import math
import time
import types
from bisect import bisect_left, bisect_right
from collections.abc import Awaitable, Callable, Coroutine, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, chain
from typing import Final, TypeVar

from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import during_records
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.guardrails import GuardrailEventHooks

_T = TypeVar("_T")
_DURING_MODES: Final = (GuardrailEventHooks.during_call, GuardrailEventHooks.during_mcp_call)
_SHIPPED: Final = "litellm."
_RUNS_USER_CODE: Final = "litellm.proxy.guardrails.guardrail_hooks.custom_code."


def _records(
    runs: Sequence[object],
) -> Iterator[dict[str, object]]:  # mutable-ok: the logged record is stamped in place
    return (run for run in runs if is_str_keyed_dict(run))


def _folded_into(runs: Sequence[object], records: Sequence[object], record: object) -> list[object]:  # mutable-ok: kept
    folded: Final = frozenset(map(id, records))
    first: Final = next((index for index, run in enumerate(runs) if id(run) in folded), None)
    if first is None:
        return list(runs)
    return [
        record if index == first else run for index, run in enumerate(runs) if index == first or id(run) not in folded
    ]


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


@dataclass(frozen=True, slots=True)
class _Steps:
    """When one run's steps held the event loop, in the order they ran, with the loop time held before each step."""

    began: tuple[float, ...]
    ended: tuple[float, ...]
    held_before: tuple[float, ...]

    @classmethod
    def of(cls, steps: Sequence[tuple[float, float]]) -> "_Steps":
        return cls(
            began=tuple(began for began, _ in steps),
            ended=tuple(ended for _, ended in steps),
            held_before=tuple(accumulate((ended - began for began, ended in steps), initial=0.0)),
        )

    def held_between(self, since: float, until: float) -> float:
        first: Final = bisect_right(self.ended, since)
        last: Final = bisect_left(self.began, until)
        if first >= last:
            return 0.0
        held: Final = self.held_before[last] - self.held_before[first]
        return max(0.0, held - max(0.0, since - self.began[first]) - max(0.0, self.ended[last - 1] - until))


@dataclass(frozen=True, slots=True)
class _Holds:
    """The part of one guardrail run a record is charged for, from ``since`` to ``until``, and when that run held the
    event loop. A run with no steps never yielded, so it held the loop, and the call beside it, for its whole run."""

    since: float
    until: float
    steps: _Steps | None

    def before(self, until: float) -> float:
        if self.steps is None:
            return math.inf
        return self.steps.held_between(self.since, min(until, self.until))


class CallBeside:
    """The model or MCP tool call that during guardrails run beside, and when it ended."""

    __slots__ = ("_collecting", "_during_runs", "_holds", "ended_at", "opened_at")

    def __init__(self) -> None:
        self.opened_at: Final = time.time()
        self.ended_at: float | None = None
        self._collecting: bool = True
        self._during_runs: Final[list[object]] = []  # mutable-ok: the during hook task appends its records here
        self._holds: Final[dict[int, _Holds]] = {}  # mutable-ok: when each record's run held the loop, by identity

    def add(self, record: object) -> None:
        """Keep a record the during hook task logged, until its runs are stamped; a task it left running that logs
        later adds nothing."""
        if self._collecting:
            self._during_runs.append(record)

    def hold(self, record: Mapping[str, object], holds: _Holds) -> None:
        """Note when the guardrail run that logged ``record`` held the event loop."""
        if self._collecting:
            self._holds[id(record)] = holds

    def replace(self, records: Sequence[object], record: object) -> None:
        """Keep the one record a guardrail folded ``records`` into in their place."""
        if self._collecting:
            self._during_runs[:] = _folded_into(self._during_runs, records, record)

    def start_alongside(self, run: Coroutine[object, object, _T]) -> "asyncio.Task[_T]":
        """A guardrail run beside this call that is not timed starts its own work in a plain task."""
        return asyncio.ensure_future(run)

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

    def _wait_past_call(self, holds: _Holds) -> float:
        if self.ended_at is None:
            return 0.0
        return max(0.0, holds.until - max(holds.since, self.ended_at))

    def record_latency_added(self) -> None:
        """Stamp the during runs the hook task started by ``start_during`` logged. A list or tag mode is logged as
        is, so it counts as during when it names a during hook. A run whose end_time is not a wall-clock time after
        this call was set up, such as a monotonic clock reading, is left to count in full."""
        self._collecting = False
        call_end: Final = math.inf if self.ended_at is None else self.ended_at
        for run in _records(self._during_runs):
            if not _runs_during(run.get("guardrail_mode")):
                continue
            if not isinstance(end := run.get("end_time"), float) or end < self.opened_at:
                continue
            if (added := self._latency_added(run, call_end)) is not None:
                run["latency_added"] = added
        self._during_runs.clear()
        self._holds.clear()

    def _latency_added(self, run: Mapping[str, object], call_end: float) -> float | None:
        holds: Final = self._holds.get(id(run))
        if holds is None:
            return None
        held: Final = holds.before(call_end)
        counted: Final = held + self._wait_past_call(holds)
        whole: Final = run.get("duration")
        if isinstance(whole, float):
            return min(counted, whole)
        return None if math.isinf(counted) else counted


def _is_native_coroutine(run: object) -> bool:
    return isinstance(run, types.CoroutineType)


def _hands_work_off(waited_on: object) -> bool:
    """A task, or the future ``asyncio.gather`` returns over the tasks it started, does work this run's steps never
    time; the futures an event loop hands back for socket and timer waits, uvloop's subclasses included, do not."""
    return isinstance(waited_on, asyncio.Task) or type(waited_on).__name__ == "_GatheringFuture"


def _checks_in_its_own_task(guardrail: object) -> bool:
    module: Final = type(guardrail).__module__
    return module.startswith(_SHIPPED) and not module.startswith(_RUNS_USER_CODE)


def _float_or(value: object, default: float) -> float:
    return value if isinstance(value, float) else default


def _charged(
    records: Sequence[Mapping[str, object]], started: float, ended: float
) -> Iterator[tuple[Mapping[str, object], float, float]]:
    """Each record with the part of its run it is charged for: from its start, or the run's start for the first record,
    until the next record starts, or the run ends for the last, and never before its own end."""
    for index, record in enumerate(records):
        since = started if index == 0 else _float_or(record.get("start_time"), -math.inf)
        end = _float_or(record.get("end_time"), -math.inf)
        upto = ended if index == len(records) - 1 else _float_or(records[index + 1].get("start_time"), end)
        yield record, since, max(end, upto)


class GuardrailRun:
    """One during guardrail run beside a call: the records it logs, and when its own steps held the event loop. Each
    record is charged the run's time from its own start until the next record starts, so scans logged by one run do not
    count each other's work. The first record is charged from the run's start, since the work the run did before it,
    such as collecting the request's text, is that scan's too, and the last until the run ends, since the work after it,
    such as building the logged record, is too. A run that never yields holds the loop, and the call beside it, for its
    whole run."""

    __slots__ = ("_beside", "_clock", "_collecting", "_own_tasks", "_records", "_steps", "handed_off", "yielded")

    def __init__(self, beside: CallBeside, clock: Callable[[], float] = time.time) -> None:
        self._beside: Final = beside
        self._clock: Final = clock
        self._collecting: bool = True
        self._records: Final[list[object]] = []  # mutable-ok: the records this run logs
        self._steps: Final[list[tuple[float, float]]] = []  # mutable-ok: when each step began and ended
        self._own_tasks: Final[set[asyncio.Future[object]]] = set()  # mutable-ok: tasks whose steps this run times
        self.yielded: bool = False
        self.handed_off: bool = False

    @classmethod
    def beside_a_call(cls, guardrail: object) -> "GuardrailRun | None":
        beside: Final = during_records.get()
        return cls(beside) if isinstance(beside, CallBeside) and _checks_in_its_own_task(guardrail) else None

    def add(self, record: object) -> None:
        """Keep a record this run logged. It gets ``latency_added`` set to None before anyone can read it, so stamping
        it later changes a value and never the size of a dict a logger may be walking."""
        if is_str_keyed_dict(record):
            record.setdefault("latency_added", None)
        if self._collecting:
            self._records.append(record)
        self._beside.add(record)

    def replace(self, records: Sequence[object], record: object) -> None:
        """Keep the one record a guardrail folded ``records`` into in their place, charged for all of their work."""
        if is_str_keyed_dict(record):
            record.setdefault("latency_added", None)
        if self._collecting:
            self._records[:] = _folded_into(self._records, records, record)
        self._beside.replace(records, record)

    def start_alongside(self, run: Coroutine[object, object, _T]) -> "asyncio.Task[_T]":
        """Start ``run`` in a task of its own whose steps this run times as its own, so waiting on it hands no work
        off and the records it logs are this run's."""
        collecting: Final = during_records.set(self)
        try:
            task: Final = asyncio.ensure_future(self._own_steps(run))
        finally:
            during_records.reset(collecting)
        self._own_tasks.add(task)
        task.add_done_callback(self._own_tasks.discard)
        return task

    async def _own_steps(self, run: Coroutine[object, object, _T]) -> _T:
        return await self._timed_steps(run)

    async def timed(self, run: Awaitable[_T]) -> _T:
        """Await ``run``, timing its steps when it is a native coroutine; any other awaitable runs untimed."""
        if not _is_native_coroutine(run):
            return await run
        started: Final = self._clock()
        collecting: Final = during_records.set(self)
        try:
            return await self._timed_steps(run)
        finally:
            during_records.reset(collecting)
            self._collecting = False
            if not self.handed_off:
                steps: Final = _Steps.of(self._steps) if self.yielded else None
                for record, since, until in _charged(tuple(_records(self._records)), started, self._clock()):
                    self._beside.hold(record, _Holds(since, until, steps))

    @types.coroutine
    def _timed_steps(self, run: Awaitable[_T]) -> Generator[object, object, _T]:
        """Drive ``run`` one step at a time, noting when each step kept the event loop."""
        steps: Final[Generator[object, object, _T]] = run.__await__()
        reply: object = None  # rebind-ok: what the task sends back into each step
        error: BaseException | None = None  # rebind-ok: what the task throws into the next step
        while True:
            began = self._clock()
            try:
                yielded = steps.send(reply) if error is None else steps.throw(error)
            except StopIteration as finished:
                result: _T = finished.value
                return result
            finally:
                self._steps.append((began, self._clock()))
            self.yielded = True
            self.handed_off = self.handed_off or (_hands_work_off(yielded) and yielded not in self._own_tasks)
            try:
                reply, error = (yield yielded), None
            except GeneratorExit:
                steps.close()
                raise
            except BaseException as thrown:  # noqa: BLE001 - every exception the task throws in is handed to the run
                reply, error = None, thrown
