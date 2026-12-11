import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityHost,
    CapabilityRound,
    Reservation,
)
from litellm.integrations.custom_logger_v3.contract import HOOK_SPECS, FailPolicy, Hook, OutcomeKind
from litellm.integrations.custom_logger_v3.keys import Key, OutputKey, SurfaceKey
from litellm.integrations.custom_logger_v3.manifest import CapabilityDecl, Subscription
from litellm.integrations.custom_logger_v3.outcomes import (
    Abort,
    Ask,
    MergeValue,
    Patch,
    PatchOp,
    Reroute,
    Respond,
    Result,
    SetValue,
    Step,
)
from litellm.integrations.custom_logger_v3.plan import HookPlan
from litellm.integrations.custom_logger_v3.view import SurfaceSource, Values, View

AskStep: TypeAlias = Callable[[View, BoundCapabilities], Awaitable[object]]
DecideStep: TypeAlias = Callable[[View, BoundCapabilities, Ask], Awaitable[object]]

DEFAULT_MAX_ROUNDS: Final = 4
FAILED_STATUS: Final = 500
UNAVAILABLE_STATUS: Final = 503

_LOGGER: Final = logging.getLogger("LiteLLM")
_OUTCOME_KINDS: Final[Mapping[type, OutcomeKind]] = MappingProxyType(
    {Abort: OutcomeKind.abort, Respond: OutcomeKind.respond, Reroute: OutcomeKind.reroute}
)


@dataclass(frozen=True, slots=True)
class Participant:
    name: str
    subscription: Subscription
    fail_policy: FailPolicy
    deadline_ms: int | None
    capabilities: Mapping[str, CapabilityDecl]
    ask: AskStep
    decide: DecideStep | None = None

    @property
    def readable(self) -> frozenset[Key] | None:
        reads: Final = self.subscription.reads
        return None if reads is None else frozenset((*reads, *self.subscription.writes))


@dataclass(frozen=True, slots=True)
class HandlerFailure:
    callback: str
    reason: str
    unavailable: bool = False


@dataclass(frozen=True, slots=True)
class _Running:
    position: int
    participant: Participant
    asked: Ask | None = None
    reservations: tuple[Reservation, ...] = ()


@dataclass(frozen=True, slots=True)
class _Finished:
    position: int
    participant: Participant
    result: Result | HandlerFailure
    reservations: tuple[Reservation, ...]


@dataclass(frozen=True, slots=True)
class _Resolved:
    position: int
    participant: Participant
    result: Result
    reservations: tuple[Reservation, ...]
    failure: HandlerFailure | None = None


@dataclass(frozen=True, slots=True)
class _StageResult:
    values: Values
    patches: tuple[Patch, ...]
    terminal: Abort | Respond | None
    reroute: Reroute | None
    reservations: tuple[Reservation, ...]
    failures: tuple[HandlerFailure, ...]


class BackgroundTasks:
    __slots__ = ("_tasks",)

    def __init__(self) -> None:
        self._tasks: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: strong refs keep off-path tasks alive

    def schedule(self, work: Coroutine[object, object, None]) -> asyncio.Task[None]:
        task: Final = asyncio.get_running_loop().create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task


DEFAULT_BACKGROUND: Final = BackgroundTasks()


@dataclass(frozen=True, slots=True)
class HookOutcome:
    values: Values
    patches: tuple[Patch, ...] = ()
    terminal: Abort | Respond | None = None
    reroute: Reroute | None = None
    reservations: tuple[Reservation, ...] = ()
    failures: tuple[HandlerFailure, ...] = ()
    background: tuple[asyncio.Task[None], ...] = field(default=())

    @property
    def changed(self) -> Mapping[Key, object]:
        return self.values.changed

    @property
    def outputs(self) -> Mapping[OutputKey, object]:
        return MappingProxyType({key: value for key, value in self.changed.items() if isinstance(key, OutputKey)})


def _valid_step(callback: str, returned: object) -> Step | HandlerFailure:
    match returned:
        case None | Patch() | Abort() | Respond() | Reroute() | Ask():
            return returned
        case _:
            return HandlerFailure(callback, f"returned {type(returned).__name__}, which is not a v3 result")


async def _call(item: _Running, view: View, caps: BoundCapabilities) -> object:
    participant: Final = item.participant
    if item.asked is None:
        return await participant.ask(view, caps)
    if participant.decide is None:
        return HandlerFailure(participant.name, "asked for capability results but has no decide step")
    return await participant.decide(view, caps, item.asked)


async def _step(item: _Running, values: Values, capability_round: CapabilityRound) -> Step | HandlerFailure:
    participant: Final = item.participant
    view: Final = View(participant.name, values, participant.readable)
    caps: Final = capability_round.bind(participant.name, participant.capabilities)
    deadline: Final = None if participant.deadline_ms is None else participant.deadline_ms / 1000
    try:
        returned: Final = await asyncio.wait_for(_call(item, view, caps), deadline)
    except asyncio.TimeoutError:
        return HandlerFailure(participant.name, f"missed its {participant.deadline_ms}ms deadline", unavailable=True)
    except Exception as error:  # noqa: BLE001  # handler code is user code, its failure becomes a value
        return HandlerFailure(participant.name, f"raised {error!r}")
    if isinstance(returned, HandlerFailure):
        return returned
    return _valid_step(participant.name, returned)


def _after_flush(
    item: _Running,
    step: Step | HandlerFailure,
    capability_round: CapabilityRound,
    round_number: int,
    max_rounds: int,
) -> _Running | _Finished:
    name: Final = item.participant.name
    reservations: Final = (*item.reservations, *capability_round.reservations(name))
    capability_failure: Final = capability_round.failed_closed(name)
    if isinstance(step, HandlerFailure):
        return _Finished(item.position, item.participant, step, reservations)
    if capability_failure is not None:
        failure: Final = HandlerFailure(name, f"capability failed: {capability_failure.reason}", unavailable=True)
        return _Finished(item.position, item.participant, failure, reservations)
    if not isinstance(step, Ask):
        return _Finished(item.position, item.participant, step, reservations)
    if round_number > max_rounds:
        exceeded: Final = HandlerFailure(name, f"asked for more than {max_rounds} capability rounds")
        return _Finished(item.position, item.participant, exceeded, reservations)
    return _Running(item.position, item.participant, step, reservations)


async def _rounds(
    running: tuple[_Running, ...],
    values: Values,
    host: CapabilityHost,
    max_rounds: int,
    round_number: int,
    finished: tuple[_Finished, ...],
) -> tuple[_Finished, ...]:
    if not running:
        return tuple(sorted(finished, key=lambda item: item.position))
    capability_round: Final = host.round()
    steps: Final = await asyncio.gather(*(_step(item, values, capability_round) for item in running))
    await capability_round.flush()
    settled: Final = tuple(
        _after_flush(item, step, capability_round, round_number, max_rounds)
        for item, step in zip(running, steps, strict=True)
    )
    return await _rounds(
        tuple(item for item in settled if isinstance(item, _Running)),
        values,
        host,
        max_rounds,
        round_number + 1,
        (*finished, *(item for item in settled if isinstance(item, _Finished))),
    )


def _op_problem(op: PatchOp, writes: frozenset[Key], values: Values) -> str | None:
    if op.key not in writes:
        return f"patched {op.key!r} outside its declared writes"
    if isinstance(op, MergeValue) and not isinstance(values.get(op.key), Mapping | None):
        return f"merged into {op.key!r}, which holds no mapping"
    return None


def _result_problem(hook: Hook, subscription: Subscription, result: Result, values: Values) -> str | None:
    match result:
        case None:
            return None
        case Patch(ops=ops):
            writes: Final = frozenset(subscription.writes)
            return next((problem for op in ops if (problem := _op_problem(op, writes, values)) is not None), None)
        case Abort() | Respond() | Reroute():
            kind: Final = _OUTCOME_KINDS[type(result)]
            if not subscription.may_abort:
                return f"returned {kind.value} without may_abort"
            if kind not in HOOK_SPECS[hook].outcomes:
                return f"returned {kind.value}, which {hook.value} does not allow"
            return None


def _failure_abort(failure: HandlerFailure) -> Abort:
    return Abort(
        status=UNAVAILABLE_STATUS if failure.unavailable else FAILED_STATUS,
        message=f"callback {failure.callback} failed: {failure.reason}",
        code="callback_failed",
    )


def _on_failure(hook: Hook, item: _Finished, failure: HandlerFailure) -> _Resolved:
    if item.participant.fail_policy is FailPolicy.fail_closed:
        return _Resolved(item.position, item.participant, _failure_abort(failure), item.reservations, failure)
    _LOGGER.warning("callbacks v3: %s failed on %s and fails open: %s", failure.callback, hook.value, failure.reason)
    return _Resolved(item.position, item.participant, None, item.reservations, failure)


def _resolve(hook: Hook, item: _Finished, values: Values) -> _Resolved:
    match item.result:
        case HandlerFailure() as failure:
            return _on_failure(hook, item, failure)
        case result:
            problem: Final = _result_problem(hook, item.participant.subscription, result, values)
            if problem is None:
                return _Resolved(item.position, item.participant, result, item.reservations)
            return _on_failure(hook, item, HandlerFailure(item.participant.name, problem))


def _apply_op(values: Values, op: PatchOp) -> Values:
    match op:
        case SetValue(key=key, value=value):
            return values.with_changes({key: value})
        case MergeValue(key=key, entries=entries):
            return values.with_changes({key: MappingProxyType({**_mapping(values.get(key)), **entries})})


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else MappingProxyType({})


def _applied(values: Values, patches: Sequence[Patch]) -> Values:
    ops: Final = tuple(chain.from_iterable(patch.ops for patch in patches))
    return _fold(values, ops)


def _fold(values: Values, ops: tuple[PatchOp, ...]) -> Values:
    if not ops:
        return values
    return _fold(_apply_op(values, ops[0]), ops[1:])


async def _settle_stage(
    hook: Hook, finished: tuple[_Finished, ...], values: Values, host: CapabilityHost
) -> _StageResult:
    resolved: Final = tuple(_resolve(hook, item, values) for item in finished)
    failures: Final = tuple(item.failure for item in resolved if item.failure is not None)
    terminal: Final = next((item for item in resolved if isinstance(item.result, Abort | Respond)), None)
    if terminal is not None and isinstance(terminal.result, Abort):
        peers: Final = tuple(chain.from_iterable(item.reservations for item in resolved if item is not terminal))
        if peers:
            await host.release(peers)
        return _StageResult(values, (), terminal.result, None, terminal.reservations, failures)
    if terminal is not None and isinstance(terminal.result, Respond):
        kept: Final = tuple(chain.from_iterable(item.reservations for item in resolved))
        return _StageResult(values, (), terminal.result, None, kept, failures)
    patches: Final = tuple(item.result for item in resolved if isinstance(item.result, Patch))
    reroute: Final = next((item.result for item in resolved if isinstance(item.result, Reroute)), None)
    return _StageResult(
        _applied(values, patches),
        patches,
        None,
        reroute,
        tuple(chain.from_iterable(item.reservations for item in resolved)),
        failures,
    )


async def _run_stage(
    hook: Hook,
    positions: Sequence[int],
    participants: Mapping[int, Participant],
    values: Values,
    host: CapabilityHost,
    max_rounds: int,
) -> _StageResult:
    running: Final = tuple(
        _Running(position, participants[position]) for position in sorted(positions) if position in participants
    )
    finished: Final = await _rounds(running, values, host, max_rounds, 1, ())
    return await _settle_stage(hook, finished, values, host)


def _merged(done: HookOutcome, stage: _StageResult) -> HookOutcome:
    return HookOutcome(
        values=stage.values,
        patches=(*done.patches, *stage.patches),
        terminal=stage.terminal,
        reroute=done.reroute or stage.reroute,
        reservations=(*done.reservations, *stage.reservations),
        failures=(*done.failures, *stage.failures),
    )


async def _run_blocking(
    hook: Hook,
    stages: tuple[tuple[int, ...], ...],
    participants: Mapping[int, Participant],
    done: HookOutcome,
    host: CapabilityHost,
    max_rounds: int,
) -> HookOutcome:
    if not stages or done.terminal is not None:
        return done
    stage: Final = await _run_stage(hook, stages[0], participants, done.values, host, max_rounds)
    return await _run_blocking(hook, stages[1:], participants, _merged(done, stage), host, max_rounds)


async def _off_path(
    hook: Hook,
    positions: tuple[int, ...],
    participants: Mapping[int, Participant],
    values: Values,
    host: CapabilityHost,
    max_rounds: int,
) -> None:
    try:
        _ = await _run_stage(hook, positions, participants, values, host, max_rounds)
    except Exception:  # noqa: BLE001  # off-path work is never awaited by the call, so its errors are only logged
        _LOGGER.exception("callbacks v3: off-path readers of %s failed", hook.value)


async def run_hook(
    hook: Hook,
    plan: HookPlan,
    participants: Mapping[int, Participant],
    source: SurfaceSource,
    caps_host: CapabilityHost,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    background: BackgroundTasks = DEFAULT_BACKGROUND,
) -> HookOutcome:
    stages: Final = tuple(stage for stage in (*plan.writer_stages, plan.validators, plan.awaited) if stage)
    done: Final = await _run_blocking(
        hook, stages, participants, HookOutcome(values=Values(source)), caps_host, max_rounds
    )
    if done.terminal is not None or not plan.off_path:
        return done
    task: Final = background.schedule(
        _off_path(hook, plan.off_path, participants, done.values, caps_host, max_rounds)
    )
    return HookOutcome(
        values=done.values,
        patches=done.patches,
        terminal=done.terminal,
        reroute=done.reroute,
        reservations=done.reservations,
        failures=done.failures,
        background=(task,),
    )
