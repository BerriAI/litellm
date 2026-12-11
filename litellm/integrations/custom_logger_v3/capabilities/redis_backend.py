import itertools
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import TypeAdapter

from litellm.integrations.custom_logger_v3.capabilities.ops import (
    BackendOp,
    BatchTarget,
    CounterAdjust,
    CounterGetMany,
    CounterIncr,
    CounterReserve,
    KvGet,
    KvGetMany,
    KvSet,
)
from litellm.integrations.custom_logger_v3.capabilities.results import CapabilityFailed, ReserveResult

_REPLY_LIST: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


class RedisPipeline(Protocol):
    def incrby(self, name: str, amount: int = 1) -> object: ...

    def decrby(self, name: str, amount: int = 1) -> object: ...

    def expire(self, name: str, time: int, nx: bool = False) -> object: ...

    def get(self, name: str) -> object: ...

    def set(self, name: str, value: str, ex: int | None = None) -> object: ...

    def mget(self, keys: Iterable[str]) -> object: ...

    async def execute(self, raise_on_error: bool = True) -> Sequence[object]: ...


class RedisClient(Protocol):
    def pipeline(self, transaction: bool = True) -> RedisPipeline: ...


@dataclass(frozen=True, slots=True)
class _Compensation:
    key: str
    amount: int


def _failure(reply: object) -> CapabilityFailed | None:
    return CapabilityFailed(reason=f"redis error: {reply}") if isinstance(reply, BaseException) else None


def _optional_text(reply: object) -> str | None | CapabilityFailed:
    match reply:
        case None:
            return None
        case bytes():
            return reply.decode()
        case str():
            return reply
        case _:
            return _failure(reply) or CapabilityFailed(reason=f"unexpected redis reply {reply!r}")


def _optional_int(reply: object) -> int | None | CapabilityFailed:
    if isinstance(reply, int):
        return reply
    text: Final = _optional_text(reply)
    if text is None or isinstance(text, CapabilityFailed):
        return text
    return int(text) if text.lstrip("-").isdigit() else CapabilityFailed(reason=f"not an integer: {text!r}")


def _int(reply: object) -> int | CapabilityFailed:
    value: Final = _optional_int(reply)
    return CapabilityFailed(reason="missing counter value") if value is None else value


def _many(replies: Sequence[object], keys: tuple[str, ...]) -> Sequence[object] | CapabilityFailed:
    if not keys:
        return ()
    reply: Final = replies[0]
    if isinstance(reply, list | tuple):
        return _REPLY_LIST.validate_python(reply)
    return _failure(reply) or CapabilityFailed(reason=f"unexpected redis reply {reply!r}")


def _first_failure(values: Iterable[object]) -> CapabilityFailed | None:
    return next((value for value in values if isinstance(value, CapabilityFailed)), None)


def _ints(replies: Sequence[object], keys: tuple[str, ...]) -> tuple[int | None, ...] | CapabilityFailed:
    many: Final = _many(replies, keys)
    if isinstance(many, CapabilityFailed):
        return many
    values: Final = tuple(_optional_int(reply) for reply in many)
    failure: Final = _first_failure(values)
    return failure or tuple(value for value in values if not isinstance(value, CapabilityFailed))


def _texts(replies: Sequence[object], keys: tuple[str, ...]) -> tuple[str | None, ...] | CapabilityFailed:
    many: Final = _many(replies, keys)
    if isinstance(many, CapabilityFailed):
        return many
    values: Final = tuple(_optional_text(reply) for reply in many)
    failure: Final = _first_failure(values)
    return failure or tuple(value for value in values if not isinstance(value, CapabilityFailed))


def _queue(pipe: RedisPipeline, op: BackendOp) -> int:
    match op:
        case CounterIncr(key=key, amount=amount, ttl_s=ttl_s) | CounterReserve(key=key, amount=amount, ttl_s=ttl_s):
            previous_key: Final = op.previous_key if isinstance(op, CounterReserve) else None
            pipe.incrby(key, amount)
            if ttl_s is not None:
                pipe.expire(key, ttl_s, nx=True)
            if previous_key is not None:
                pipe.get(previous_key)
            return 1 + int(ttl_s is not None) + int(previous_key is not None)
        case CounterAdjust():
            pipe.incrby(op.key, op.delta)
            return 1
        case CounterGetMany(keys=keys) | KvGetMany(keys=keys):
            if keys:
                pipe.mget(keys)
            return 1 if keys else 0
        case KvGet():
            pipe.get(op.key)
            return 1
        case KvSet():
            pipe.set(op.key, op.value, ex=op.ttl_s)
            return 1


def _reserve(op: CounterReserve, replies: Sequence[object]) -> ReserveResult | CapabilityFailed:
    after: Final = _int(replies[0])
    previous: Final = _optional_int(replies[-1]) if op.previous_key is not None else None
    if isinstance(after, CapabilityFailed):
        return after
    if isinstance(previous, CapabilityFailed):
        return previous
    estimate: Final = after + op.previous_share(previous or 0)
    if estimate > op.limit:
        return ReserveResult(allowed=False, current=estimate - op.amount, limit=op.limit, reservation=None)
    return ReserveResult(allowed=True, current=estimate, limit=op.limit, reservation=op.reservation())


def _resolve(op: BackendOp, replies: Sequence[object]) -> _Compensation | None:
    match op:
        case CounterIncr() | CounterAdjust():
            op.result.resolve(_int(replies[0]))
        case CounterGetMany():
            op.result.resolve(_ints(replies, op.keys))
        case KvGet():
            op.result.resolve(_optional_text(replies[0]))
        case KvSet():
            op.result.resolve(_failure(replies[0]))
        case KvGetMany():
            op.result.resolve(_texts(replies, op.keys))
        case CounterReserve():
            reserved: Final = _reserve(op, replies)
            kept: Final = op.result.resolve(reserved)
            incremented: Final = not isinstance(_int(replies[0]), CapabilityFailed)
            granted: Final = isinstance(reserved, ReserveResult) and reserved.allowed and kept
            return _Compensation(op.key, op.amount) if incremented and not granted else None
    return None


@dataclass(frozen=True, slots=True)
class RedisTarget:
    """Sends a flush's ops as one non-transactional pipeline. A reservation that ends up denied, failed, or past its
    deadline is undone with a follow-up DECRBY pipeline in the same flush."""

    client: RedisClient

    @property
    def batch_identity(self) -> Hashable:
        return id(self.client)

    async def execute(self, ops: tuple[BackendOp, ...]) -> None:
        pipe: Final = self.client.pipeline(transaction=False)
        widths: Final = tuple(_queue(pipe, op) for op in ops)
        replies: Final = await pipe.execute(raise_on_error=False)
        starts: Final = tuple(itertools.accumulate(widths, initial=0))
        resolved: Final = tuple(
            _resolve(op, replies[start : start + width]) for op, start, width in zip(ops, starts, widths)
        )
        compensations: Final = tuple(compensation for compensation in resolved if compensation is not None)
        if not compensations:
            return
        undo: Final = self.client.pipeline(transaction=False)
        for compensation in compensations:
            undo.decrby(compensation.key, compensation.amount)
        await undo.execute(raise_on_error=False)


@dataclass(frozen=True, slots=True)
class RedisCounterBackend:
    client: RedisClient

    @property
    def target(self) -> BatchTarget:
        return RedisTarget(self.client)


@dataclass(frozen=True, slots=True)
class RedisKvBackend:
    client: RedisClient

    @property
    def target(self) -> BatchTarget:
        return RedisTarget(self.client)
