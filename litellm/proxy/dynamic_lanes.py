"""Weighted admission for chat aliases sharing one inference pool."""

import asyncio
import hashlib
import hmac
import os
import ssl
import time
import uuid
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from itertools import chain
from typing import Annotated, Final, Literal, TypeAlias

import anyio
from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, TypeAdapter, model_validator
from redis.asyncio import Redis
from redis.exceptions import RedisError

from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import RedisCache, RedisCircuitBreakerOpenError
from litellm.proxy._types import UserAPIKeyAuth

Weight: TypeAlias = Annotated[int, Field(strict=True, ge=1, le=100)]
Name: TypeAlias = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^\S+$")]


class _LocalState:
    def __init__(self) -> None:
        self.active: Final[Counter[str]] = Counter()  # mutable-ok: track concurrent grants
        self.pending: Final[  # mutable-ok: requests join and leave in insertion order
            dict[object, tuple[str, int, float]]
        ] = {}
        self.service: Final[dict[str, float]] = {}  # mutable-ok: contiguous backlog tracks weighted grants
        self.changed: Final = asyncio.Event()
        self.salt: Final = ssl.RAND_bytes(32)

    def remove(self, ticket: object) -> None:
        entry: Final = self.pending.pop(ticket, None)
        if not self.pending:
            self.service.clear()
        elif entry is not None and all(row[0] != entry[0] for row in self.pending.values()):
            self.service.pop(entry[0], None)
        self.changed.set()

    def release(self, flow: str) -> None:
        self.active[flow] -= 1
        if not self.active[flow]:
            del self.active[flow]
        self.changed.set()

    def claim(self, pool: "LanePool", ticket: object) -> bool:
        free: Final = pool.slots - self.active.total()
        if free <= 0:
            return False
        heads: Final = {flow: (key, weight) for key, (flow, weight, _) in reversed(self.pending.items())}
        weights: Final = {flow: weight for flow, (_, weight) in heads.items()}
        budget: Final = free + sum(self.active[f] for f in heads)
        total: Final = sum(weights.values())
        minimum: Final = min(self.service.values(), default=0.0)
        oldest: Final = next(iter(self.pending))
        aged: Final = time.monotonic() - self.pending[oldest][2] >= pool.wait_seconds / 2

        def priority(key: object) -> tuple[int, float]:
            flow, weight, _ = self.pending[key]
            delta: Final = budget * weight - self.active[flow] * total
            return -(delta // total) if delta > 0 else 1, self.service.get(flow, minimum)

        winner: Final = (
            oldest
            if aged
            else min((key for key, (flow, _, _) in self.pending.items() if heads[flow][0] is key), key=priority)
        )
        if winner is not ticket:
            return False
        caller, share, _ = self.pending[ticket]
        for name in heads:
            self.service.setdefault(name, minimum)
        self.service[caller] += 1 / share
        self.active[caller] += 1
        self.remove(ticket)
        return True

    async def acquire(self, pool: "LanePool", request: Request, flow: str, weight: int) -> None:
        if await request.is_disconnected():
            raise HTTPException(499, "Client disconnected before admission")
        count: Final = sum(row[0] == flow for row in self.pending.values())
        if len(self.pending) >= pool.max_waiting or count >= pool.max_waiting_per_caller:
            raise _overloaded()
        ticket: Final = object()
        start: Final = time.monotonic()
        self.pending[ticket] = flow, weight, start
        try:
            while time.monotonic() - start < pool.wait_seconds:
                if self.claim(pool, ticket):
                    return
                self.changed.clear()
                try:
                    await asyncio.wait_for(
                        self.changed.wait(), timeout=min(0.25, max(0.001, pool.wait_seconds + start - time.monotonic()))
                    )
                except asyncio.TimeoutError:
                    pass
                if await request.is_disconnected():
                    raise HTTPException(499, "Client disconnected while waiting for a lane")
            raise _overloaded()
        finally:
            if ticket in self.pending:
                self.remove(ticket)


def _overloaded() -> HTTPException:
    return HTTPException(429, "Inference queue full or wait expired", headers={"Retry-After": "1"})


class LanePool(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    name: Name
    models: Sequence[Name] = Field(min_length=1)
    slots: int = Field(ge=1, le=256)
    backend: Literal["local", "redis"] = "local"
    _state: _LocalState = PrivateAttr(default_factory=_LocalState)
    writer_fence: bool = False
    required_replicas: int = Field(default=0, ge=0, le=16)
    max_waiting: int = Field(default=64, ge=1, le=256)
    max_waiting_per_caller: int = Field(default=32, ge=1, le=256)
    wait_seconds: int = Field(default=30, ge=1, le=300)
    group_by: Literal["key", "user", "team"] = "key"
    levels: Mapping[Name, Weight] = Field(default_factory=dict)
    default_weight: Weight | Name = 1
    weights: Mapping[Name, Weight | Name] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_levels(self) -> "LanePool":
        if self.backend == "local" and (self.writer_fence or self.required_replicas):
            raise ValueError("Local pools cannot use Redis fencing or replication")
        for value in (self.default_weight, *self.weights.values()):
            if isinstance(value, str) and value not in self.levels:
                raise ValueError("Unknown dynamic lane level")
        return self

    @property
    def busy(self) -> bool:
        return bool(self._state.active or self._state.pending)

    @asynccontextmanager
    async def local_admission(self, auth: UserAPIKeyAuth, request: Request) -> AsyncGenerator[None, None]:
        flow, weight = self.caller(auth)
        await self._state.acquire(self, request, flow, weight)
        try:
            yield
        finally:
            self._state.release(flow)

    def caller(self, auth: UserAPIKeyAuth) -> tuple[str, int]:
        identity, label = {
            "team": (auth.team_id, auth.team_id),
            "user": (auth.user_id, auth.user_id),
            "key": (auth.api_key, auth.key_alias),
        }[self.group_by]
        source: Final = f"{self.group_by}:{identity or ''}".encode()
        token: Final = (
            hmac.digest(self._state.salt, source, "sha256").hex()
            if self.backend == "local"
            else hashlib.sha256(source).hexdigest()
        )
        weight: Final = self.weights.get(label or "", self.default_weight) if identity else self.default_weight
        return token, self.levels[weight] if isinstance(weight, str) else weight


_POOLS: Final = TypeAdapter(list[LanePool])


def lane_routes(settings: object, previous: Mapping[str, LanePool] | None = None) -> Mapping[str, LanePool]:
    pools: Final = _POOLS.validate_python([] if settings is None else settings, strict=True)
    if any(pool.backend == "local" for pool in pools) and os.getenv("NUM_WORKERS", "1") != "1":
        raise ValueError("Local dynamic lane allocation requires one worker. Select backend: redis for shared pools.")
    routes: Final = dict(chain.from_iterable(dict.fromkeys(pool.models, pool).items() for pool in pools))
    if len(routes) != sum(len(pool.models) for pool in pools) or len({p.name for p in pools}) != len(pools):
        raise ValueError("Dynamic lane pool names and model aliases must be unique")
    if previous:
        for old in {pool.name: pool for pool in previous.values()}.values():
            replacement = routes.get(old.models[0])
            if replacement is not None and old.model_dump() == replacement.model_dump():
                routes.update(dict.fromkeys(old.models, old))
            elif old.busy:
                raise ValueError("Drain busy dynamic lane pools before changing configuration")
    return routes


_LEASE_MS: Final = 60000
_SCRIPT: Final = """
local live, queue, service, pulses = KEYS[1], KEYS[2], KEYS[3], KEYS[4]
local op, ticket, flow = ARGV[1], ARGV[2], ARGV[3]
local slots, bound, per_flow = tonumber(ARGV[4]), tonumber(ARGV[5]), tonumber(ARGV[6])
local lease, timeout = tonumber(ARGV[7]), tonumber(ARGV[8])
if KEYS[5] and op ~= 'drop' then
    local permit = redis.call('GET', KEYS[5])
    local ttl = redis.call('PTTL', KEYS[5])
    if not permit or ttl < 5000 or ttl > 15000 then return -2 end
    local node = string.match(redis.call('INFO', 'server'), 'run_id:(%w+)')
    local replication = redis.call('INFO', 'replication')
    local lineage = string.match(replication, 'master_replid:(%w+)')
    if string.match(replication, 'role:(%w+)') ~= 'master'
        or permit ~= node .. ':' .. lineage then return -2 end
end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000000 + tonumber(clock[2])
redis.call('ZREMRANGEBYSCORE', live, '-inf', now)
if op == 'renew' then
    if not redis.call('ZSCORE', live, ticket) then return -1 end
    redis.call('ZADD', live, now + lease * 1000, ticket)
    redis.call('PEXPIRE', live, lease + 1000)
    return 1
end
for _, stale in ipairs(redis.call('ZRANGEBYSCORE', pulses, '-inf', now)) do
    redis.call('ZREM', queue, stale)
end
redis.call('ZREMRANGEBYSCORE', pulses, '-inf', now)
redis.call('ZREMRANGEBYSCORE', queue, '-inf', now - timeout * 1000)
if redis.call('ZCARD', queue) == 0 then redis.call('DEL', service, pulses) end
if op == 'drop' then
    redis.call('ZREM', live, ticket)
    redis.call('ZREM', pulses, ticket)
    redis.call('ZREM', queue, ticket)
    if redis.call('ZCARD', queue) == 0 then redis.call('DEL', service) end
    return 1
end
if redis.call('ZSCORE', live, ticket) then return 1 end
local function owner(item) return string.sub(item, 1, 64) end
if op == 'join' and not redis.call('ZSCORE', queue, ticket) then
    if redis.call('ZCARD', queue) >= bound then return -1 end
    local count = 0
    for _, item in ipairs(redis.call('ZRANGE', queue, 0, -1)) do
        if owner(item) == flow then count = count + 1 end
    end
    if count >= per_flow then return -1 end
    redis.call('ZADD', queue, now, ticket)
    redis.call('PEXPIRE', queue, timeout + 1000)
elseif not redis.call('ZSCORE', queue, ticket) then
    return -1
end
redis.call('ZADD', pulses, now + 3000000, ticket)
redis.call('PEXPIRE', pulses, timeout + 4000)
if redis.call('ZCARD', live) >= slots then return 0 end
local running = {}
for _, item in ipairs(redis.call('ZRANGE', live, 0, -1)) do
    local id = owner(item)
    running[id] = (running[id] or 0) + 1
end
local head = redis.call('ZRANGE', queue, 0, 0, 'WITHSCORES')
local aged = now - tonumber(head[2]) >= timeout * 500
local heads, weights, scores, minimum = {}, {}, {}, nil
local available, total = slots - redis.call('ZCARD', live), 0
for _, item in ipairs(redis.call('ZRANGE', queue, 0, -1)) do
    local id = owner(item)
    if not weights[id] then
        heads[#heads + 1] = item
        weights[id] = tonumber(string.match(item, ':(%d+):'))
        total = total + weights[id]
        local previous = redis.call('HGET', service, id)
        if previous then
            scores[id] = tonumber(previous)
            minimum = math.min(minimum or scores[id], scores[id])
        end
        available = available + (running[id] or 0)
    end
end
-- Fill whole shares first. Rotate fractional seats by weighted service.
local winner, best, served
for _, item in ipairs(heads) do
    local id = owner(item)
    local target = available * weights[id]
    local used = (running[id] or 0) * total
    local deficit = math.max(0, math.floor((target - used) / total))
    local work = scores[id] or minimum or 0
    if aged or (used < target and
        (not winner or deficit > best or (deficit == best and work < served))) then
        winner, best, served = item, deficit, work
        if aged then break end
    end
end
if winner ~= ticket then return 0 end
redis.call('ZREM', pulses, ticket)
redis.call('ZREM', queue, ticket)
redis.call('ZADD', live, now + lease * 1000, ticket)
redis.call('PEXPIRE', live, lease + 1000)
if redis.call('ZCARD', queue) == 0 then
    redis.call('DEL', service)
else
    for _, id in ipairs(redis.call('HKEYS', service)) do
        if not weights[id] then redis.call('HDEL', service, id) end
    end
    for id, _ in pairs(weights) do
        if not scores[id] then redis.call('HSET', service, id, minimum or 0) end
    end
    redis.call('HINCRBYFLOAT', service, flow, 1 / weights[flow])
    redis.call('PEXPIRE', service, timeout + 1000)
end
return 1
"""

Operation: TypeAlias = Callable[[str], Awaitable[int]]


async def _wait(change: Operation, seconds: int, request: Request) -> None:
    deadline: Final = time.monotonic() + seconds
    if await request.is_disconnected():
        raise HTTPException(499, "Client disconnected before admission")
    result: Final = await change("join")
    if result == 1:
        return
    if result == 0:
        while time.monotonic() < deadline:
            await asyncio.sleep(0.05)
            if await request.is_disconnected():
                raise HTTPException(499, "Client disconnected while waiting for a lane")
            polled = await change("poll")
            if polled == 1:
                return
            if polled < 0:
                break
    raise _overloaded()


_COORDINATION_ERRORS: Final = (RedisError, RedisCircuitBreakerOpenError, asyncio.TimeoutError, OSError, RuntimeError)


async def _next_confirmation(change: Operation, confirmed: float) -> float | None:
    await asyncio.sleep(_LEASE_MS / 3000)
    while time.monotonic() - confirmed < _LEASE_MS / 1000 - 5:
        started = time.monotonic()
        try:
            return started if await change("renew") == 1 else None
        except _COORDINATION_ERRORS:
            await asyncio.sleep(1)
    return None


async def _renew(change: Operation, owner: asyncio.Task[object]) -> None:
    confirmation = time.monotonic()  # rebind-ok: each heartbeat sets a new lease deadline
    while (renewed := await _next_confirmation(change, confirmation)) is not None:
        confirmation = renewed
    verbose_proxy_logger.error("Lost dynamic lane lease, cancelling request")
    owner.cancel()


_ACK_REPLIES: Final = TypeAdapter(tuple[float | None, bool, int])


async def _confirm_replication(cache: RedisCache, live: str, ticket: str, replicas: int) -> None:
    client: Final = cache.init_async_client()
    if not isinstance(client, Redis):
        raise RedisError("Lane replication checks require a single Redis primary")
    key: Final = cache.check_and_fix_namespace(live)
    # WAIT only covers writes on this connection. Verify the lease and write a
    # barrier on that same connection before waiting for replica offsets.
    async with client.pipeline(transaction=False) as pipe:
        pipe.zscore(key, ticket)
        pipe.set(f"{key}:barrier", uuid.uuid4().hex, px=_LEASE_MS)
        pipe.wait(replicas, 700)  # pyright: ignore[reportUnknownMemberType]  # redis-py leaves WAIT options untyped
        score, written, count = _ACK_REPLIES.validate_python(await pipe.execute())  # pyright: ignore[reportUnknownMemberType]  # validate untyped pipeline replies here
    if score is None or not written or count < replicas:
        raise RuntimeError("Insufficient replicas acknowledged the lane")


@asynccontextmanager
async def admission(
    pool: LanePool, auth: UserAPIKeyAuth, cache: RedisCache, request: Request
) -> AsyncGenerator[None, None]:
    flow, weight = pool.caller(auth)
    ticket: Final = f"{flow}:{weight}:{uuid.uuid4().hex}"
    tag: Final = hashlib.sha256(pool.name.encode()).hexdigest()
    fields: Final = ("live", "queue", "service", "pulses")
    names: Final = (*fields, "writer") if pool.writer_fence else fields
    keys: Final = tuple(f"dla:v1:{{{tag}}}:{name}" for name in names)
    run: Final = cache.async_register_script(_SCRIPT)

    async def change(op: str) -> int:
        args: Final = (
            op,
            ticket,
            flow,
            pool.slots,
            pool.max_waiting,
            pool.max_waiting_per_caller,
            _LEASE_MS,
            pool.wait_seconds * 1000,
        )
        started: Final = time.monotonic()
        result: Final = await asyncio.wait_for(run(keys, args), timeout=2)
        if result == -2:
            raise RedisError("Redis writer permit unavailable")
        if type(result) is not int:
            raise RuntimeError("Unexpected lane coordination response")
        granted: Final = result == 1 and op != "drop"
        if pool.required_replicas and granted:
            await asyncio.wait_for(_confirm_replication(cache, keys[0], ticket, pool.required_replicas), timeout=1.5)
        if pool.writer_fence and granted and time.monotonic() - started >= 4:
            raise RedisError("Redis writer confirmation took too long")
        return result

    scope: Final = _SCOPE.get()
    owner: Final = scope[1] if scope is not None else asyncio.current_task()
    if owner is None:
        raise RuntimeError("Admission requires a request task")
    try:
        try:
            await _wait(change, pool.wait_seconds, request)
        except _COORDINATION_ERRORS as exc:
            raise HTTPException(503, "Inference admission unavailable") from exc
        heartbeat: Final = asyncio.create_task(_renew(change, owner))
        try:
            yield
        finally:
            heartbeat.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(heartbeat, return_exceptions=True)
    finally:
        with anyio.CancelScope(shield=True):
            try:
                await change("drop")
            except _COORDINATION_ERRORS:
                verbose_proxy_logger.warning("Dynamic lane cleanup failed, waiting for expiry")


_SCOPE: Final[ContextVar[tuple[AsyncExitStack, asyncio.Task[object]] | None]] = ContextVar("lane_scope", default=None)


async def lane_scope() -> AsyncIterator[None]:
    from litellm.proxy.proxy_server import proxy_config

    if not proxy_config.dynamic_lane_routes:
        yield
        return
    owner: Final = asyncio.current_task()
    if owner is None:
        raise RuntimeError("Admission requires a request task")
    async with AsyncExitStack() as stack:
        token: Final = _SCOPE.set((stack, owner))
        try:
            yield
        finally:
            _SCOPE.reset(token)


async def admit_chat(request: Request, model: object, auth: UserAPIKeyAuth, routes: Mapping[str, LanePool]) -> None:
    from litellm.proxy.proxy_server import redis_usage_cache

    scope: Final = _SCOPE.get()
    if scope is None or not isinstance(model, str):
        return
    pool: Final = routes.get(model)
    if pool is None:
        return
    if pool.backend == "local":
        await scope[0].enter_async_context(pool.local_admission(auth, request))
        return
    if redis_usage_cache is None:
        raise HTTPException(503, "Inference admission requires coordination Redis")
    await scope[0].enter_async_context(admission(pool, auth, redis_usage_cache, request))
