"""Weighted admission for chat aliases sharing one inference pool."""

import asyncio
import hmac
import os
import ssl
import time
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from itertools import chain
from typing import Annotated, Final, Literal, TypeAlias

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, TypeAdapter, model_validator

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
    backend: Literal["local"] = "local"
    _state: _LocalState = PrivateAttr(default_factory=_LocalState)
    max_waiting: int = Field(default=64, ge=1, le=256)
    max_waiting_per_caller: int = Field(default=32, ge=1, le=256)
    wait_seconds: int = Field(default=30, ge=1, le=300)
    group_by: Literal["key", "user", "team"] = "key"
    levels: Mapping[Name, Weight] = Field(default_factory=dict)
    default_weight: Weight | Name = 1
    weights: Mapping[Name, Weight | Name] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_levels(self) -> "LanePool":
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
        token: Final = hmac.digest(self._state.salt, source, "sha256").hex()
        weight: Final = self.weights.get(label or "", self.default_weight) if identity else self.default_weight
        return token, self.levels[weight] if isinstance(weight, str) else weight


_POOLS: Final = TypeAdapter(list[LanePool])


def lane_routes(settings: object, previous: Mapping[str, LanePool] | None = None) -> Mapping[str, LanePool]:
    pools: Final = _POOLS.validate_python([] if settings is None else settings, strict=True)
    if pools and os.getenv("NUM_WORKERS", "1") != "1":
        raise ValueError("Local dynamic lane allocation requires one worker.")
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
    scope: Final = _SCOPE.get()
    if scope is None or not isinstance(model, str):
        return
    pool: Final = routes.get(model)
    if pool is None:
        return
    await scope[0].enter_async_context(pool.local_admission(auth, request))
