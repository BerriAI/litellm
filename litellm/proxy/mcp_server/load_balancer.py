import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Final, Literal, TypeVar

import httpx
import httpx2
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from litellm._logging import verbose_logger
from litellm.proxy.mcp_server.faults.traversal import iter_exception_tree

_Result = TypeVar("_Result")


class MCPUpstream(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    url: str
    weight: int = Field(default=1, gt=0, strict=True)

    @field_validator("url")
    @classmethod
    def validate_url(cls, url: str) -> str:
        try:
            endpoint: Final = httpx.URL(url)
        except httpx.InvalidURL:
            raise ValueError("MCP upstreams require a valid HTTP(S) URL") from None
        if endpoint.scheme not in ("http", "https") or not endpoint.host or endpoint.userinfo:
            raise ValueError("MCP upstreams require an HTTP(S) URL without embedded credentials")
        if endpoint.query or endpoint.fragment:
            raise ValueError("MCP upstream URLs cannot contain a query or fragment")
        return str(endpoint)


class MCPLoadBalancingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    upstreams: tuple[MCPUpstream, ...] = Field(min_length=2, max_length=32)
    strategy: Literal["round_robin", "weighted", "least_connections"] = "round_robin"
    retries: int = Field(default=1, ge=0, le=31, strict=True)
    failure_threshold: int = Field(default=2, gt=0, strict=True)
    cooldown_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    health_check_interval_seconds: float = Field(default=15, gt=0, allow_inf_nan=False)
    health_check_timeout_seconds: float = Field(default=3, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_unique_upstreams(self) -> "MCPLoadBalancingConfig":
        if len(frozenset(upstream.url for upstream in self.upstreams)) != len(self.upstreams):
            raise ValueError("MCP upstream URLs must be distinct")
        return self


@dataclass(frozen=True, slots=True)
class _ReplicaState:
    failures: int = 0
    open_until: float | None = None
    in_flight: int = 0
    generation: int = 0
    half_open: bool = False
    healthy: bool = True
    score: int = 0

    def available(self, now: float) -> bool:
        return self.healthy and not self.half_open and (self.open_until is None or now >= self.open_until)


class ReplicaAttempt:
    def __init__(self, url: str) -> None:
        self.url = url
        self.tool_dispatched = False

    def mark_tool_dispatched(self) -> None:
        self.tool_dispatched = True


class NoHealthyMCPUpstream(ConnectionError):
    pass


def _is_upstream_outage(error: Exception) -> bool:
    for cause in iter_exception_tree(error):
        if isinstance(cause, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
            return 500 <= cause.response.status_code < 600
        if isinstance(cause, MCPError) and cause.error.code == CONNECTION_CLOSED:
            return True
        if isinstance(
            cause,
            (
                ConnectionError,
                TimeoutError,
                httpx.NetworkError,
                httpx2.NetworkError,
                httpx.TimeoutException,
                httpx2.TimeoutException,
                httpx.RemoteProtocolError,
                httpx2.RemoteProtocolError,
            ),
        ):
            return True
    return False


class MCPLoadBalancer:
    def __init__(
        self,
        server_name: str,
        config: MCPLoadBalancingConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._server_name = server_name
        self._clock = clock
        self._cursor = 0
        self._states = tuple(_ReplicaState() for _ in config.upstreams)

    def _set_state(self, index: int, state: _ReplicaState) -> None:
        self._states = self._states[:index] + (state,) + self._states[index + 1 :]

    def _weighted_pick(self, eligible: tuple[int, ...]) -> int:
        self._states = tuple(
            replace(state, score=state.score + self.config.upstreams[index].weight if index in eligible else 0)
            for index, state in enumerate(self._states)
        )
        winner: Final = max(eligible, key=lambda index: self._states[index].score)
        total: Final = sum(self.config.upstreams[index].weight for index in eligible)
        state: Final = self._states[winner]
        self._set_state(winner, replace(state, score=state.score - total))
        return winner

    def _pick(self, excluded: frozenset[int]) -> int | None:
        now: Final = self._clock()
        count: Final = len(self._states)
        order: Final = tuple((self._cursor + offset) % count for offset in range(count))
        eligible: Final = tuple(
            index for index in order if index not in excluded and self._states[index].available(now)
        )
        if not eligible:
            return None
        match self.config.strategy:
            case "weighted":
                return self._weighted_pick(eligible)
            case "least_connections":
                return min(eligible, key=lambda index: self._states[index].in_flight)
            case "round_robin":
                return eligible[0]

    def _reserve(self, index: int) -> int:
        state: Final = self._states[index]
        self._cursor = (index + 1) % len(self._states)
        self._set_state(index, replace(state, in_flight=state.in_flight + 1, half_open=state.open_until is not None))
        return state.generation

    def _record_success(self, index: int, generation: int) -> None:
        state: Final = self._states[index]
        if generation != state.generation:
            return
        if state.open_until is not None:
            verbose_logger.info("MCP server %s replica %d circuit closed", self._server_name, index + 1)
        self._set_state(index, replace(state, failures=0, open_until=None))

    def _record_failure(self, index: int, generation: int) -> None:
        state: Final = self._states[index]
        if generation != state.generation:
            return
        failures: Final = state.failures + 1
        if not state.half_open and failures < self.config.failure_threshold:
            self._set_state(index, replace(state, failures=failures))
            return
        self._set_state(
            index,
            replace(
                state,
                failures=failures,
                open_until=self._clock() + self.config.cooldown_seconds,
                generation=state.generation + 1,
                score=0,
            ),
        )
        verbose_logger.warning("MCP server %s replica %d circuit opened", self._server_name, index + 1)

    def _release(self, index: int, *, half_open: bool) -> None:
        state: Final = self._states[index]
        self._set_state(
            index, replace(state, in_flight=state.in_flight - 1, half_open=state.half_open and not half_open)
        )

    async def run(self, operation: Callable[[ReplicaAttempt], Awaitable[_Result]]) -> _Result:
        return await self._run(operation, frozenset(), None)

    async def _run(
        self,
        operation: Callable[[ReplicaAttempt], Awaitable[_Result]],
        excluded: frozenset[int],
        last_error: Exception | None,
    ) -> _Result:
        index: Final = self._pick(excluded)
        if index is None:
            if last_error is not None:
                raise last_error
            raise NoHealthyMCPUpstream(f"No healthy upstreams for MCP server {self._server_name}")
        attempt: Final = ReplicaAttempt(self.config.upstreams[index].url)
        half_open: Final = self._states[index].open_until is not None
        generation: Final = self._reserve(index)
        try:
            result: Final = await operation(attempt)
        except Exception as error:
            if not _is_upstream_outage(error):
                raise
            self._record_failure(index, generation)
            if attempt.tool_dispatched or len(excluded) >= self.config.retries:
                raise
            retry_error: Final = error
        else:
            self._record_success(index, generation)
            return result
        finally:
            self._release(index, half_open=half_open)
        return await self._run(operation, excluded | frozenset((index,)), retry_error)

    async def _probe(self, index: int, probe: Callable[[str], Awaitable[None]]) -> None:
        try:
            async with asyncio.timeout(self.config.health_check_timeout_seconds):
                await probe(self.config.upstreams[index].url)
        except Exception as error:  # noqa: BLE001  # A failed ping must not stop the other replica probes.
            self._set_health(index, healthy=False, reason=type(error).__name__)
        else:
            self._set_health(index, healthy=True)

    def _set_health(self, index: int, *, healthy: bool, reason: str = "") -> None:
        state: Final = self._states[index]
        if state.healthy == healthy:
            return
        self._set_state(index, replace(state, healthy=healthy, score=0))
        if healthy:
            verbose_logger.info("MCP server %s replica %d health probe recovered", self._server_name, index + 1)
        else:
            verbose_logger.warning(
                "MCP server %s replica %d health probe failed (%s)", self._server_name, index + 1, reason
            )

    async def probe_once(self, probe: Callable[[str], Awaitable[None]]) -> None:
        await asyncio.gather(*(self._probe(index, probe) for index in range(len(self._states))))

    async def monitor(self, probe: Callable[[str], Awaitable[None]]) -> None:
        while True:
            await self.probe_once(probe)
            await asyncio.sleep(self.config.health_check_interval_seconds)
