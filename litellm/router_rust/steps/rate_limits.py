"""The error router-core's ``enforce_model_rate_limits`` refusal raises on the Python host."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from typing import Final

import httpx

import litellm
from litellm._internal_context import with_service_target
from litellm.litellm_core_utils.attempt_settlement import release_in_background
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET, RouterUsage, UsageCounter
from litellm.router_rust.routing_stores import CACHE_STEP, AddLimitUsagesStep, AddLimitUsageStep, CacheStep
from litellm.types.router import RouterErrors


def model_rate_limit_error(
    step: Mapping[str, object], deployment: Mapping[str, object] | None
) -> litellm.RateLimitError:
    """The ``RateLimitError`` ``ModelRateLimitingCheck`` raised for a deployment past a limit: tried
    again once the limit's window starts over."""
    deployment_id: Final = str(step.get("error_model"))
    detail: Final = str(step.get("error_detail"))
    configured: Final = deployment or {}
    params: Final = as_str_mapping(configured.get("litellm_params")) or {}
    model_group: Final = configured.get("model_name", "")
    return litellm.RateLimitError(
        message=detail,
        llm_provider="",
        model=str(params.get("model")),
        response=httpx.Response(
            status_code=429,
            content=f"{RouterErrors.user_defined_ratelimit_error.value} {detail}. id={deployment_id}, model_group={model_group}",
            headers={"retry-after": str(step.get("error_retry_after"))},
            request=httpx.Request(method="model_rate_limit_check", url="https://github.com/BerriAI/litellm"),
        ),
    )


def name_refused_deployment(request: Mapping[str, object], deployment: Mapping[str, object] | None) -> None:
    """Put the refused deployment's ``model_info`` on the request's metadata, where shaping the
    attempt would have put it, so the proxy names it in ``x-litellm-model-id``."""
    model_info: Final = (deployment or {}).get("model_info")
    if model_info is None:
        return
    for field in ("litellm_metadata", "metadata"):
        bucket = request.get(field)
        if isinstance(bucket, MutableMapping):
            bucket["model_info"] = model_info


_IO_KINDS: Final = frozenset({"itpm", "otpm"})
_IO_TOKEN_TTL_SECONDS: Final = 60


class IoTakes:
    """The io tokens router-core took for an attempt it has not handed to the host yet. Router-core
    reserves them in cache steps before the attempt step, so a call cancelled in between would
    leave them held: the driver hands them back. Every io token write runs to completion whatever
    cancels the call, as the reservation it settles or refunds is already counted."""

    def __init__(self, usage: RouterUsage) -> None:
        self._usage: Final = usage
        self._held: tuple[tuple[UsageCounter, int], ...] = ()
        self._tracking = True

    def begin_attempt(self) -> None:
        self._held = ()
        self._tracking = True

    async def answer(
        self, raw: Mapping[str, object], answer: Callable[[Mapping[str, object]], Awaitable[object]]
    ) -> object:
        step: Final = CACHE_STEP.validate_python(raw)
        writes: Final = _io_writes(step)
        if not writes:
            return await answer(raw)
        writing: Final = asyncio.ensure_future(answer(raw))
        takes: Final = writes
        try:
            outcome: Final = await asyncio.shield(writing)
        except asyncio.CancelledError:
            held: Final = (*self._held, *takes) if self._tracking else ()
            _ = release_in_background(self._refund_once_written(writing, held))
            if self._tracking:
                self._held = ()
            raise
        if self._tracking:
            self._held = (*self._held, *takes)
        return outcome

    def handed_over(self) -> None:
        """The attempt step carries what router-core reserved: router-core or the host settles it now."""
        self._held = ()
        self._tracking = False

    def release(self) -> "asyncio.Task[None] | None":
        """The call was cancelled before router-core handed its reservation over."""
        held: Final = self._held
        self._held = ()
        self._tracking = False
        return release_in_background(_refund(self._usage, held)) if held else None

    async def _refund_once_written(
        self, writing: "asyncio.Future[object]", held: tuple[tuple[UsageCounter, int], ...]
    ) -> None:
        with contextlib.suppress(Exception):
            _ = await writing
        await _refund(self._usage, held)


def _io_writes(step: CacheStep) -> tuple[tuple[UsageCounter, int], ...]:
    match step:
        case AddLimitUsageStep(counter=counter, amount=amount) if counter.kind in _IO_KINDS:
            return ((counter.counter(), amount),)
        case AddLimitUsagesStep(increments=increments):
            return tuple((i.counter.counter(), i.amount) for i in increments if i.counter.kind in _IO_KINDS)
        case _:
            return ()


@with_service_target(ROUTER_USAGE_TARGET)
async def _refund(usage: RouterUsage, held: tuple[tuple[UsageCounter, int], ...]) -> None:
    for counter, amount in held:
        if amount:
            _ = await usage.increment(counter, -amount, _IO_TOKEN_TTL_SECONDS)
