"""
A deployment's ``max_parallel_requests`` slot on the Rust router core (``_deployment_slot`` and
``_get_client(client_type="max_parallel_requests")``): the attempt holds one of the deployment's
slots around its provider call. Chat, text completion, and Responses streams keep it until they end,
close, or fall back. A streamed speech response keeps it until its audio ends. A caller arriving while
every slot is taken gets a 429, which the core records as that attempt's failure.

The limit object is the one the Python router caches (``MaxParallelRequestsLimit``), kept in the
core's routing cache under the same key, so its in-flight count is shared by every attempt.
"""

import contextlib
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Final

import httpx

from litellm._internal_context import with_service_target
from litellm.litellm_core_utils.on_end_byte_stream import OnEndAsyncByteStream, StreamEnd
from litellm.router_rust.invoke.shaping import ROUTER_CLIENTS_TARGET, as_dict

if TYPE_CHECKING:
    from litellm.router_rust.invoke.endpoints import EndpointCore, Plan
    from litellm.router_utils.client_initalization_utils import MaxParallelRequestsLimit

_ACTIVE_LIMITS_BY_CACHE: Final[
    weakref.WeakKeyDictionary[object, weakref.WeakValueDictionary[str, "MaxParallelRequestsLimit"]]
] = weakref.WeakKeyDictionary()


def _active_limits_for(cache: object) -> weakref.WeakValueDictionary[str, "MaxParallelRequestsLimit"]:
    limits: Final = _ACTIVE_LIMITS_BY_CACHE.get(cache)
    if limits is not None:
        return limits
    created: Final = weakref.WeakValueDictionary[str, "MaxParallelRequestsLimit"]()
    _ACTIVE_LIMITS_BY_CACHE[cache] = created
    return created

# The attempt helpers that run inside `_deployment_slot` (`_acompletion` holds the same slot
# itself). Sync helpers, rerank, moderation and the search helper hold none.
_SLOTTED_KINDS: Final = frozenset(
    {
        "chat",
        "text",
        "embedding",
        "image",
        "transcription",
        "speech",
        "adapter",
        "generic",
        "batch",
        "cancel_batch",
        "vector_store_create",
    }
)


def _slot_counter(
    core: "EndpointCore", deployment: Mapping[str, object], kwargs: Mapping[str, object]
) -> "MaxParallelRequestsLimit | None":
    """The deployment's cached counter, following its current setting. A deployment whose limit was
    removed keeps its counter with no limit, so a limit set again still counts the requests running."""
    from litellm.litellm_core_utils.core_helpers import get_parent_otel_span_from_kwargs
    from litellm.router_utils.client_initalization_utils import MaxParallelRequestsLimit
    from litellm.utils import calculate_max_parallel_requests

    model_id: Final = as_dict(deployment.get("model_info")).get("id")
    key: Final = f"{model_id}_max_parallel_requests_client"
    span: Final = get_parent_otel_span_from_kwargs(dict(kwargs))
    cache: Final = core.routing_cache
    params: Final = as_dict(deployment.get("litellm_params"))
    calculated: Final = calculate_max_parallel_requests(
        rpm=params.get("rpm"),  # pyright: ignore[reportArgumentType]  # the configured value, as the Python router reads it
        max_parallel_requests=params.get("max_parallel_requests"),  # pyright: ignore[reportArgumentType]  # same
        tpm=params.get("tpm"),  # pyright: ignore[reportArgumentType]  # same
        default_max_parallel_requests=core.endpoints.default_max_parallel_requests,  # pyright: ignore[reportArgumentType]  # the setting as given, as the Python router passes it
    )
    model_group: Final = str(deployment.get("model_name", ""))
    cached: Final[object] = cache.get_cache(key=key, local_only=True, parent_otel_span=span)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportArgumentType]  # the cache holds untyped values
    active_limits: Final = _active_limits_for(cache)
    existing: Final = cached if isinstance(cached, MaxParallelRequestsLimit) else active_limits.get(key)
    if existing is not None:
        existing.max_parallel_requests = calculated or None
        existing.model_group = model_group
        active_limits[key] = existing
        if cached is None:
            cache.set_cache(  # pyright: ignore[reportUnknownMemberType]  # the routing cache
                key=key,
                value=existing,
                local_only=True,
                ttl=float("inf"),
            )
        return existing
    if not calculated:
        return None
    limit: Final = MaxParallelRequestsLimit(
        max_parallel_requests=calculated, model_id=str(model_id), model_group=model_group
    )
    active_limits[key] = limit
    cache.set_cache(  # pyright: ignore[reportUnknownMemberType]  # the routing cache
        key=key,
        value=limit,
        local_only=True,
        ttl=float("inf"),
    )
    return limit


@with_service_target(ROUTER_CLIENTS_TARGET)
def max_parallel_requests_limit(
    core: "EndpointCore", deployment: Mapping[str, object], kwargs: Mapping[str, object]
) -> object:
    """`_get_client(client_type="max_parallel_requests")`: the cached limit, built on first use
    (`InitalizeCachedClient.set_max_parallel_requests_client`), or None for a deployment without one."""
    counter: Final = _slot_counter(core, deployment, kwargs)
    return None if counter is None or counter.max_parallel_requests is None else counter


@with_service_target(ROUTER_CLIENTS_TARGET)
def _current_slot_counter(
    core: "EndpointCore", deployment: Mapping[str, object], kwargs: Mapping[str, object]
) -> "MaxParallelRequestsLimit | None":
    """The counter under the deployment's settings as the registry holds them now, since an attempt
    can reach its slot after the deployment it selected was updated."""
    model_id: Final = as_dict(deployment.get("model_info")).get("id")
    current: Final = core.registry().deployment_dict(model_id) if isinstance(model_id, str) else None
    return _slot_counter(core, deployment if current is None else current, kwargs)


def enter_deployment_slot(
    core: "EndpointCore", plan: "Plan", deployment: Mapping[str, object], kwargs: Mapping[str, object]
) -> contextlib.AbstractContextManager[contextlib.ExitStack | None]:
    if plan.sync or plan.kind not in _SLOTTED_KINDS:
        return contextlib.nullcontext()
    counter: Final = _current_slot_counter(core, deployment, kwargs)
    if counter is None:
        return contextlib.nullcontext()
    slot: Final = contextlib.ExitStack()
    slot.enter_context(counter)
    return slot


def deployment_slot(
    core: "EndpointCore", deployment: Mapping[str, object], kwargs: Mapping[str, object]
) -> contextlib.ExitStack:
    """`_deployment_slot` outside a plan's attempt (a file created on every deployment)."""
    slot: Final = contextlib.ExitStack()
    counter: Final = _current_slot_counter(core, deployment, kwargs)
    if counter is not None:
        slot.enter_context(counter)
    return slot


def hold_slot_until_closed(
    response: object,
    attempt_slot: contextlib.ExitStack,
    on_end: Callable[[StreamEnd], None],
    release_attempt: Callable[[], Awaitable[None]] | None = None,
) -> bool:
    """Whether ``response`` took the attempt's slot. A body already in hand leaves the slot with the
    attempt. A body still arriving from the provider takes it, or the deployment's
    max_parallel_requests would only bound how many responses can start: it is held until the body
    is read to the end, the read fails, or the response is closed, and ``on_end`` runs then."""
    raw: Final = getattr(response, "response", None)
    if (
        not isinstance(raw, httpx.Response)
        or raw.is_stream_consumed
        or not isinstance(raw.stream, httpx.AsyncByteStream)
    ):
        return False
    held: Final = attempt_slot.pop_all()

    async def release(end: StreamEnd) -> None:
        try:
            try:
                if not raw.is_closed:
                    await raw.aclose()
            finally:
                held.close()
                on_end(end)
        finally:
            if release_attempt is not None:
                await release_attempt()

    raw.stream = OnEndAsyncByteStream(raw.stream, map_error=lambda error: error, on_end=release)
    return True


__all__ = ["deployment_slot", "enter_deployment_slot", "hold_slot_until_closed", "max_parallel_requests_limit"]
