"""
The Python host's half of a deployment's itpm/otpm (input/output tokens per minute) limits, which
router-core enforces: the token facts it sizes an attempt's reservation by, the input/output split a
response used, and the reservation a stream or a Responses websocket turn leaves on its request's
metadata until its usage is logged.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, MutableMapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from pydantic import BaseModel, ConfigDict

import litellm
from litellm import token_counter
from litellm._internal_context import with_service_target
from litellm._uuid import uuid
from litellm.constants import NO_MAX_TOKENS_TPM_RESERVATION_FRACTION
from litellm.litellm_core_utils.attempt_settlement import release_in_background
from litellm.litellm_core_utils.internal_call_metadata import (
    IO_TOKEN_RESERVATION_KEYS,
    ROUTER_IO_RESERVATION_KEY,
)
from litellm.litellm_core_utils.token_counter import deployment_openai_model, offload_token_count
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET, RouterUsage, UsageCounter
from litellm.types.responses.streaming_websocket import ResponsesClientWebSocket
from litellm.utils import get_utc_datetime

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    Span = _Span
else:
    Span = Any


RoutingArgsTTL: Final = 60


class _SettledReservations:
    """The ids of reservations settled within the counters' window, so a copy of a stash that outlives
    the dict it was claimed from (the logging object copies litellm_metadata) is never settled twice.
    Ids leave only once their window has passed, never to make room."""

    def __init__(self, window: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._window: Final = window
        self._clock: Final = clock
        self._expiries: Final[OrderedDict[str, float]] = OrderedDict()  # mutable-ok: pruned oldest first as ids expire
        self._lock: Final = threading.Lock()

    def claim(self, reservation_id: str) -> bool:
        with self._lock:
            now: Final = self._clock()
            while self._expiries and next(iter(self._expiries.values())) <= now:
                _ = self._expiries.popitem(last=False)
            if reservation_id in self._expiries:
                return False
            self._expiries[reservation_id] = now + self._window
            return True


_SETTLED_RESERVATIONS: Final = _SettledReservations(window=RoutingArgsTTL * 2)


def seconds_until_minute_reset() -> int:
    dt: Final = get_utc_datetime()
    return max(1, 60 - dt.second)


def get_deployment_io_token_limits(
    deployment: dict,
) -> tuple[int | None, int | None]:
    itpm = deployment.get("itpm")
    otpm = deployment.get("otpm")
    litellm_params: Final = deployment.get("litellm_params") or {}
    model_info: Final = deployment.get("model_info") or {}
    if itpm is None:
        itpm = litellm_params.get("itpm")
    if otpm is None:
        otpm = litellm_params.get("otpm")
    if itpm is None:
        itpm = model_info.get("itpm")
    if otpm is None:
        otpm = model_info.get("otpm")
    return itpm, otpm


def deployment_has_io_token_limits(deployment: dict) -> bool:
    itpm, otpm = get_deployment_io_token_limits(deployment)
    return itpm is not None or otpm is not None


def _served_model(deployment: object) -> str:
    params: Final = deployment.get("litellm_params") if is_str_keyed_mapping(deployment) else None
    served: Final = params.get("model") if is_str_keyed_mapping(params) else None
    return served if isinstance(served, str) else ""


def tokenizer_and_served_models(deployment: object) -> tuple[str, str]:
    served: Final = _served_model(deployment)
    return deployment_openai_model(deployment) or served, served


def estimate_input_tokens(request_kwargs: Mapping[str, Any] | None, model: str = "") -> int:
    if not request_kwargs:
        return 0
    messages: Final = request_kwargs.get("messages")
    prompt: Final = request_kwargs.get("prompt")
    input_text: Final = request_kwargs.get("input")
    # token_counter can raise from any of its tokenizer backends; this is a
    # best-effort estimate for the ITPM reservation and must never fail the
    # underlying request. Passing the deployment model name uses a model-specific
    # tokenizer when available, reducing the reservation over/under-estimate window
    # between pre-call and post-call reconcile.
    with contextlib.suppress(Exception):
        return max(0, int(token_counter(model=model, messages=messages, text=prompt or input_text)))
    return 0


def model_max_output_tokens(model_name: str) -> int | None:
    # litellm.get_model_info raises a bare Exception for an unrecognized model;
    # this lookup is a fallback default and must never fail the request.
    with contextlib.suppress(Exception):
        info: Final = litellm.get_model_info(model=model_name)
        model_max: Final = info.get("max_output_tokens")
        if model_max is not None:
            return max(0, int(model_max))
    return None


_CHAT_OUTPUT_CAP_KEYS: Final = ("max_tokens", "max_completion_tokens")
_RESPONSES_OUTPUT_CAP_KEYS: Final = ("max_output_tokens",)
_OUTPUT_CAP_KEYS: Final = _CHAT_OUTPUT_CAP_KEYS + _RESPONSES_OUTPUT_CAP_KEYS


def explicit_max_tokens(
    request_kwargs: Mapping[str, object] | None, cap_keys: tuple[str, ...] = _OUTPUT_CAP_KEYS
) -> int | None:
    if not request_kwargs:
        return None
    explicit: Final = next(
        (request_kwargs[key] for key in cap_keys if request_kwargs.get(key) is not None),
        None,
    )
    match explicit:
        case int() | float() | str():
            return max(0, int(explicit))
        case _:
            return None


def _as_mutable_mapping(value: object) -> MutableMapping[str, object] | None:
    """``value`` when it is a dict, else ``None``."""
    return value if isinstance(value, dict) else None


def _reservation_channels(kwargs: Mapping[str, object] | None) -> tuple[object, ...]:
    """
    Places a reservation may live, in priority order: the top-level metadata
    channels win over litellm_params.metadata (so a top-level stash is never
    shadowed), which win over the standard_logging_object copy.
    """
    if not isinstance(kwargs, dict):
        return ()
    top_level: Final = (kwargs.get("metadata"), kwargs.get("litellm_metadata"))
    litellm_params: Final = _as_mutable_mapping(kwargs.get("litellm_params"))
    from_params: Final = (
        () if litellm_params is None else (litellm_params.get("metadata"), litellm_params.get("litellm_metadata"))
    )
    standard_logging_object: Final = _as_mutable_mapping(kwargs.get("standard_logging_object"))
    from_logging_object: Final = () if standard_logging_object is None else (standard_logging_object.get("metadata"),)
    return top_level + from_params + from_logging_object


def strip_reservation_keys(kwargs: Mapping[str, object] | None) -> None:
    """Drop any reservation a caller wrote on the request's metadata: only router-core's own may
    settle against a counter."""
    _clear_reservation_from_kwargs(kwargs)


def _clear_reservation_from_kwargs(kwargs: Mapping[str, object] | None) -> None:
    """
    Remove the stashed reservation so a retry on a different (e.g. non-IO)
    deployment does not re-process the already-reconciled/refunded reservation.
    """
    for channel in _reservation_channels(kwargs):
        channel_dict = _as_mutable_mapping(channel)
        if channel_dict is not None:
            for key in IO_TOKEN_RESERVATION_KEYS:
                channel_dict.pop(key, None)


@with_service_target(ROUTER_USAGE_TARGET)
async def _async_increment_all(usage: RouterUsage, increments: tuple[tuple[UsageCounter, int], ...]) -> None:
    for counter, delta in increments:
        await usage.increment(counter, delta, RoutingArgsTTL)


def build_io_token_rate_limit_headers(
    *,
    itpm_limit: int | None,
    otpm_limit: int | None,
    current_itpm: int | None,
    current_otpm: int | None,
) -> dict[str, int]:
    headers: Final[dict[str, int]] = {}
    reset: Final = seconds_until_minute_reset()
    if itpm_limit is not None:
        usage = current_itpm or 0
        headers["x-ratelimit-limit-input-tokens"] = itpm_limit
        headers["x-ratelimit-remaining-input-tokens"] = max(0, itpm_limit - usage)
        headers["x-ratelimit-reset-input-tokens"] = reset
    if otpm_limit is not None:
        usage = current_otpm or 0
        headers["x-ratelimit-limit-output-tokens"] = otpm_limit
        headers["x-ratelimit-remaining-output-tokens"] = max(0, otpm_limit - usage)
        headers["x-ratelimit-reset-output-tokens"] = reset
    return headers


_LARGEST_COUNT: Final = 2**64 - 1


def _clamped(tokens: int | None) -> int | None:
    """A cap past what router-core counts in is still past every limit: router-core refuses it."""
    return None if tokens is None else min(tokens, _LARGEST_COUNT)


def _io_token_facts(
    deployment: Mapping[str, object], request: Mapping[str, object], estimated_input: int
) -> Mapping[str, object]:
    _, served_model = tokenizer_and_served_models(deployment)
    return MappingProxyType(
        {
            "input_tokens": min(estimated_input, _LARGEST_COUNT),
            "requested_output": _clamped(explicit_max_tokens(request)),
            "responses": "input" in request and "messages" not in request,
            "catalog_max_output": model_max_output_tokens(served_model) if served_model else None,
            "output_share": NO_MAX_TOKENS_TPM_RESERVATION_FRACTION,
        }
    )


async def async_io_token_facts(deployment: Mapping[str, object], request: Mapping[str, object]) -> Mapping[str, object]:
    """What router-core sizes an attempt's itpm/otpm reservation by (``IoTokenFacts``)."""
    tokenizer_model, _ = tokenizer_and_served_models(deployment)
    estimated: Final = await offload_token_count(estimate_input_tokens)(request, model=tokenizer_model)
    return _io_token_facts(deployment, request, estimated)


def io_token_facts(deployment: Mapping[str, object], request: Mapping[str, object]) -> Mapping[str, object]:
    """``async_io_token_facts`` on a sync call."""
    tokenizer_model, _ = tokenizer_and_served_models(deployment)
    return _io_token_facts(deployment, request, estimate_input_tokens(request, model=tokenizer_model))


def turn_input_tokens(deployment: Mapping[str, object], turn_params: Mapping[str, object] | None) -> int:
    """A Responses websocket turn's input on ``deployment``'s tokenizer: none for a turn that generates nothing."""
    tokenizer_model, _ = tokenizer_and_served_models(deployment)
    turn_input: Final = (
        MappingProxyType({"input": turn_params.get("input")})
        if turn_params and turn_params.get("generate") is not False
        else None
    )
    return min(estimate_input_tokens(turn_input, model=tokenizer_model), _LARGEST_COUNT)


async def async_turn_input_tokens(deployment: Mapping[str, object], turn_params: Mapping[str, object] | None) -> int:
    """``turn_input_tokens`` off the event loop."""
    return await offload_token_count(turn_input_tokens)(deployment, turn_params)


async def async_socket_opening_facts(
    deployment: Mapping[str, object], request: Mapping[str, object]
) -> Mapping[str, object]:
    """The facts a Responses websocket opening is admitted by: its first turn's input."""
    return MappingProxyType(
        {
            "input_tokens": await async_turn_input_tokens(deployment, request),
            "requested_output": None,
            "responses": True,
            "catalog_max_output": None,
            "output_share": NO_MAX_TOKENS_TPM_RESERVATION_FRACTION,
            "opens_socket": True,
        }
    )


def opens_new_socket(request: Mapping[str, object]) -> bool:
    """A Responses websocket's first turn, which no earlier response continues."""
    return (
        isinstance(request.get("websocket"), ResponsesClientWebSocket)
        and isinstance(request.get("first_message"), str)
        and not request.get("previous_response_id")
    )


def router_turn_stash(reservation: object) -> Mapping[str, object]:
    """The metadata a turn admitted against ``reservation`` carries until its usage is logged."""
    if reservation is None:
        return MappingProxyType({})
    return MappingProxyType({ROUTER_IO_RESERVATION_KEY: {"id": uuid.uuid4().hex, "reservation": reservation}})


class _RouterTaken(BaseModel):
    model_config = ConfigDict(frozen=True)
    counter: Mapping[str, str]
    tokens: int


class _RouterReservation(BaseModel):
    """Router-core's ``IoReservation``, as an attempt step carries it."""

    model_config = ConfigDict(frozen=True)
    input: _RouterTaken | None = None
    output: _RouterTaken | None = None


def release_router_reservation(usage: RouterUsage, reservation: object) -> asyncio.Task[None] | None:
    """Hand back what router-core reserved for an attempt the host saw cancelled: router-core never
    sees that attempt end."""
    if reservation is None:
        return None
    parsed: Final = _RouterReservation.model_validate(reservation)
    refunds: Final = tuple(
        (
            UsageCounter(
                "global_router",
                taken.counter["deployment_id"],
                taken.counter["model"],
                taken.counter["window"],
                "itpm" if taken.counter["kind"] == "itpm" else "otpm",
            ),
            -taken.tokens,
        )
        for taken in (parsed.input, parsed.output)
        if taken is not None and taken.tokens
    )
    return release_in_background(_async_increment_all(usage, refunds)) if refunds else None


class _RouterStash(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    reservation: Mapping[str, object]


def stash_router_reservation(kwargs: Mapping[str, object], channel: str, reservation: object) -> None:
    """Leave router-core's reservation of a socket's first turn on the request's metadata, where the
    turn's usage recorder settles it once the turn finishes."""
    metadata: Final = _as_mutable_mapping(kwargs.get(channel))
    if reservation is None or metadata is None:
        return
    metadata[ROUTER_IO_RESERVATION_KEY] = {"id": uuid.uuid4().hex, "reservation": reservation}


def claim_router_reservation(kwargs: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """Take the reservation a socket turn carries, so nothing else settles it: every copy of the
    stash goes, and a copy that outlived the dict it was claimed from settles nothing."""
    stashes: Final = tuple(
        channel[ROUTER_IO_RESERVATION_KEY]
        for channel in map(_as_mutable_mapping, _reservation_channels(kwargs))
        if channel is not None and ROUTER_IO_RESERVATION_KEY in channel
    )
    for channel in map(_as_mutable_mapping, _reservation_channels(kwargs)):
        if channel is not None:
            _ = channel.pop(ROUTER_IO_RESERVATION_KEY, None)
    if not stashes:
        return None
    stash: Final = _RouterStash.model_validate(stashes[0])
    return stash.reservation if _SETTLED_RESERVATIONS.claim(stash.id) else None
