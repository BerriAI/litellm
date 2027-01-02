"""
Separate ITPM/OTPM (input/output tokens per minute) deployment rate limits.

- Pre-call: atomically reserve estimated_input against ITPM and max_tokens against OTPM; a request
  without max_tokens reserves the model's max output, capped at a fraction of the OTPM limit
- Post-call: reconcile ITPM to actual input tokens and OTPM to actual output tokens
- Cached prompt-read tokens are excluded from ITPM post-call accounting
- weighted_tpm is one budget for both: it reserves estimated_input + max_tokens, then counts actual
  input tokens + output_token_weight x actual output tokens

Used by ModelRateLimitingCheck when a deployment sets itpm/otpm/weighted_tpm.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
from itertools import zip_longest
from types import MappingProxyType
from typing import Annotated, Any, Final

import httpx
from pydantic import Field, TypeAdapter, ValidationError

import litellm
from litellm import token_counter
from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm._uuid import uuid
from litellm.constants import IMAGE_CALL_TYPES, NO_MAX_TOKENS_TPM_RESERVATION_FRACTION
from litellm.litellm_core_utils.attempt_settlement import current_attempt_id, release_in_background, released
from litellm.litellm_core_utils.core_helpers import as_str_mapping, coerce_token_limit
from litellm.litellm_core_utils.internal_call_metadata import (
    IO_TOKEN_ATTEMPT_KEY,
    IO_TOKEN_RESERVATION_ID_KEY,
    IO_TOKEN_RESERVATION_KEYS,
    ITPM_COUNTER_KEY,
    ITPM_RESERVED_KEY,
    OTPM_COUNTER_KEY,
    OTPM_RESERVED_KEY,
    OUTPUT_TOKEN_WEIGHT_KEY,
    WTPM_COUNTER_KEY,
    WTPM_RESERVED_KEY,
)
from litellm.litellm_core_utils.token_counter import deployment_openai_model, offload_token_count
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.redis.stores.router_usage import MAX_INCREMENT, ROUTER_USAGE_TARGET, RouterUsage, UsageCounter
from litellm.redis.stores.router_usage.types import CounterKind
from litellm.types.router import RouterErrors
from litellm.types.utils import Usage
from litellm.utils import get_utc_datetime

_MODEL_INFO_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_STASHED_COUNTER: Final[TypeAdapter[UsageCounter]] = TypeAdapter(UsageCounter)
_OUTPUT_TOKEN_WEIGHT: Final[TypeAdapter[float]] = TypeAdapter(Annotated[float, Field(gt=0, allow_inf_nan=False)])
_DEFAULT_OUTPUT_TOKEN_WEIGHT: Final = 1.0
_FAILED_ATTEMPT_USAGES: Final = TypeAdapter(tuple[tuple[Usage, float], ...])
_FAILED_ATTEMPT_DEPLOYMENTS: Final = TypeAdapter(tuple[str | None, ...])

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


@dataclass(frozen=True, slots=True)
class _IoTokenRateLimitRequest:
    kwargs: dict[str, object] | None
    opens_responses_socket: bool
    metadata_channel: str


_io_token_rate_limit_request: Final[contextvars.ContextVar[_IoTokenRateLimitRequest | None]] = contextvars.ContextVar(
    "io_token_rate_limit_request",
    default=None,
)


def set_io_token_rate_limit_request_kwargs(
    kwargs: dict[str, object] | None,
    store_in_context: bool = True,
    *,
    opens_responses_socket: bool = False,
    metadata_channel: str,
) -> None:
    # The reservation sentinels are server-only, but `metadata` is caller
    # controlled on proxy requests. Strip any client-supplied copies here (this
    # runs before the router stashes its own reservation) so a forged
    # reservation can't drive the post-call reconcile/refund against an
    # arbitrary counter and bypass the configured limits.
    _clear_reservation_from_kwargs(kwargs)
    # The context slot pins the entire request kwargs (messages included) for
    # the lifetime of the surrounding context, which outlives the request when
    # the context is captured by pooled resources (e.g. a redis connection
    # created mid-request). Only deployments with io token limits read it, so for
    # every other deployment overwrite the slot with None instead of the
    # kwargs; overwriting (rather than skipping) also releases a previous
    # request's kwargs when a context is reused.
    _io_token_rate_limit_request.set(
        _IoTokenRateLimitRequest(kwargs, opens_responses_socket, metadata_channel) if store_in_context else None
    )


def get_io_token_rate_limit_request_kwargs() -> dict[str, object] | None:
    request: Final = _io_token_rate_limit_request.get()
    return None if request is None else request.kwargs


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


def _deployment_setting(deployment: Mapping[str, object], key: str) -> object:
    sections: Final = (deployment, deployment.get("litellm_params"), deployment.get("model_info"))
    configured: Final = (section.get(key) for section in sections if is_str_keyed_mapping(section))
    return next((value for value in configured if value is not None), None)


def get_deployment_weighted_tpm(deployment: dict) -> int | None:
    return coerce_token_limit(_deployment_setting(deployment, "weighted_tpm"))


@lru_cache(maxsize=1024)
def _warn_once_of_rejected_output_token_weight(deployment_id: str, rejected_type: str) -> None:
    verbose_router_logger.warning(
        "Deployment '%s' sets an output_token_weight that is not a finite number greater than 0 (type %s); "
        "its weighted_tpm budget counts output tokens once",
        deployment_id,
        rejected_type,
    )


def _output_token_weight(deployment: Mapping[str, object], deployment_id: str) -> float:
    configured: Final = _deployment_setting(deployment, "output_token_weight")
    if configured is None:
        return _DEFAULT_OUTPUT_TOKEN_WEIGHT
    try:
        return _OUTPUT_TOKEN_WEIGHT.validate_python(configured)
    except ValidationError:
        _warn_once_of_rejected_output_token_weight(deployment_id, type(configured).__name__)
        return _DEFAULT_OUTPUT_TOKEN_WEIGHT


def deployment_has_io_token_limits(deployment: dict) -> bool:
    itpm, otpm = get_deployment_io_token_limits(deployment)
    return itpm is not None or otpm is not None or get_deployment_weighted_tpm(deployment) is not None


_IO_TOKEN_LIMIT_KEYS: Final = frozenset({"itpm", "otpm", "weighted_tpm", "output_token_weight"})
_IO_TOKEN_LIMIT_SECTIONS: Final = frozenset({"litellm_params", "model_info"})


def without_io_token_limits(deployment: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: _without_io_token_limit_keys(value) if key in _IO_TOKEN_LIMIT_SECTIONS else value
        for key, value in deployment.items()
        if key not in _IO_TOKEN_LIMIT_KEYS
    }


def _without_io_token_limit_keys(section: object) -> object:
    if not is_str_keyed_mapping(section):
        return section
    return {key: value for key, value in section.items() if key not in _IO_TOKEN_LIMIT_KEYS}


@dataclass(frozen=True, slots=True)
class _LimitedCounter:
    counter: UsageCounter
    limit: int
    label: str


def _limited_counters(deployment: Mapping[str, object], minute: str) -> tuple[_LimitedCounter, ...]:
    model_info: Final = deployment.get("model_info")
    model_id: Final = model_info.get("id") if is_str_keyed_mapping(model_info) else None
    deployment_name: Final = _served_model(deployment)
    # Without both a deployment id and model name the key would collapse to a
    # shared "None:None" bucket across misconfigured deployments, so bail out.
    if model_id is None or not deployment_name:
        return ()
    configured: Final = dict(deployment)
    itpm, otpm = get_deployment_io_token_limits(configured)
    limits: Final[tuple[tuple[CounterKind, int | None, str], ...]] = (
        ("itpm", itpm, "ITPM"),
        ("otpm", otpm, "OTPM"),
        ("wtpm", get_deployment_weighted_tpm(configured), "Weighted TPM"),
    )
    return tuple(
        _LimitedCounter(UsageCounter("global_router", f"{model_id}", deployment_name, minute, kind), limit, label)
        for kind, limit, label in limits
        if limit is not None
    )


def _served_model(deployment: object) -> str:
    params: Final = deployment.get("litellm_params") if is_str_keyed_mapping(deployment) else None
    served: Final = params.get("model") if is_str_keyed_mapping(params) else None
    return served if isinstance(served, str) else ""


def _tokenizer_and_served_models(deployment: object) -> tuple[str, str]:
    served: Final = _served_model(deployment)
    return deployment_openai_model(deployment) or served, served


def _estimate_input_tokens(request_kwargs: Mapping[str, Any] | None, model: str = "") -> int:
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


def _model_max_output_tokens(model_name: str) -> int | None:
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


def _explicit_max_tokens(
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


def _sent_deployment_cap_keys(request_kwargs: Mapping[str, object] | None) -> tuple[str, ...]:
    is_responses_request: Final = (
        request_kwargs is not None and "input" in request_kwargs and "messages" not in request_kwargs
    )
    return _RESPONSES_OUTPUT_CAP_KEYS if is_responses_request else _CHAT_OUTPUT_CAP_KEYS


def _deployment_output_cap(request_kwargs: Mapping[str, object] | None, deployment: Mapping[str, object]) -> int | None:
    params: Final = deployment.get("litellm_params")
    return (
        _explicit_max_tokens(params, _sent_deployment_cap_keys(request_kwargs))
        if is_str_keyed_mapping(params)
        else None
    )


def _default_otpm_reservation(deployment: Mapping[str, object], model_name: str, otpm_limit: int) -> int:
    model_info: Final[object] = deployment.get("model_info")
    configured_model_max: Final = (
        coerce_token_limit(_MODEL_INFO_ADAPTER.validate_python(model_info).get("max_output_tokens"))
        if isinstance(model_info, Mapping)
        else None
    )
    model_max: Final = (
        max(0, configured_model_max)
        if configured_model_max is not None
        else _model_max_output_tokens(model_name)
        if model_name
        else None
    )
    share_of_limit: Final = max(1, int(otpm_limit * NO_MAX_TOKENS_TPM_RESERVATION_FRACTION))
    return min(4096 if model_max is None else model_max, share_of_limit)


def _otpm_reservation(
    request_kwargs: Mapping[str, object] | None,
    deployment: Mapping[str, object],
    model_name: str,
    otpm_limit: int,
) -> int:
    from_request: Final = _explicit_max_tokens(request_kwargs)
    if from_request is not None:
        return from_request
    default: Final = _default_otpm_reservation(deployment, model_name, otpm_limit)
    from_deployment: Final = _deployment_output_cap(request_kwargs, deployment)
    return default if from_deployment is None else min(from_deployment, default)


def _weighted_output_reservation(
    request_kwargs: Mapping[str, object] | None,
    deployment: Mapping[str, object],
    model_name: str,
    weighted_tpm_limit: int,
) -> int:
    """The output cap the provider is sent, which a deployment cap sets in full when the request sets none."""
    from_request: Final = _explicit_max_tokens(request_kwargs)
    sent: Final = from_request if from_request is not None else _deployment_output_cap(request_kwargs, deployment)
    return sent if sent is not None else _default_otpm_reservation(deployment, model_name, weighted_tpm_limit)


TPM_COUNTS_CACHED_TOKENS_KEY: Final = "tpm_counts_cached_tokens"


def _usage_field(container: object, name: str) -> object:
    if is_str_keyed_mapping(container):
        return container.get(name)
    return getattr(container, name, None)


def _cached_prompt_tokens(usage: object) -> int:
    reported: Final = (
        _usage_field(_usage_field(usage, "prompt_tokens_details"), "cached_tokens"),
        _usage_field(_usage_field(usage, "input_tokens_details"), "cached_tokens"),
        _usage_field(usage, "cache_read_input_tokens"),
    )
    return next(
        (int(tokens) for tokens in reported if isinstance(tokens, int | float) and 0 < tokens < float("inf")), 0
    )


def model_info_with_tpm_counts_cached_tokens(
    deployment_params: Mapping[str, object],
    model_info: Mapping[str, object],
) -> Mapping[str, object]:
    configured: Final = {key: value for key, value in model_info.items() if key != TPM_COUNTS_CACHED_TOKENS_KEY}
    if deployment_params.get(TPM_COUNTS_CACHED_TOKENS_KEY) is False:
        return {**configured, TPM_COUNTS_CACHED_TOKENS_KEY: False}
    return configured


def carries_tpm_counts_cached_tokens(metadata: object) -> bool:
    return _usage_field(_usage_field(metadata, "model_info"), TPM_COUNTS_CACHED_TOKENS_KEY) is not None


def _cache_reads_every_report_agrees_on(usage: object) -> int:
    reported: Final = tuple(
        tokens
        for tokens in (
            _usage_field(_usage_field(usage, "prompt_tokens_details"), "cached_tokens"),
            _usage_field(_usage_field(usage, "input_tokens_details"), "cached_tokens"),
            _usage_field(usage, "cache_read_input_tokens"),
        )
        if tokens is not None
    )
    counts: Final = tuple(
        int(tokens)
        for tokens in reported
        if isinstance(tokens, int | float) and not isinstance(tokens, bool) and 0 <= tokens < float("inf")
    )
    return min(counts) if counts and len(counts) == len(reported) else 0


def _prompt_tokens_holding_cache_reads(usage: object) -> object:
    prompt_tokens: Final = _usage_field(usage, "prompt_tokens")
    if prompt_tokens is not None or _usage_field(usage, "input_tokens_details") is None:
        return prompt_tokens
    return _usage_field(usage, "input_tokens")


def _cache_reads_of(reported_usage: object) -> int:
    usage: Final = _readable_openai_shaped_usage(reported_usage)
    cached: Final = _cache_reads_every_report_agrees_on(usage)
    prompt_tokens: Final = _prompt_tokens_holding_cache_reads(usage)
    if isinstance(prompt_tokens, int | float) and cached > prompt_tokens:
        return 0
    return cached if _total_holds_the_prompt(usage, prompt_tokens) else 0


def cache_read_tokens(kwargs: Mapping[str, object], response_obj: object) -> int:
    logged: Final = _usage_field(_usage_field(kwargs.get("standard_logging_object"), "metadata"), "usage_object")
    if logged is None:
        return _cache_reads_of(_extract_response_usage(response_obj))
    carried: Final = sum(_cache_reads_of(usage) for usage, _ in _failed_attempts_left_off_this_deployment(kwargs))
    return max(0, _cache_reads_of(logged) - carried)


def _readable_openai_shaped_usage(usage: object) -> object:
    try:
        return _openai_shaped_usage(usage)
    except (TypeError, ValueError):
        return None


def _token_count(usage: object, *fields: str) -> int | None:
    return next(
        (tokens for tokens in (_usage_field(usage, field) for field in fields) if type(tokens) is int and tokens >= 0),
        None,
    )


def _total_holds_the_prompt(usage: object, prompt_tokens: object) -> bool:
    total: Final = _token_count(usage, "total_tokens")
    output: Final = _token_count(usage, "completion_tokens", "output_tokens")
    prompt: Final = _token_count({"prompt_tokens": prompt_tokens}, "prompt_tokens")
    if total is None or output is None or prompt is None:
        return False
    return total >= prompt + output


def _leaves_cache_reads_out(model_info: object) -> bool:
    return _usage_field(model_info, TPM_COUNTS_CACHED_TOKENS_KEY) is False


def _counted_when_they_failed(fields: Mapping[str, object]) -> bool:
    return fields.get("call_type") in IMAGE_CALL_TYPES


def _failed_attempts_left_off_this_deployment(kwargs: object) -> tuple[tuple[Usage, float], ...]:
    fields: Final = as_str_mapping(kwargs) or {}
    carried: Final = _FAILED_ATTEMPT_USAGES.validate_python(fields.get("failed_attempts_billed_on_success", ()))
    if _counted_when_they_failed(fields):
        return carried
    served_by: Final = _FAILED_ATTEMPT_DEPLOYMENTS.validate_python(
        fields.get("failed_attempt_deployments_billed_on_success", ())
    )
    counting: Final = _usage_field(fields.get("standard_logging_object"), "model_id")
    return tuple(
        attempt
        for attempt, deployment in zip_longest(carried, served_by[: len(carried)])
        if attempt is not None and (deployment is None or deployment != str(counting))
    )


def failed_attempt_tokens_left_off_this_deployment(kwargs: object) -> int:
    return sum(usage.total_tokens for usage, _ in _failed_attempts_left_off_this_deployment(kwargs))


def deployment_tpm_tokens(kwargs: Mapping[str, object], response_obj: object, total_tokens: int) -> int:
    litellm_params: Final = kwargs.get("litellm_params")
    counted_id: Final = _usage_field(kwargs.get("standard_logging_object"), "model_id")
    attempt_model_infos: Final = (
        _usage_field(_usage_field(litellm_params, "litellm_metadata"), "model_info"),
        _usage_field(_usage_field(litellm_params, "metadata"), "model_info"),
    )
    if counted_id is None or not any(
        _usage_field(info, "id") == counted_id and _leaves_cache_reads_out(info) for info in attempt_model_infos
    ):
        return total_tokens
    return max(0, total_tokens - cache_read_tokens(kwargs, response_obj))


def response_tpm_tokens(kwargs: Mapping[str, object], response_obj: object, total_tokens: int) -> int:
    if not _leaves_cache_reads_out(_usage_field(kwargs.get("litellm_params"), "model_info")):
        return total_tokens
    return max(0, total_tokens - cache_read_tokens({}, response_obj))


def _get_usage_tokens(usage: object) -> tuple[int, int, int]:
    if usage is None:
        return 0, 0, 0
    if hasattr(usage, "prompt_tokens") or hasattr(usage, "input_tokens"):
        prompt = int(getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0)
        return prompt, completion, _cached_prompt_tokens(usage)
    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        return prompt, completion, _cached_prompt_tokens(usage)
    return 0, 0, 0


def _extract_response_usage(response_obj: object) -> object:
    response: Final = _as_mutable_mapping(response_obj)
    if response is not None:
        return response.get("usage")
    return getattr(response_obj, "usage", None)


def _openai_shaped_usage(usage: object) -> object:
    if isinstance(usage, dict) and litellm.AnthropicConfig.is_anthropic_usage_object(usage):
        return litellm.AnthropicConfig().calculate_usage(usage_object=usage, reasoning_content=None)
    return usage


def _usage_is_present(usage: object) -> bool:
    """
    True only if usage carries an actual input/output breakdown.

    ``total_tokens`` alone is deliberately excluded: ``_get_usage_tokens`` has
    no way to split a bare total into input vs. output, so treating it as
    "present" would resolve to (0, 0) and refund the full reservation as if
    zero tokens were used.
    """
    if usage is None:
        return False
    fields: Final = ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens")
    if isinstance(usage, dict):
        return any(key in usage for key in fields)
    return any(hasattr(usage, key) for key in fields)


def _resolve_reconcile_usage_tokens(
    kwargs: Mapping[str, object] | None,
    response_obj: object,
) -> tuple[int, int, bool]:
    """
    Resolve billable input and output tokens for post-call reconcile.

    Prefer the response usage object; fall back to standard_logging_object token
    fields. When usage cannot be resolved, return ``usage_resolved=False`` so
    callers keep the pre-call reservation instead of refunding it as zero usage.
    """
    usage: Final = _openai_shaped_usage(_extract_response_usage(response_obj))
    if _usage_is_present(usage):
        prompt_tokens, completion_tokens, cached_tokens = _get_usage_tokens(usage)
        return max(0, prompt_tokens - cached_tokens), completion_tokens, True

    if isinstance(kwargs, dict):
        standard_logging_object: Final = kwargs.get("standard_logging_object")
        if isinstance(standard_logging_object, dict):
            prompt_tokens = int(standard_logging_object.get("prompt_tokens") or 0)
            completion_tokens = int(standard_logging_object.get("completion_tokens") or 0)
            logged_usage: Final = _usage_field(
                _usage_field(kwargs.get("standard_logging_object"), "metadata"), "usage_object"
            )
            logged_cached_tokens: Final = _cached_prompt_tokens(logged_usage)
            # Same rationale as _usage_is_present: a bare total_tokens with no
            # prompt/completion breakdown can't be split, so it isn't treated
            # as resolved usage - the reservation is kept instead of refunded.
            if prompt_tokens or completion_tokens:
                return max(0, prompt_tokens - logged_cached_tokens), completion_tokens, True

    return 0, 0, False


@dataclass(frozen=True, slots=True)
class _Hold:
    """What one attempt takes from one counter before it is sent."""

    limited: _LimitedCounter
    tokens: int


def _planned_holds(
    deployment: Mapping[str, object], request_kwargs: Mapping[str, object] | None, estimated_input: int
) -> tuple[_Hold, ...]:
    served_model: Final = _served_model(deployment)

    def tokens(limited: _LimitedCounter) -> int:
        match limited.counter.kind:
            case "itpm":
                return _reservation_value(estimated_input, limited.limit)
            case "wtpm":
                return _reservation_value(estimated_input, limited.limit) + _weighted_output_reservation(
                    request_kwargs, deployment, served_model, limited.limit
                )
            case _:
                return _otpm_reservation(request_kwargs, deployment, served_model, limited.limit)

    minute: Final = get_utc_datetime().strftime("%H-%M")
    return tuple(_Hold(limited, tokens(limited)) for limited in _limited_counters(deployment, minute))


def _reservation(holds: tuple[_Hold, ...], deployment: Mapping[str, object]) -> Mapping[str, object]:
    """The reservation as plain fields, which survive the copies logging makes of the request metadata."""
    by_kind: Final = MappingProxyType({hold.limited.counter.kind: hold for hold in holds})
    itpm, otpm, wtpm = by_kind.get("itpm"), by_kind.get("otpm"), by_kind.get("wtpm")
    weighted: Final[Mapping[str, object]] = (
        MappingProxyType({})
        if wtpm is None
        else MappingProxyType(
            {
                WTPM_RESERVED_KEY: wtpm.tokens,
                WTPM_COUNTER_KEY: asdict(wtpm.limited.counter),
                OUTPUT_TOKEN_WEIGHT_KEY: _output_token_weight(deployment, wtpm.limited.counter.deployment_id),
            }
        )
    )
    return MappingProxyType(
        {
            IO_TOKEN_RESERVATION_ID_KEY: uuid.uuid4().hex,
            ITPM_RESERVED_KEY: 0 if itpm is None else itpm.tokens,
            OTPM_RESERVED_KEY: 0 if otpm is None else otpm.tokens,
            ITPM_COUNTER_KEY: None if itpm is None else asdict(itpm.limited.counter),
            OTPM_COUNTER_KEY: None if otpm is None else asdict(otpm.limited.counter),
            **weighted,
        }
    )


def _stash_reservation_in_metadata(request: _IoTokenRateLimitRequest | None, reservation: Mapping[str, object]) -> None:
    metadata: Final = (
        None
        if request is None or not request.kwargs
        else _as_mutable_mapping(request.kwargs.get(request.metadata_channel))
    )
    if metadata is not None:
        metadata.update(reservation)
        metadata[IO_TOKEN_ATTEMPT_KEY] = current_attempt_id()


def _this_minute(counter: UsageCounter) -> UsageCounter:
    return replace(counter, window=get_utc_datetime().strftime("%H-%M"))


@dataclass(frozen=True, slots=True)
class _Reservation:
    held: tuple[tuple[UsageCounter, int], ...] = ()
    output_token_weight: float = _DEFAULT_OUTPUT_TOKEN_WEIGHT


_NO_RESERVATION: Final = _Reservation()


def _held_tokens(reservation: _Reservation, kind: CounterKind) -> int:
    return next((reserved for counter, reserved in reservation.held if counter.kind == kind), 0)


def _actual_tokens(kind: CounterKind, billable_input: int, completion_tokens: int, output_token_weight: float) -> int:
    match kind:
        case "itpm":
            return billable_input
        case "wtpm":
            return billable_input + math.ceil(Fraction(str(output_token_weight)) * completion_tokens)
        case _:
            return completion_tokens


def _reconcile_increments(
    reservation: _Reservation, billable_input: int, completion_tokens: int
) -> tuple[tuple[UsageCounter, int], ...]:
    deltas: Final = (
        (
            counter,
            _actual_tokens(counter.kind, billable_input, completion_tokens, reservation.output_token_weight) - reserved,
        )
        for counter, reserved in reservation.held
    )
    return tuple((counter if delta < 0 else _this_minute(counter), delta) for counter, delta in deltas if delta)


def _stashed_counter(value: object) -> UsageCounter | None:
    if value is None:
        return None
    try:
        return _STASHED_COUNTER.validate_python(value)
    except ValidationError:
        return None


def _stashed_weight(value: object) -> float:
    return value if isinstance(value, float) else _DEFAULT_OUTPUT_TOKEN_WEIGHT


def _reserved_tokens(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


_STASH_KEYS: Final = (
    (ITPM_COUNTER_KEY, ITPM_RESERVED_KEY),
    (OTPM_COUNTER_KEY, OTPM_RESERVED_KEY),
    (WTPM_COUNTER_KEY, WTPM_RESERVED_KEY),
)


def _extract_reservation(reservation: Mapping[str, object]) -> _Reservation:
    stashed: Final = (
        (_stashed_counter(reservation.get(counter_key)), _reserved_tokens(reservation.get(reserved_key)))
        for counter_key, reserved_key in _STASH_KEYS
    )
    return _Reservation(
        held=tuple((counter, reserved) for counter, reserved in stashed if counter is not None),
        output_token_weight=_stashed_weight(reservation.get(OUTPUT_TOKEN_WEIGHT_KEY)),
    )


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


def _stashed_reservation(kwargs: Mapping[str, object] | None) -> Mapping[str, object] | None:
    channels: Final = (_as_mutable_mapping(channel) for channel in _reservation_channels(kwargs))
    return next((channel for channel in channels if channel is not None and ITPM_RESERVED_KEY in channel), None)


def _claim_reservation_from_kwargs(kwargs: Mapping[str, object] | None, *, any_attempt: bool = False) -> _Reservation:
    """
    Take the stashed reservation so nothing else settles it. Under a routed attempt only that attempt's
    own reservation is taken, unless ``any_attempt``: a late callback of an earlier attempt sharing these
    kwargs leaves the next attempt's reservation alone.
    """
    stashed: Final = _stashed_reservation(kwargs)
    if stashed is None:
        return _NO_RESERVATION
    attempt: Final = current_attempt_id()
    if not any_attempt and attempt is not None and stashed.get(IO_TOKEN_ATTEMPT_KEY) not in (None, attempt):
        return _NO_RESERVATION
    reservation: Final = _extract_reservation(stashed)
    reservation_id: Final = stashed.get(IO_TOKEN_RESERVATION_ID_KEY)
    _clear_reservation_from_kwargs(kwargs)
    if isinstance(reservation_id, str) and not _SETTLED_RESERVATIONS.claim(reservation_id):
        return _NO_RESERVATION
    if any(counter.kind == "wtpm" for counter, _ in reservation.held):
        verbose_router_logger.debug(
            "[IO TOKEN LIMIT] settling weighted reservation (wtpm_reserved=%s, output_token_weight=%s)",
            _held_tokens(reservation, "wtpm"),
            reservation.output_token_weight,
        )
    return reservation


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


def _reservation_value(value: int, limit: int | None) -> int:
    if limit is None:
        return 0
    if value > 0:
        return value
    # Estimation failed (empty messages, unsupported model, tokenizer error).
    # Reserve a minimal 1-token slot rather than the full limit: the latter
    # would let one request whose estimate failed fill the entire bucket,
    # serializing every concurrent request to the deployment until it
    # completes and reconciles against actual usage.
    return 1


def _rate_limit_error(limit_label: str, limit: int, current: float) -> litellm.RateLimitError:
    return litellm.RateLimitError(
        message=f"Model rate limit exceeded. {limit_label} limit={limit}, current usage={current}",
        llm_provider="",
        model="",
        response=httpx.Response(
            status_code=429,
            content=(
                f"{RouterErrors.user_defined_ratelimit_error.value} "
                f"{limit_label} limit={limit}. current usage={current}."
            ),
            headers={"retry-after": str(RoutingArgsTTL)},
            request=httpx.Request(
                method="io_token_rate_limit_check",
                url="https://github.com/BerriAI/litellm",
            ),
        ),
        num_retries=0,
    )


@with_service_target(ROUTER_USAGE_TARGET)
def _sync_increment_with_rollback(usage: RouterUsage, hold: _Hold) -> None:
    value, limit = hold.tokens, hold.limited.limit
    if value <= 0:
        return
    if value > min(limit, MAX_INCREMENT):
        raise _rate_limit_error(hold.limited.label, limit, value)
    current: Final = usage.increment_sync(hold.limited.counter, value, RoutingArgsTTL)
    if current is not None and current > limit:
        usage.increment_sync(hold.limited.counter, -value, RoutingArgsTTL)
        raise _rate_limit_error(hold.limited.label, limit, current)


@with_service_target(ROUTER_USAGE_TARGET)
async def _increment_with_rollback(usage: RouterUsage, hold: _Hold) -> None:
    value, limit = hold.tokens, hold.limited.limit
    if value <= 0:
        return
    if value > min(limit, MAX_INCREMENT):
        raise _rate_limit_error(hold.limited.label, limit, value)
    current: Final = await usage.increment(hold.limited.counter, value, RoutingArgsTTL)
    if current is not None and current > limit:
        await usage.increment(hold.limited.counter, -value, RoutingArgsTTL)
        raise _rate_limit_error(hold.limited.label, limit, current)


def _sync_reserve(usage: RouterUsage, holds: tuple[_Hold, ...]) -> None:
    for index, hold in enumerate(holds):
        try:
            _sync_increment_with_rollback(usage, hold)
        except Exception:
            for made in holds[:index]:
                if made.tokens > 0:
                    usage.increment_sync(made.limited.counter, -made.tokens, RoutingArgsTTL)
            raise


@with_service_target(ROUTER_USAGE_TARGET)
def io_token_pre_call_check(
    usage: RouterUsage,
    deployment: dict[str, object],
) -> dict[str, object] | None:
    if not deployment_has_io_token_limits(deployment):
        return deployment

    request: Final = _io_token_rate_limit_request.get()
    request_kwargs: Final = None if request is None else request.kwargs
    _model, _ = _tokenizer_and_served_models(deployment)
    estimated_input: Final = _estimate_input_tokens(request_kwargs, model=_model)
    holds: Final = _planned_holds(deployment, request_kwargs, estimated_input)
    if not holds:
        return deployment
    _sync_reserve(usage, holds)
    _stash_reservation_in_metadata(request, _reservation(holds, deployment))
    return deployment


@with_service_target(ROUTER_USAGE_TARGET)
async def async_io_token_pre_call_check(
    usage: RouterUsage,
    deployment: dict[str, object],
) -> dict[str, object] | None:
    if not deployment_has_io_token_limits(deployment):
        return deployment

    request: Final = _io_token_rate_limit_request.get()
    request_kwargs: Final = None if request is None else request.kwargs
    if request is not None and request.opens_responses_socket:
        _stash_reservation_in_metadata(
            request,
            await async_admit_io_token_turn(usage, deployment, get_utc_datetime(), request_kwargs),
        )
        return deployment
    _model, _ = _tokenizer_and_served_models(deployment)
    estimated_input: Final = await offload_token_count(_estimate_input_tokens)(request_kwargs, model=_model)
    holds: Final = _planned_holds(deployment, request_kwargs, estimated_input)
    if not holds:
        return deployment

    # The reservation runs in a task of its own: a request cancelled mid-reservation never knows how much
    # it took, so the task finishes and then hands back whatever it reserved.
    reserving: Final = asyncio.get_running_loop().create_task(_async_reserve(usage, holds, deployment))
    try:
        reservation: Final = await asyncio.shield(reserving)
    except asyncio.CancelledError:
        _ = release_in_background(_refund_once_reserved(usage, reserving))
        raise
    _stash_reservation_in_metadata(request, reservation)
    return deployment


async def _refund_once_reserved(usage: RouterUsage, reserving: asyncio.Task[Mapping[str, object]]) -> None:
    try:
        reservation: Final = await reserving
    except Exception:  # noqa: BLE001  # a refused or failed reservation holds nothing
        return
    await _async_increment_all(usage, _refunds(_extract_reservation(reservation)))


async def _async_reserve(
    usage: RouterUsage, holds: tuple[_Hold, ...], deployment: Mapping[str, object]
) -> Mapping[str, object]:
    for index, hold in enumerate(holds):
        try:
            await _increment_with_rollback(usage, hold)
        except Exception:
            # Any failure reserving a later counter (a 429 or a transient cache error) must
            # release the reservations already made, or they stay inflated until the TTL expires.
            for made in holds[:index]:
                if made.tokens > 0:
                    await usage.increment(made.limited.counter, -made.tokens, RoutingArgsTTL)
            raise
    return _reservation(holds, deployment)


async def _raise_if_at_limit(usage: RouterUsage, limited: _LimitedCounter) -> None:
    count: Final = await usage.shared_or_local(limited.counter)
    if count is not None and count >= limited.limit:
        raise _rate_limit_error(limited.label, limited.limit, count)


_TURN_INPUT_KINDS: Final[frozenset[CounterKind]] = frozenset({"itpm", "wtpm"})


async def _turn_input_tokens(
    deployment: Mapping[str, object],
    limit: int,
    turn_params: Mapping[str, object] | None,
) -> int:
    tokenizer_model, _ = _tokenizer_and_served_models(deployment)
    turn_input: Final = (
        MappingProxyType({"input": turn_params.get("input")})
        if turn_params and turn_params.get("generate") is not False
        else None
    )
    estimated_input: Final = await offload_token_count(_estimate_input_tokens)(turn_input, model=tokenizer_model)
    return _reservation_value(estimated_input, limit)


async def _raise_if_turn_input_does_not_fit(
    usage: RouterUsage,
    limited: _LimitedCounter,
    deployment: Mapping[str, object],
    turn_params: Mapping[str, object] | None,
) -> None:
    turn_tokens: Final = await _turn_input_tokens(deployment, limited.limit, turn_params)
    count: Final = await usage.shared_or_local(limited.counter) or 0
    with_turn: Final = count + turn_tokens
    if with_turn <= limited.limit:
        return
    refusal: Final = _rate_limit_error(limited.label, limited.limit, with_turn)
    refusal.deployment_has_itpm_room = count < limited.limit  # pyright: ignore[reportAttributeAccessIssue]  # read by the router's refusal handling
    raise refusal


async def _turn_input_misses_room(
    usage: RouterUsage,
    limited: _LimitedCounter,
    deployment: Mapping[str, object],
    turn_params: Mapping[str, object],
) -> bool:
    count: Final = await usage.shared_or_local(limited.counter) or 0
    if count >= limited.limit:
        return False
    return count + await _turn_input_tokens(deployment, limited.limit, turn_params) > limited.limit


@with_service_target(ROUTER_USAGE_TARGET)
async def async_socket_turn_misses_itpm_room(
    usage: RouterUsage,
    deployment: Mapping[str, object],
    now: datetime,
    turn_params: Mapping[str, object],
) -> bool:
    limited: Final = _limited_counters(deployment, now.strftime("%H-%M"))
    for entry in limited:
        if entry.counter.kind in _TURN_INPUT_KINDS and await _turn_input_misses_room(
            usage, entry, deployment, turn_params
        ):
            return True
    return False


@with_service_target(ROUTER_USAGE_TARGET)
async def async_admit_io_token_turn(
    usage: RouterUsage,
    deployment: Mapping[str, object],
    now: datetime,
    turn_params: Mapping[str, object] | None,
) -> Mapping[str, object]:
    limited: Final = _limited_counters(deployment, now.strftime("%H-%M"))
    if not limited:
        return MappingProxyType({})
    for entry in limited:
        if entry.counter.kind in _TURN_INPUT_KINDS:
            await _raise_if_turn_input_does_not_fit(usage, entry, deployment, turn_params)
        else:
            await _raise_if_at_limit(usage, entry)
    return _reservation(tuple(_Hold(entry, 0) for entry in limited), deployment)


@with_service_target(ROUTER_USAGE_TARGET)
def io_token_reconcile_success(
    usage: RouterUsage,
    kwargs: Mapping[str, object] | None,
    response_obj: object,
) -> None:
    request_kwargs: Final[Mapping[str, object] | None] = kwargs
    response: Final[object] = response_obj
    reservation: Final = _claim_reservation_from_kwargs(request_kwargs)
    if not reservation.held:
        return

    billable_input, completion_tokens, usage_resolved = _resolve_reconcile_usage_tokens(request_kwargs, response)

    if usage_resolved:
        for counter, delta in _reconcile_increments(reservation, billable_input, completion_tokens):
            usage.increment_sync(counter, delta, RoutingArgsTTL)
    else:
        verbose_router_logger.debug(
            "[IO TOKEN LIMIT] usage missing; keeping reservation (itpm_reserved=%s, otpm_reserved=%s)",
            _held_tokens(reservation, "itpm"),
            _held_tokens(reservation, "otpm"),
        )

    verbose_router_logger.debug(
        "[IO TOKEN LIMIT] reconciled (usage_resolved=%s, itpm_reserved=%s, billable_input=%s, otpm_reserved=%s, output=%s)",
        usage_resolved,
        _held_tokens(reservation, "itpm"),
        billable_input,
        _held_tokens(reservation, "otpm"),
        completion_tokens,
    )


@with_service_target(ROUTER_USAGE_TARGET)
async def async_io_token_reconcile_success(
    usage: RouterUsage,
    kwargs: Mapping[str, object] | None,
    response_obj: object,
) -> None:
    request_kwargs: Final[Mapping[str, object] | None] = kwargs
    response: Final[object] = response_obj
    reservation: Final = _claim_reservation_from_kwargs(request_kwargs)
    if not reservation.held:
        return

    billable_input, completion_tokens, usage_resolved = _resolve_reconcile_usage_tokens(request_kwargs, response)

    # A refund goes back to the minute that held the reservation, while usage above the reservation is charged
    # to the minute the response finished in, so a call that runs past its minute still counts against a live
    # window.
    if usage_resolved:
        await released(
            (
                release_in_background(
                    _async_increment_all(
                        usage,
                        _reconcile_increments(reservation, billable_input, completion_tokens),
                    )
                ),
            )
        )
    else:
        verbose_router_logger.debug(
            "[IO TOKEN LIMIT] usage missing; keeping reservation (itpm_reserved=%s, otpm_reserved=%s)",
            _held_tokens(reservation, "itpm"),
            _held_tokens(reservation, "otpm"),
        )

    verbose_router_logger.debug(
        "[IO TOKEN LIMIT] reconciled (usage_resolved=%s, itpm_reserved=%s, billable_input=%s, otpm_reserved=%s, output=%s)",
        usage_resolved,
        _held_tokens(reservation, "itpm"),
        billable_input,
        _held_tokens(reservation, "otpm"),
        completion_tokens,
    )


@with_service_target(ROUTER_USAGE_TARGET)
def io_token_refund_failure(
    usage: RouterUsage,
    kwargs: Mapping[str, object] | None,
    *,
    any_attempt: bool = False,
) -> None:
    request_kwargs: Final[Mapping[str, object] | None] = kwargs
    reservation: Final = _claim_reservation_from_kwargs(request_kwargs, any_attempt=any_attempt)
    for counter, delta in _refunds(reservation):
        usage.increment_sync(counter, delta, RoutingArgsTTL)
    verbose_router_logger.debug(
        "[IO TOKEN LIMIT] refunded ITPM=%s OTPM=%s",
        _held_tokens(reservation, "itpm"),
        _held_tokens(reservation, "otpm"),
    )


def refund_stale_reservation_before_retry(usage: RouterUsage, kwargs: Mapping[str, object] | None) -> None:
    """
    Synchronously refund and clear any reservation a previous deployment
    attempt stashed in ``kwargs``, before it's overwritten for the next
    attempt (retry/fallback).

    ``set_io_token_rate_limit_request_kwargs`` strips reservation sentinels
    from ``kwargs`` on every deployment pick (a security measure so a
    caller-forged reservation can't be replayed). Without this refund, a
    retry after a non-RateLimitError failure (e.g. an upstream 500) would
    wipe deployment A's still-unreconciled reservation before its failure
    event - which may be scheduled as a background task - gets a chance to
    refund it, permanently stranding the reservation until its TTL expires
    and causing false rate-limit errors for subsequent requests.

    ponytail: uses sync ``DualCache.increment_cache`` which issues a blocking
    Redis INCR when a Redis backend is configured. This only triggers on
    streaming mid-stream retries (non-streaming failures await their failure
    handler before retrying, so the sentinels are already cleared). Upgrade
    path: make ``_update_kwargs_with_deployment`` async and switch to
    ``async_io_token_refund_failure`` — requires touching all callers.
    """
    if not kwargs:
        return
    io_token_refund_failure(usage, kwargs, any_attempt=True)


@with_service_target(ROUTER_USAGE_TARGET)
async def async_io_token_refund_failure(
    usage: RouterUsage,
    kwargs: Mapping[str, object] | None,
) -> None:
    refund: Final = release_io_token_reservation(usage, kwargs)
    if refund is not None:
        await released((refund,))


def release_io_token_reservation(
    usage: RouterUsage,
    kwargs: Mapping[str, object] | None,
) -> asyncio.Task[None] | None:
    reservation: Final = _claim_reservation_from_kwargs(kwargs)
    refunds: Final = _refunds(reservation)
    if not refunds:
        return None
    verbose_router_logger.debug(
        "[IO TOKEN LIMIT] refunding ITPM=%s OTPM=%s",
        _held_tokens(reservation, "itpm"),
        _held_tokens(reservation, "otpm"),
    )
    return release_in_background(_async_increment_all(usage, refunds))


def _refunds(reservation: _Reservation) -> tuple[tuple[UsageCounter, int], ...]:
    return tuple((counter, -reserved) for counter, reserved in reservation.held if reserved > 0)


async def _async_increment_all(usage: RouterUsage, increments: tuple[tuple[UsageCounter, int], ...]) -> None:
    for counter, delta in increments:
        await usage.increment(counter, delta, RoutingArgsTTL)


def build_io_token_rate_limit_headers(
    *,
    itpm_limit: int | None,
    otpm_limit: int | None,
    current_itpm: int | None,
    current_otpm: int | None,
    weighted_tpm_limit: int | None = None,
    current_weighted_tpm: int | None = None,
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
    if weighted_tpm_limit is not None:
        headers["x-ratelimit-limit-weighted-tokens"] = weighted_tpm_limit
        headers["x-ratelimit-remaining-weighted-tokens"] = max(0, weighted_tpm_limit - (current_weighted_tpm or 0))
        headers["x-ratelimit-reset-weighted-tokens"] = reset
    return headers
