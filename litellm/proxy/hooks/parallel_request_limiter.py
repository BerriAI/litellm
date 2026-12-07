import asyncio
import logging
import sys
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, NoReturn, TypeAlias

from pydantic import BaseModel, TypeAdapter

import litellm
from litellm import DualCache, EmbeddingResponse, ModelResponse, TextCompletionResponse
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import RedisCache, is_redis_unavailable, log_redis_failure
from litellm.constants import USAGE_ONLY_SETTLEMENT_KEY
from litellm.exceptions import RateLimitType
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    get_litellm_metadata_from_kwargs,
    get_parent_otel_span_from_kwargs,
)
from litellm.litellm_core_utils.internal_call_metadata import is_unbilled_non_inference_call_from_params
from litellm.proxy._types import CommonProxyErrors, CurrentItemRateLimit, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import (
    get_key_model_rpm_limit,
    get_key_model_tpm_limit,
)
from litellm.proxy.auth.budget_throttle import throttled_limit
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.hooks.rate_limiter_utils import resolve_llm_provider_for_rate_limit, socket_session_usage
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.mcp_server.rpm_admission import McpRpmAdmission, RpmCharge, current_mcp_rpm_step
from litellm.redis.stores.rate_limits import RATE_LIMITS_TARGET
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import CallTypes, LLMResponseTypes, Usage

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy.utils import InternalUsageCache as _InternalUsageCache

    Span = _Span
    InternalUsageCache = _InternalUsageCache
else:
    Span = Any
    InternalUsageCache = Any


def _precise_minute(now: datetime) -> str:
    return now.strftime("%Y-%m-%d-%H-%M")


SLOT_RELEASED_BEFORE_LOGGING: Final = "parallel_request_slot_released_before_logging"


def _logged_usage(kwargs: Mapping[str, object], response_obj: object) -> object:
    match response_obj:
        case ModelResponse() | EmbeddingResponse() | TextCompletionResponse():
            return getattr(response_obj, "usage", None)
        case ResponsesAPIResponse(usage=None):
            return None
        case ResponsesAPIResponse(usage=usage):
            return ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage)
        case Usage():
            return response_obj
        case _:
            return socket_session_usage(kwargs, response_obj)


def _response_total_tokens(kwargs: Mapping[str, object], response_obj: object) -> int:
    call_type: Final = kwargs.get("call_type")
    if is_unbilled_non_inference_call_from_params(
        call_type if isinstance(call_type, str) else None, as_str_mapping(kwargs.get("litellm_params")), response_obj
    ):
        return 0
    response_usage: Final = _logged_usage(kwargs, response_obj)
    usage: Final = (
        kwargs.get("combined_usage_object")
        if response_usage is None and kwargs.get(SLOT_RELEASED_BEFORE_LOGGING) is True
        else response_usage
    )
    return usage.total_tokens if isinstance(usage, Usage) else 0


_CONNECTION_SCOPED_CALL_TYPES: Final = frozenset({CallTypes.aresponses_websocket.value})
_CACHED_REQUEST_COUNT: Final = TypeAdapter(int | float | None)


def _is_websocket_passthrough_row(kwargs: Mapping[str, object]) -> bool:
    passthrough_payload: Final = as_str_mapping(kwargs.get("passthrough_logging_payload"))
    return passthrough_payload is not None and passthrough_payload.get("request_method") == "WEBSOCKET"


def _slots_released(kwargs: Mapping[str, object]) -> int:
    """A websocket turn callback releases nothing; the socket's slot is released once at disconnect.
    A background usage settlement releases nothing either, since its request released its slot when it returned.
    A row whose slot was released before it logged releases nothing again."""
    if (
        kwargs.get("call_type") in _CONNECTION_SCOPED_CALL_TYPES
        or _is_websocket_passthrough_row(kwargs)
        or _released_by_its_request(kwargs)
    ):
        return 0
    return 1


def _released_by_its_request(kwargs: Mapping[str, object]) -> bool:
    return kwargs.get(USAGE_ONLY_SETTLEMENT_KEY) is True or kwargs.get(SLOT_RELEASED_BEFORE_LOGGING) is True


def _request_count_for_an_uncounted_minute(kwargs: Mapping[str, object]) -> int:
    return 0 if _released_by_its_request(kwargs) else 1


_RateLimitScopeType: TypeAlias = Literal["key", "model_per_key", "user", "customer", "team"]
_Counter: TypeAlias = Literal["current_requests", "current_tpm", "current_rpm"]

_RESERVE_BUCKET: Final = """
local stored = redis.call('GET', KEYS[1])
local row = stored and cjson.decode(stored) or {current_requests=0, current_tpm=0, current_rpm=tonumber(ARGV[1])}
local arrival = tonumber(ARGV[4])
local rpm_limit = tonumber(ARGV[5])
local rpm = row.current_rpm
local requests = row.current_requests
local rpm_ok = (arrival < 0 and rpm < rpm_limit) or (arrival >= 0 and arrival <= rpm_limit)
if rpm_ok and requests < tonumber(ARGV[2]) and row.current_tpm < tonumber(ARGV[3]) then
    row.current_requests = requests + 1
    row.current_rpm = rpm + (arrival < 0 and 1 or 0)
    redis.call('SET', KEYS[1], cjson.encode(row), 'EX', 60)
end
return {requests, row.current_tpm, rpm}
"""
_SETTLE_BUCKET: Final = """
local stored = redis.call('GET', KEYS[1])
if not stored and tonumber(ARGV[3]) < 0 then return end
local row = stored and cjson.decode(stored) or {current_requests=tonumber(ARGV[3]), current_tpm=0, current_rpm=tonumber(ARGV[4])}
row.current_requests = math.max(0, row.current_requests - tonumber(ARGV[1]))
row.current_tpm = row.current_tpm + tonumber(ARGV[2])
row.current_rpm = math.max(0, row.current_rpm - tonumber(ARGV[5]))
redis.call('SET', KEYS[1], cjson.encode(row), 'EX', 60)
"""
_COUNTERS: Final = TypeAdapter(tuple[int, int, int])
_BUCKET_ROW: Final = TypeAdapter(CurrentItemRateLimit)


@dataclass(frozen=True, slots=True)
class _RateLimitScope:
    rate_limit_type: _RateLimitScopeType
    counter_key: str
    max_parallel_requests: int
    tpm_limit: int
    rpm_limit: int

    @property
    def owner(self) -> str:
        return self.counter_key.rsplit("::", 2)[0]


@dataclass(frozen=True, slots=True)
class _KeyModelLimits:
    tpm_limit: int | None
    rpm_limit: int | None


def _limit_or_unlimited(limit: int | None) -> int:
    return sys.maxsize if limit is None else limit


def _limit_reached(current: CurrentItemRateLimit | None, counter: _Counter, limit: int) -> bool:
    return limit == 0 if current is None else int(current[counter]) >= limit


def _reached_limit(
    scope: _RateLimitScope, current: CurrentItemRateLimit | None, admitted_rpm: int | None
) -> RateLimitType | None:
    dimensions: Final[tuple[tuple[RateLimitType, _Counter, int], ...]] = (
        (RateLimitType.CONCURRENT_REQUESTS, "current_requests", scope.max_parallel_requests),
        (RateLimitType.TOKENS, "current_tpm", scope.tpm_limit),
        (RateLimitType.REQUESTS, "current_rpm", scope.rpm_limit),
    )
    for limit_type, counter, limit in dimensions:
        if counter == "current_rpm" and admitted_rpm is not None:
            if admitted_rpm > limit:
                return limit_type
        elif _limit_reached(current, counter, limit):
            return limit_type
    return None


def _model_limit(limits: Mapping[str, int] | None, model: str | None) -> int | None:
    return limits.get(model) if limits and model is not None else None


def _key_model_limits(user_api_key_dict: UserAPIKeyAuth, model: str | None) -> _KeyModelLimits | None:
    tpm_limits: Final = get_key_model_tpm_limit(user_api_key_dict, model_name=model)
    rpm_limits: Final = get_key_model_rpm_limit(user_api_key_dict, model_name=model)
    if tpm_limits is None and rpm_limits is None:
        return None
    return _KeyModelLimits(tpm_limit=_model_limit(tpm_limits, model), rpm_limit=_model_limit(rpm_limits, model))


def _remaining_model_limits(
    model: str | None, limits: _KeyModelLimits, counted: CurrentItemRateLimit
) -> Mapping[str, int | None]:
    return MappingProxyType(
        {
            f"litellm-key-remaining-tokens-{model}": (
                None if limits.tpm_limit is None else limits.tpm_limit - counted["current_tpm"]
            ),
            f"litellm-key-remaining-requests-{model}": (
                None if limits.rpm_limit is None else limits.rpm_limit - counted["current_rpm"]
            ),
        }
    )


_admitted_request: Final[ContextVar[bool]] = ContextVar("legacy_parallel_request_admitted", default=False)


class _PROXY_MaxParallelRequestsHandler(CustomLogger):
    # Class variables or attributes
    def __init__(self, internal_usage_cache: InternalUsageCache, *, clock: Callable[[], datetime] = datetime.now):
        self.internal_usage_cache = internal_usage_cache
        self._clock: Final = clock

    def print_verbose(self, print_statement: object) -> None:
        try:
            verbose_proxy_logger.debug(print_statement)
            if litellm.set_verbose:
                print(print_statement)  # noqa: T201
        except Exception:
            pass

    def _shared_store(self, key: str) -> RedisCache | None:
        redis: Final = self.internal_usage_cache.dual_cache.redis_cache
        if redis is not None and self.internal_usage_cache.get_cache(f"{key}::local_only", local_only=True):
            return None
        return redis

    def _fall_back_to_local(self, key: str, error: Exception) -> None:
        if not is_redis_unavailable(error):
            raise error
        log_redis_failure(verbose_proxy_logger, logging.WARNING, "Using worker-local legacy rate limits", error)
        # Keep this worker's admissions and releases together until the minute rolls over.
        self.internal_usage_cache.set_cache(f"{key}::local_only", True, local_only=True, ttl=60)

    def _local_bucket(self, key: str) -> CurrentItemRateLimit | None:
        value: Final = self.internal_usage_cache.get_cache(key, local_only=True)
        return _BUCKET_ROW.validate_python(value) if value is not None else None

    async def _read_bucket(self, key: str, span: Span | None) -> CurrentItemRateLimit | None:
        redis: Final = self._shared_store(key)
        if redis is not None:
            try:
                value: Final = await redis.async_get_cache(key, parent_otel_span=span, raise_on_error=True)
                return _BUCKET_ROW.validate_python(value) if value is not None else None
            except Exception as error:
                if not is_redis_unavailable(error):
                    raise
                log_redis_failure(verbose_proxy_logger, logging.WARNING, "Reading local legacy rate limits", error)
        return self._local_bucket(key)

    async def _reserve_bucket(
        self, scopes: list[_RateLimitScope], charge: RpmCharge | None, model: str | None
    ) -> tuple[CurrentItemRateLimit, bool]:
        key: Final = scopes[0].counter_key
        position: Final = charge["used"] if charge is not None else None
        floor: Final = charge["used"] if charge is not None and charge.get("legacy_bucket") == key else 0
        redis: Final = self._shared_store(key)
        shared = False
        previous: CurrentItemRateLimit | None = None
        if redis is not None:
            try:
                requests, tokens, rpm = _COUNTERS.validate_python(
                    await redis.async_register_script(_RESERVE_BUCKET)(
                        keys=[key],
                        args=[
                            floor,
                            min(s.max_parallel_requests for s in scopes),
                            min(s.tpm_limit for s in scopes),
                            -1 if position is None else position,
                            min(s.rpm_limit for s in scopes),
                        ],
                    )
                )
                previous = CurrentItemRateLimit(current_requests=requests, current_tpm=tokens, current_rpm=rpm)
                shared = True
            except Exception as error:
                self._fall_back_to_local(key, error)
        if not shared:
            previous = self._local_bucket(key)
        for scope in scopes:
            if (reached := _reached_limit(scope, previous, position)) is not None:
                self._raise_limit_reached(scope, previous, reached, model)
        counted: Final = CurrentItemRateLimit(
            current_requests=(previous["current_requests"] if previous else 0) + 1,
            current_tpm=previous["current_tpm"] if previous else 0,
            current_rpm=(previous["current_rpm"] if previous else floor) + int(position is None),
        )
        if not shared:
            self.internal_usage_cache.set_cache(key, counted, local_only=True, ttl=60)
        return counted, shared

    async def _settle_bucket(
        self,
        key: str,
        *,
        released: int,
        tokens: int,
        initial_slots: int,
        initial_rpm: int,
        refund_rpm: int = 0,
        use_redis: bool | None = None,
    ) -> None:
        redis: Final = (
            self._shared_store(key) if use_redis is None else self.internal_usage_cache.dual_cache.redis_cache
        )
        if use_redis is not False and redis is not None:
            try:
                await redis.async_register_script(_SETTLE_BUCKET)(
                    keys=[key], args=[released, tokens, initial_slots, initial_rpm, refund_rpm]
                )
                return
            except Exception as error:
                if initial_slots < 0:
                    log_redis_failure(
                        verbose_proxy_logger, logging.WARNING, "Could not refund legacy reservation", error
                    )
                    return
                self._fall_back_to_local(key, error)
        current: Final = self._local_bucket(key)
        if current is None and initial_slots < 0:
            return
        updated: Final = CurrentItemRateLimit(
            current_requests=max(0, (current["current_requests"] if current else initial_slots) - released),
            current_tpm=(current["current_tpm"] if current else 0) + tokens,
            current_rpm=max(0, (current["current_rpm"] if current else initial_rpm) - refund_rpm),
        )
        self.internal_usage_cache.set_cache(key, updated, local_only=True, ttl=60)

    def _raise_limit_reached(
        self,
        scope: _RateLimitScope,
        current: CurrentItemRateLimit | None,
        reached: RateLimitType,
        requested_model: str | None,
    ) -> NoReturn:
        if current is None:
            self.raise_rate_limit_error(
                additional_details=(
                    f"{CommonProxyErrors.max_parallel_request_limit_reached.value}. "
                    f"Hit limit for {scope.rate_limit_type}. "
                    f"Current limits: max_parallel_requests: {scope.max_parallel_requests}, "
                    f"tpm_limit: {scope.tpm_limit}, rpm_limit: {scope.rpm_limit}"
                ),
                rate_limit_type=reached,
                requested_model=requested_model,
                descriptor_key=scope.rate_limit_type,
            )
        resolved_model, llm_provider = resolve_llm_provider_for_rate_limit(requested_model)
        raise ProxyRateLimitError(
            detail=(
                f"LiteLLM Rate Limit Handler for rate limit type = {scope.rate_limit_type}. "
                f"{CommonProxyErrors.max_parallel_request_limit_reached.value}. "
                f"current rpm: {current['current_rpm']}, rpm limit: {scope.rpm_limit}, "
                f"current tpm: {current['current_tpm']}, tpm limit: {scope.tpm_limit}, "
                f"current max_parallel_requests: {current['current_requests']}, "
                f"max_parallel_requests: {scope.max_parallel_requests}"
            ),
            headers={"retry-after": str(self.time_to_next_minute())},
            rate_limit_type=reached,
            model=resolved_model,
            llm_provider=llm_provider,
            descriptor_key=scope.rate_limit_type,
        )

    def time_to_next_minute(self) -> float:
        # Get the current time
        now: Final = self._clock()

        # Calculate the next minute
        next_minute: Final = (now + timedelta(minutes=1)).replace(second=0, microsecond=0)

        # Calculate the difference in seconds
        seconds_to_next_minute: Final = (next_minute - now).total_seconds()

        return seconds_to_next_minute

    def raise_rate_limit_error(
        self,
        additional_details: str | None = None,
        rate_limit_type: RateLimitType | None = None,
        requested_model: str | None = None,
        descriptor_key: str | None = None,
    ) -> NoReturn:
        """
        Raise a 429 with a retry-after header for litellm-proxy parallel-request limits.

        Always raises :class:`ProxyRateLimitError` — never returns. Annotated
        ``NoReturn`` so type-checkers know callers after this invocation are
        unreachable. The raised exception is both a
        :class:`litellm.RateLimitError` (so callers can catch by category) and a
        :class:`fastapi.HTTPException` (so the FastAPI dispatcher serializes it
        correctly with status 429 and the supplied headers).

        ``rate_limit_type`` defaults to ``CONCURRENT_REQUESTS`` because every
        existing internal caller of this helper hits the parallel-request cap
        (the global-limit branch in ``async_pre_call_hook`` and the
        empty-bucket check). Callers that know
        the dimension exactly should pass it explicitly.

        ``requested_model`` is resolved via :func:`get_llm_provider` so the
        raised exception carries ``llm_provider`` (and a stripped ``model``)
        for downstream loggers (Prometheus failure metric, observability
        callbacks). Falls back to ``llm_provider="litellm_proxy"`` when the
        model is missing or unparseable — see
        :func:`resolve_llm_provider_for_rate_limit`.
        """
        # additional_details is optional; build the detail with a None-guard
        # so callers that pass nothing don't get the literal string "None"
        # interpolated into the error message.
        error_message = "Max parallel request limit reached"
        if additional_details is not None:
            error_message = error_message + " " + additional_details
        resolved_model, llm_provider = resolve_llm_provider_for_rate_limit(requested_model)
        raise ProxyRateLimitError(
            detail=error_message,
            headers={"retry-after": str(self.time_to_next_minute())},
            rate_limit_type=rate_limit_type or RateLimitType.CONCURRENT_REQUESTS,
            model=resolved_model,
            llm_provider=llm_provider,
            descriptor_key=descriptor_key,
        )

    def _rate_limit_scopes(
        self, user_api_key_dict: UserAPIKeyAuth, model: str | None, model_limits: _KeyModelLimits | None
    ) -> tuple[_RateLimitScope, ...]:
        api_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
        precise_minute: Final = _precise_minute(self._clock())
        key_counter: Final = f"{api_key}::{precise_minute}::request_count"
        key_model_counter: Final = f"{api_key}::{model}::{precise_minute}::request_count"
        user_counter: Final = f"{user_api_key_dict.user_id}::{precise_minute}::request_count"
        team_counter: Final = f"{user_api_key_dict.team_id}::{precise_minute}::request_count"
        end_user_counter: Final = f"{user_api_key_dict.end_user_id}::{precise_minute}::request_count"
        throttle_pct: Final = user_api_key_dict.budget_throttle_pct
        scopes: Final = (
            _RateLimitScope(
                rate_limit_type="key",
                counter_key=key_counter,
                max_parallel_requests=_limit_or_unlimited(user_api_key_dict.max_parallel_requests),
                tpm_limit=_limit_or_unlimited(throttled_limit(user_api_key_dict.tpm_limit, throttle_pct)),
                rpm_limit=_limit_or_unlimited(throttled_limit(user_api_key_dict.rpm_limit, throttle_pct)),
            )
            if api_key is not None
            else None,
            _RateLimitScope(
                rate_limit_type="model_per_key",
                counter_key=key_model_counter,
                max_parallel_requests=sys.maxsize,
                tpm_limit=model_limits.tpm_limit or sys.maxsize,
                rpm_limit=model_limits.rpm_limit or sys.maxsize,
            )
            if model_limits is not None
            else None,
            _RateLimitScope(
                rate_limit_type="user",
                counter_key=user_counter,
                max_parallel_requests=sys.maxsize,
                tpm_limit=_limit_or_unlimited(user_api_key_dict.user_tpm_limit),
                rpm_limit=_limit_or_unlimited(user_api_key_dict.user_rpm_limit),
            )
            if user_api_key_dict.user_id is not None
            else None,
            _RateLimitScope(
                rate_limit_type="team",
                counter_key=team_counter,
                max_parallel_requests=sys.maxsize,
                tpm_limit=_limit_or_unlimited(user_api_key_dict.team_tpm_limit),
                rpm_limit=_limit_or_unlimited(user_api_key_dict.team_rpm_limit),
            )
            if user_api_key_dict.team_id is not None
            else None,
            _RateLimitScope(
                rate_limit_type="customer",
                counter_key=end_user_counter,
                max_parallel_requests=sys.maxsize,
                tpm_limit=_limit_or_unlimited(user_api_key_dict.end_user_tpm_limit),
                rpm_limit=_limit_or_unlimited(user_api_key_dict.end_user_rpm_limit),
            )
            if user_api_key_dict.end_user_id
            else None,
        )
        return tuple(scope for scope in scopes if scope is not None)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object] | None,
        call_type: str,
    ) -> None:
        self.print_verbose("Inside Max Parallel Request Pre-Call Hook")
        if data is None:
            data = {}
        input_metadata: Final = as_str_mapping(data.get("metadata"))
        metadata: Final = input_metadata if isinstance(input_metadata, dict) else dict(input_metadata or {})
        global_limit: Final = metadata.get("global_max_parallel_requests")
        global_max_parallel_requests: Final = global_limit if isinstance(global_limit, int) else None
        model: Final = data.get("model")
        requested_model: Final = model if isinstance(model, str) else None

        _admitted_request.set(False)

        model_limits: Final = _key_model_limits(user_api_key_dict, requested_model)

        step: Final = current_mcp_rpm_step() if call_type == CallTypes.call_mcp_tool.value else None
        admitted: Final = (
            {(charge["key"], charge["value"]): charge for charge in step} if isinstance(step, tuple) else {}
        )
        buckets: Final[dict[str, list[_RateLimitScope]]] = {}
        for scope in self._rate_limit_scopes(user_api_key_dict, requested_model, model_limits):
            buckets.setdefault(scope.counter_key, []).append(scope)

        if global_max_parallel_requests is not None:
            # get value from cache
            _key: Final = "global_max_parallel_requests"
            current_global_requests = _CACHED_REQUEST_COUNT.validate_python(
                await self.internal_usage_cache.async_get_cache(
                    key=_key,
                    local_only=True,
                    litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                )
            )
            # check if below limit
            if current_global_requests is None:
                current_global_requests = 1
            # if above -> raise error
            if current_global_requests >= global_max_parallel_requests:
                self.raise_rate_limit_error(
                    additional_details=f"Hit Global Limit: Limit={global_max_parallel_requests}, current: {current_global_requests}",
                    requested_model=requested_model,
                )
            # if below -> increment
            else:
                await self.internal_usage_cache.async_increment_cache(
                    key=_key,
                    value=1,
                    local_only=True,
                    litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                )
        reservations: Final[list[tuple[str, bool, bool]]] = []
        charges: Final[list[RpmCharge]] = []
        try:
            for key, scopes in buckets.items():
                receipt = next(
                    (
                        admitted[identity]
                        for scope in scopes
                        if (identity := (scope.rate_limit_type, scope.owner)) in admitted
                    ),
                    None,
                )
                counted, shared = await self._reserve_bucket(scopes, receipt, requested_model)
                reservations.append((key, shared, receipt is None))
                for scope in scopes:
                    if isinstance(step, McpRpmAdmission):
                        charges.append(
                            RpmCharge(
                                key=scope.rate_limit_type,
                                value=scope.owner,
                                used=counted["current_rpm"],
                                legacy_bucket=key,
                            )
                        )
                    if scope.rate_limit_type == "model_per_key" and model_limits is not None:
                        metadata.update(_remaining_model_limits(requested_model, model_limits, counted))
                        data["metadata"] = metadata
        except (Exception, asyncio.CancelledError):
            for key, shared, fresh in reservations:
                await self._settle_bucket(
                    key, released=1, tokens=0, initial_slots=-1, initial_rpm=0, refund_rpm=int(fresh), use_redis=shared
                )
            if global_max_parallel_requests is not None:
                await self.internal_usage_cache.async_increment_cache(
                    key="global_max_parallel_requests",
                    value=-1,
                    local_only=True,
                    litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                )
            raise
        if isinstance(step, McpRpmAdmission):
            step.charges = tuple(charges)
        _admitted_request.set(True)

    @with_service_target(RATE_LIMITS_TARGET)
    async def enforce_token_limits_for_frame(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        requested_model: str | None,
        call_type: str = CallTypes.aresponses_websocket.value,
    ) -> None:
        for scope in self._rate_limit_scopes(
            user_api_key_dict, requested_model, _key_model_limits(user_api_key_dict, requested_model)
        ):
            if scope.tpm_limit == sys.maxsize:
                continue
            current = await self._read_bucket(scope.counter_key, user_api_key_dict.parent_otel_span)
            if _limit_reached(current, "current_tpm", scope.tpm_limit):
                self._raise_limit_reached(scope, current, RateLimitType.TOKENS, requested_model)

    async def charge_realtime_turn_usage(
        self, user_api_key_dict: UserAPIKeyAuth, requested_model: str | None, usage: Usage
    ) -> None:
        now: Final = self._clock()
        await self.async_log_success_event(  # pyright: ignore[reportUnknownMemberType]  # legacy callback signature is untyped
            kwargs={
                USAGE_ONLY_SETTLEMENT_KEY: True,
                "litellm_params": {
                    "metadata": {
                        "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
                        "user_api_key_user_id": user_api_key_dict.user_id,
                        "user_api_key_team_id": user_api_key_dict.team_id,
                        "user_api_key_model_max_budget": user_api_key_dict.model_max_budget,  # pyright: ignore[reportUnknownMemberType]  # UserAPIKeyAuth.model_max_budget is a bare dict
                        "user_api_key_metadata": user_api_key_dict.metadata,
                        "user_api_key_team_metadata": user_api_key_dict.team_metadata,
                        "model_group": requested_model,
                    }
                },
                "user": user_api_key_dict.end_user_id,
            },
            response_obj=usage,
            start_time=now,
            end_time=now,
        )

    async def async_release_admitted_max_parallel_requests(self, user_api_key_dict: UserAPIKeyAuth) -> None:
        if not _admitted_request.get():
            return
        _admitted_request.set(False)
        await self.async_release_max_parallel_requests_on_disconnect(user_api_key_dict)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_log_success_event(self, kwargs, response_obj: object, start_time: object, end_time: object) -> None:
        from litellm.proxy.common_utils.callback_utils import (
            get_model_group_from_litellm_kwargs,
        )

        litellm_parent_otel_span: Final[Span | None] = get_parent_otel_span_from_kwargs(kwargs=kwargs)
        try:
            self.print_verbose("INSIDE parallel request limiter ASYNC SUCCESS LOGGING")
            released: Final = _slots_released(kwargs)  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            uncounted_minute_requests: Final = _request_count_for_an_uncounted_minute(
                kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            )

            global_max_parallel_requests: Final = kwargs["litellm_params"]["metadata"].get(
                "global_max_parallel_requests", None
            )
            key_metadata: Final = get_litellm_metadata_from_kwargs(
                kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            )
            user_api_key: Final = key_metadata["user_api_key"]
            user_api_key_user_id: Final = key_metadata.get("user_api_key_user_id", None)
            user_api_key_team_id: Final = key_metadata.get("user_api_key_team_id", None)
            user_api_key_model_max_budget: Final = key_metadata.get("user_api_key_model_max_budget", None)
            user_api_key_end_user_id: Final = kwargs.get("user")

            user_api_key_metadata: Final = key_metadata.get("user_api_key_metadata", {}) or {}
            user_api_key_team_metadata = key_metadata.get("user_api_key_team_metadata", None)
            user_api_key_dict: Final = UserAPIKeyAuth(
                api_key=user_api_key,
                metadata=user_api_key_metadata,
                model_max_budget=user_api_key_model_max_budget or {},
                team_metadata=user_api_key_team_metadata,
            )

            # ------------
            # Setup values
            # ------------

            if global_max_parallel_requests is not None:
                # get value from cache
                _key: Final = "global_max_parallel_requests"
                # decrement
                await self.internal_usage_cache.async_increment_cache(
                    key=_key,
                    value=-released,
                    local_only=True,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                )

            precise_minute: Final = _precise_minute(self._clock())

            total_tokens: Final = _response_total_tokens(
                kwargs,  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                response_obj,
            )

            buckets: Final[dict[str, int]] = {}
            if user_api_key is not None:
                buckets[f"{user_api_key}::{precise_minute}::request_count"] = 0
            routed_model_group: Final = key_metadata.get("model_group")
            model_group: Final = get_model_group_from_litellm_kwargs(kwargs) or (
                routed_model_group if isinstance(routed_model_group, str) else None
            )
            _success_tpm_limit: Final = (
                get_key_model_tpm_limit(user_api_key_dict, model_name=model_group) if model_group is not None else None
            )
            _success_rpm_limit: Final = (
                get_key_model_rpm_limit(user_api_key_dict, model_name=model_group) if model_group is not None else None
            )
            if (
                user_api_key is not None
                and model_group is not None
                and (
                    "model_rpm_limit" in user_api_key_metadata
                    or "model_tpm_limit" in user_api_key_metadata
                    or user_api_key_model_max_budget is not None
                    or _success_tpm_limit is not None
                    or _success_rpm_limit is not None
                )
            ):
                buckets[f"{user_api_key}::{model_group}::{precise_minute}::request_count"] = 0
            for owner in (user_api_key_user_id, user_api_key_team_id, user_api_key_end_user_id):
                if owner is not None:
                    buckets.setdefault(f"{owner}::{precise_minute}::request_count", uncounted_minute_requests)
            for key, initial_rpm in buckets.items():
                await self._settle_bucket(
                    key,
                    released=released,
                    tokens=total_tokens,
                    initial_slots=uncounted_minute_requests,
                    initial_rpm=initial_rpm,
                )
        except Exception as e:
            self.print_verbose(e)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_log_failure_event(self, kwargs, response_obj: object, start_time: object, end_time: object) -> None:
        try:
            self.print_verbose("Inside Max Parallel Request Failure Hook")
            litellm_parent_otel_span: Final[Span | None] = get_parent_otel_span_from_kwargs(kwargs=kwargs)
            _metadata: Final = kwargs["litellm_params"].get("metadata", {}) or {}
            released: Final = _slots_released(kwargs)  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            global_max_parallel_requests: Final = _metadata.get("global_max_parallel_requests", None)
            user_api_key: Final = get_litellm_metadata_from_kwargs(
                kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            ).get("user_api_key", None)
            self.print_verbose(f"user_api_key: [set={user_api_key is not None}]")
            if user_api_key is None:
                return

            ## decrement call count if call failed
            if CommonProxyErrors.max_parallel_request_limit_reached.value in str(kwargs["exception"]):
                pass  # ignore failed calls due to max limit being reached
            else:
                # ------------
                # Setup values
                # ------------

                if global_max_parallel_requests is not None:
                    # get value from cache
                    _key: Final = "global_max_parallel_requests"
                    (
                        await self.internal_usage_cache.async_get_cache(
                            key=_key,
                            local_only=True,
                            litellm_parent_otel_span=litellm_parent_otel_span,
                        )
                    )
                    # decrement
                    await self.internal_usage_cache.async_increment_cache(
                        key=_key,
                        value=-released,
                        local_only=True,
                        litellm_parent_otel_span=litellm_parent_otel_span,
                    )

                precise_minute: Final = _precise_minute(self._clock())

                request_count_api_key: Final = f"{user_api_key}::{precise_minute}::request_count"

                await self._settle_bucket(
                    request_count_api_key,
                    released=released,
                    tokens=0,
                    initial_slots=_request_count_for_an_uncounted_minute(
                        kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                    ),
                    initial_rpm=0,
                )
        except Exception as e:
            verbose_proxy_logger.exception("Inside Parallel Request Limiter: An exception occurred - %s", e)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_release_max_parallel_requests_on_disconnect(self, user_api_key_dict: UserAPIKeyAuth) -> None:
        """Release the slot ``async_pre_call_hook`` took for a connection whose per-turn callbacks released none."""
        from litellm.proxy.proxy_server import (
            general_settings,  # pyright: ignore[reportUnknownVariableType]  # module-level settings dict is untyped
        )

        now: Final = self._clock()
        await self.async_log_success_event(  # pyright: ignore[reportUnknownMemberType]  # legacy callback signature is untyped
            kwargs={
                "litellm_params": {
                    "metadata": {
                        "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
                        "user_api_key_user_id": user_api_key_dict.user_id,
                        "user_api_key_team_id": user_api_key_dict.team_id,
                        "user_api_key_model_max_budget": user_api_key_dict.model_max_budget,  # pyright: ignore[reportUnknownMemberType]  # UserAPIKeyAuth.model_max_budget is a bare dict
                        "global_max_parallel_requests": general_settings.get(  # pyright: ignore[reportUnknownMemberType]  # module-level settings dict is untyped
                            "global_max_parallel_requests"
                        ),
                    }
                },
                "user": user_api_key_dict.end_user_id,
            },
            response_obj=None,
            start_time=now,
            end_time=now,
        )

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_release_slot_before_logging(self, logging_obj: "LiteLLMLoggingObj") -> None:
        now: Final = self._clock()
        details: Final[Mapping[str, object]] = logging_obj.model_call_details
        await self.async_log_success_event(  # pyright: ignore[reportUnknownMemberType]  # legacy callback signature is untyped
            kwargs={"litellm_params": details.get("litellm_params"), "user": details.get("user")},
            response_obj=None,
            start_time=now,
            end_time=now,
        )
        released: Final = {SLOT_RELEASED_BEFORE_LOGGING: True}
        logging_obj.model_call_details |= released  # rebind-ok: the row's details reach its later success callback

    async def get_internal_user_object(
        self,
        user_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> Mapping[str, object] | None:
        """
        Helper to get the 'Internal User Object'

        It uses the `get_user_object` function from `litellm.proxy.auth.auth_checks`

        We need this because the UserApiKeyAuth object does not contain the rpm/tpm limits for a User AND there could be a perf impact by additionally reading the UserTable.
        """
        from litellm._logging import verbose_proxy_logger
        from litellm.proxy.auth.auth_checks import get_user_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        try:
            _user_id_rate_limits: Final = await get_user_object(
                user_id=user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                parent_otel_span=user_api_key_dict.parent_otel_span,
                proxy_logging_obj=None,
            )

            if _user_id_rate_limits is None:
                return None

            return _user_id_rate_limits.model_dump()
        except Exception as e:
            verbose_proxy_logger.debug("Parallel Request Limiter: Error getting user object", str(e))
            return None

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
    ) -> None:
        """
        Retrieve the key's remaining rate limits.
        """
        api_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
        precise_minute: Final = _precise_minute(self._clock())
        request_count_api_key: Final = f"{api_key}::{precise_minute}::request_count"
        current: Final = await self._read_bucket(request_count_api_key, user_api_key_dict.parent_otel_span)

        key_remaining_rpm_limit: int | None = None
        key_rpm_limit: int | None = None
        key_remaining_tpm_limit: int | None = None
        key_tpm_limit: int | None = None
        if current is not None:
            if user_api_key_dict.rpm_limit is not None:
                key_remaining_rpm_limit = user_api_key_dict.rpm_limit - current["current_rpm"]
                key_rpm_limit = user_api_key_dict.rpm_limit
            if user_api_key_dict.tpm_limit is not None:
                key_remaining_tpm_limit = user_api_key_dict.tpm_limit - current["current_tpm"]
                key_tpm_limit = user_api_key_dict.tpm_limit

        _hidden_params = getattr(response, "_hidden_params", None)
        if _hidden_params is not None and (isinstance(_hidden_params, BaseModel) or isinstance(_hidden_params, dict)):
            if isinstance(_hidden_params, BaseModel):
                _hidden_params = _hidden_params.model_dump()

            _additional_headers: Final = _hidden_params.get("additional_headers", {}) or {}

            if key_remaining_rpm_limit is not None:
                _additional_headers["x-ratelimit-remaining-requests"] = key_remaining_rpm_limit
            if key_rpm_limit is not None:
                _additional_headers["x-ratelimit-limit-requests"] = key_rpm_limit
            if key_remaining_tpm_limit is not None:
                _additional_headers["x-ratelimit-remaining-tokens"] = key_remaining_tpm_limit
            if key_tpm_limit is not None:
                _additional_headers["x-ratelimit-limit-tokens"] = key_tpm_limit

            setattr(
                response,
                "_hidden_params",
                {**_hidden_params, "additional_headers": _additional_headers},
            )

            await super().async_post_call_success_hook(data, user_api_key_dict, response)


PROXY_MaxParallelRequestsHandler: Final = _PROXY_MaxParallelRequestsHandler
