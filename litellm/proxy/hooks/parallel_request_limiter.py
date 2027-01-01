import asyncio
import sys
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, NoReturn, TypeAlias

from pydantic import BaseModel, TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm import DualCache, EmbeddingResponse, ModelResponse, TextCompletionResponse
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import REALTIME_SESSION_SLOT_RELEASED_KEY, USAGE_ONLY_SETTLEMENT_KEY
from litellm.exceptions import RateLimitType
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    get_litellm_metadata_from_kwargs,
    get_metadata_variable_name_from_kwargs,
    get_parent_otel_span_from_kwargs,
    logged_litellm_metadata,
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
from litellm.redis.stores.rate_limits import RATE_LIMITS_TARGET
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.proxy.auth.user_api_key_auth import is_own_jwt_session_key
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
GLOBAL_PARALLEL_SLOT_KEY: Final = "legacy_global_parallel_request_slot"
_GLOBAL_PARALLEL_REQUESTS_COUNTER: Final = "global_max_parallel_requests"


class GlobalParallelSlot:
    """The `global_max_parallel_requests` slot one request's pre-call took, given back at most once."""

    __slots__ = ("_held", "call_id")

    def __init__(self, call_id: object) -> None:
        self._held = True
        self.call_id: Final = call_id

    def give_back(self) -> bool:
        held: Final = self._held
        self._held = False
        return held


_taken_global_slot: Final[ContextVar[GlobalParallelSlot | None]] = ContextVar(
    "legacy_global_parallel_request_slot", default=None
)


def _global_slots_held_here() -> tuple[GlobalParallelSlot | None, GlobalParallelSlot | None]:
    """The slot the pre-call left in this context, then the one it left on the request stash, which a context the
    proxy forked from the request before the pre-call ran, such as an SSE keepalive's relay, shares with it."""
    from litellm.proxy.hooks.parallel_request_limiter_v3 import get_request_stash

    stash: Final = get_request_stash()
    return _taken_global_slot.get(), None if stash is None else stash.legacy_global_slot


def _global_slot_held_here() -> GlobalParallelSlot | None:
    return next((slot for slot in _global_slots_held_here() if slot is not None), None)


def _global_slot_of(request: Mapping[str, object]) -> GlobalParallelSlot | None:
    """The slot a log or the end of a request gives back. The request's logging object carries it. Otherwise the
    context its pre-call ran in holds it, for the same call only."""
    logged: Final = request.get(GLOBAL_PARALLEL_SLOT_KEY)
    if isinstance(logged, GlobalParallelSlot):
        return logged
    call_id: Final = request.get("litellm_call_id")
    if call_id is None:
        return None
    return next((slot for slot in _global_slots_held_here() if slot is not None and slot.call_id == call_id), None)


def _hold_global_slot(slot: GlobalParallelSlot, data: Mapping[str, object]) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.hooks.parallel_request_limiter_v3 import get_request_stash

    _ = _taken_global_slot.set(slot)
    stash: Final = get_request_stash()
    if stash is not None:
        stash.legacy_global_slot = slot
    logging_obj: Final = data.get("litellm_logging_obj")
    if isinstance(logging_obj, Logging):
        logging_obj.model_call_details |= {GLOBAL_PARALLEL_SLOT_KEY: slot}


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
_CACHED_REQUEST_COUNT: Final[TypeAdapter[int | None]] = TypeAdapter(int | None)
_GLOBAL_PARALLEL_REQUEST_LIMIT: Final[TypeAdapter[int | None]] = TypeAdapter(int | None)
_REQUEST_FIELDS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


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


def _global_limit_of(data: Mapping[str, object], call_type: str) -> int | None:
    """The global limit a call counts against. A socket reads the bucket the proxy stamped. Every other call reads
    what `logged_litellm_metadata` builds, so Messages and Responses count beside chat, and the other
    `litellm_metadata` routes, such as batches and files, do not count."""
    stamped_on: Final = (
        data.get(get_metadata_variable_name_from_kwargs(data))
        if call_type in _CONNECTION_SCOPED_CALL_TYPES
        else logged_litellm_metadata(data, call_type, {})
    )
    return _GLOBAL_PARALLEL_REQUEST_LIMIT.validate_python(
        (as_str_mapping(stamped_on) or {}).get("global_max_parallel_requests")
    )


def _released_by_its_request(kwargs: Mapping[str, object]) -> bool:
    return (
        kwargs.get(USAGE_ONLY_SETTLEMENT_KEY) is True
        or kwargs.get(SLOT_RELEASED_BEFORE_LOGGING) is True
        or kwargs.get(REALTIME_SESSION_SLOT_RELEASED_KEY) is True
    )


def _request_count_for_an_uncounted_minute(kwargs: Mapping[str, object]) -> int:
    return 0 if _released_by_its_request(kwargs) else 1


_RateLimitScopeType: TypeAlias = Literal["key", "model_per_key", "user", "customer", "team"]
_Counter: TypeAlias = Literal["current_requests", "current_tpm", "current_rpm"]


@dataclass(frozen=True, slots=True)
class _RateLimitScope:
    rate_limit_type: _RateLimitScopeType
    counter_key: str
    current: Mapping[str, int] | None
    max_parallel_requests: int
    tpm_limit: int
    rpm_limit: int


@dataclass(frozen=True, slots=True)
class _KeyModelLimits:
    tpm_limit: int | None
    rpm_limit: int | None


def _limit_or_unlimited(limit: int | None) -> int:
    return sys.maxsize if limit is None else limit


def _limit_reached(current: Mapping[str, int] | None, counter: _Counter, limit: int) -> bool:
    return limit == 0 if current is None else int(current[counter]) >= limit


def _reached_limit(scope: _RateLimitScope) -> RateLimitType | None:
    dimensions: Final[tuple[tuple[RateLimitType, _Counter, int], ...]] = (
        (RateLimitType.CONCURRENT_REQUESTS, "current_requests", scope.max_parallel_requests),
        (RateLimitType.TOKENS, "current_tpm", scope.tpm_limit),
        (RateLimitType.REQUESTS, "current_rpm", scope.rpm_limit),
    )
    return next(
        (limit_type for limit_type, counter, limit in dimensions if _limit_reached(scope.current, counter, limit)),
        None,
    )


def _token_limit_reached(scope: _RateLimitScope) -> bool:
    return _limit_reached(scope.current, "current_tpm", scope.tpm_limit)


def _model_limit(limits: Mapping[str, int] | None, model: str | None) -> int | None:
    return limits.get(model) if limits and model is not None else None


def _unless_session_key(api_key: str | None, metadata: Mapping[str, object]) -> str | None:
    return None if is_own_jwt_session_key(api_key, metadata.get("user_api_key_user_id")) else api_key


def _key_model_limits(user_api_key_dict: UserAPIKeyAuth, model: str | None) -> _KeyModelLimits | None:
    tpm_limits: Final = get_key_model_tpm_limit(user_api_key_dict, model_name=model)
    rpm_limits: Final = get_key_model_rpm_limit(user_api_key_dict, model_name=model)
    if tpm_limits is None and rpm_limits is None:
        return None
    return _KeyModelLimits(tpm_limit=_model_limit(tpm_limits, model), rpm_limit=_model_limit(rpm_limits, model))


def _remaining_model_limits(
    model: str | None, limits: _KeyModelLimits, counted: Mapping[str, int]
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


class CacheObject(TypedDict):
    current_global_requests: dict | None
    request_count_api_key: dict | None
    request_count_api_key_model: dict | None
    request_count_user_id: dict | None
    request_count_team_id: dict | None
    request_count_end_user_id: dict | None


_admission_write: Final[ContextVar["asyncio.Task[None] | None"]] = ContextVar(
    "legacy_parallel_request_admission_write", default=None
)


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

    @with_service_target(RATE_LIMITS_TARGET)
    async def check_key_in_limits(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,
        max_parallel_requests: int,
        tpm_limit: int,
        rpm_limit: int,
        current: Mapping[str, int] | None,
        request_count_api_key: str,
        rate_limit_type: _RateLimitScopeType,
        values_to_update_in_cache: list[tuple[str, object]],
    ) -> dict:
        verbose_proxy_logger.info("Current Usage of %s in this minute: %s", rate_limit_type, current)
        scope: Final = _RateLimitScope(
            rate_limit_type=rate_limit_type,
            counter_key=request_count_api_key,
            current=current,
            max_parallel_requests=max_parallel_requests,
            tpm_limit=tpm_limit,
            rpm_limit=rpm_limit,
        )
        reached: Final = _reached_limit(scope)
        if reached is not None:
            self._raise_limit_reached(scope, reached, data.get("model") if data else None)
        new_val: Final = (
            {"current_requests": 1, "current_tpm": 0, "current_rpm": 1}
            if current is None
            else {
                "current_requests": current["current_requests"] + 1,
                "current_tpm": current["current_tpm"],
                "current_rpm": current["current_rpm"] + 1,
            }
        )
        values_to_update_in_cache.append((request_count_api_key, new_val))
        await self.internal_usage_cache.async_batch_set_cache(
            cache_list=values_to_update_in_cache,
            ttl=60,
            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
            local_only=True,
        )
        return new_val

    def _raise_limit_reached(
        self, scope: _RateLimitScope, reached: RateLimitType, requested_model: str | None
    ) -> NoReturn:
        if scope.current is None:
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
                f"current rpm: {scope.current['current_rpm']}, rpm limit: {scope.rpm_limit}, "
                f"current tpm: {scope.current['current_tpm']}, tpm limit: {scope.tpm_limit}, "
                f"current max_parallel_requests: {scope.current['current_requests']}, "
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
        all-zeros base case in ``check_key_in_limits``). Callers that know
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

    @with_service_target(RATE_LIMITS_TARGET)
    async def get_all_cache_objects(
        self,
        current_global_requests: str | None,
        request_count_api_key: str | None,
        request_count_api_key_model: str | None,
        request_count_user_id: str | None,
        request_count_team_id: str | None,
        request_count_end_user_id: str | None,
        parent_otel_span: Span | None = None,
    ) -> CacheObject:
        keys: Final = [
            current_global_requests,
            request_count_api_key,
            request_count_api_key_model,
            request_count_user_id,
            request_count_team_id,
            request_count_end_user_id,
        ]
        results: Final = await self.internal_usage_cache.async_batch_get_cache(
            keys=keys,
            parent_otel_span=parent_otel_span,
        )

        if results is None:
            return CacheObject(
                current_global_requests=None,
                request_count_api_key=None,
                request_count_api_key_model=None,
                request_count_user_id=None,
                request_count_team_id=None,
                request_count_end_user_id=None,
            )

        return CacheObject(
            current_global_requests=results[0],
            request_count_api_key=results[1],
            request_count_api_key_model=results[2],
            request_count_user_id=results[3],
            request_count_team_id=results[4],
            request_count_end_user_id=results[5],
        )

    @with_service_target(RATE_LIMITS_TARGET)
    async def _rate_limit_scopes(
        self, user_api_key_dict: UserAPIKeyAuth, model: str | None, model_limits: _KeyModelLimits | None
    ) -> tuple[_RateLimitScope, ...]:
        api_key: Final = LiteLLMProxyRequestSetup.get_own_api_key(user_api_key_dict)
        precise_minute: Final = _precise_minute(self._clock())
        key_counter: Final = f"{api_key}::{precise_minute}::request_count"
        key_model_counter: Final = f"{api_key}::{model}::{precise_minute}::request_count"
        user_counter: Final = f"{user_api_key_dict.user_id}::{precise_minute}::request_count"
        team_counter: Final = f"{user_api_key_dict.team_id}::{precise_minute}::request_count"
        end_user_counter: Final = f"{user_api_key_dict.end_user_id}::{precise_minute}::request_count"
        cache_objects: Final = await self.get_all_cache_objects(
            current_global_requests=None,
            request_count_api_key=key_counter if api_key is not None else None,
            request_count_api_key_model=key_model_counter if api_key is not None and model is not None else None,
            request_count_user_id=user_counter if user_api_key_dict.user_id is not None else None,
            request_count_team_id=team_counter if user_api_key_dict.team_id is not None else None,
            request_count_end_user_id=end_user_counter if user_api_key_dict.end_user_id is not None else None,
            parent_otel_span=user_api_key_dict.parent_otel_span,
        )
        throttle_pct: Final = user_api_key_dict.budget_throttle_pct
        scopes: Final = (
            _RateLimitScope(
                rate_limit_type="key",
                counter_key=key_counter,
                current=cache_objects["request_count_api_key"],
                max_parallel_requests=_limit_or_unlimited(user_api_key_dict.max_parallel_requests),
                tpm_limit=_limit_or_unlimited(throttled_limit(user_api_key_dict.tpm_limit, throttle_pct)),
                rpm_limit=_limit_or_unlimited(throttled_limit(user_api_key_dict.rpm_limit, throttle_pct)),
            )
            if api_key is not None
            else None,
            _RateLimitScope(
                rate_limit_type="model_per_key",
                counter_key=key_model_counter,
                current=cache_objects["request_count_api_key_model"],
                max_parallel_requests=sys.maxsize,
                tpm_limit=_limit_or_unlimited(model_limits.tpm_limit),
                rpm_limit=_limit_or_unlimited(model_limits.rpm_limit),
            )
            if model_limits is not None
            else None,
            _RateLimitScope(
                rate_limit_type="user",
                counter_key=user_counter,
                current=cache_objects["request_count_user_id"],
                max_parallel_requests=sys.maxsize,
                tpm_limit=_limit_or_unlimited(user_api_key_dict.user_tpm_limit),
                rpm_limit=_limit_or_unlimited(user_api_key_dict.user_rpm_limit),
            )
            if user_api_key_dict.user_id is not None
            else None,
            _RateLimitScope(
                rate_limit_type="team",
                counter_key=team_counter,
                current=cache_objects["request_count_team_id"],
                max_parallel_requests=sys.maxsize,
                tpm_limit=_limit_or_unlimited(user_api_key_dict.team_tpm_limit),
                rpm_limit=_limit_or_unlimited(user_api_key_dict.team_rpm_limit),
            )
            if user_api_key_dict.team_id is not None
            else None,
            _RateLimitScope(
                rate_limit_type="customer",
                counter_key=end_user_counter,
                current=cache_objects["request_count_end_user_id"],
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
        data: dict,
        call_type: str,
    ) -> None:
        self.print_verbose("Inside Max Parallel Request Pre-Call Hook")
        if data is None:
            data = {}
        request_fields: Final = _REQUEST_FIELDS.validate_python(data)

        values_to_update_in_cache: list[
            tuple[str, object]
        ] = []  # values that need to get updated in cache, will run a batch_set_cache after this function

        global_slot: Final = await self._take_global_slot(
            _global_limit_of(request_fields, call_type), request_fields, user_api_key_dict.parent_otel_span
        )
        _model: Final = data.get("model", None)
        try:
            model_limits: Final = _key_model_limits(user_api_key_dict, _model)
            for scope in await self._rate_limit_scopes(user_api_key_dict, _model, model_limits):
                await self._admit_scope(
                    user_api_key_dict, cache, data, call_type, scope, model_limits, values_to_update_in_cache
                )
        except BaseException:
            await self._give_back_global_slot(global_slot, user_api_key_dict.parent_otel_span)
            raise
        if global_slot is not None:
            _hold_global_slot(global_slot, request_fields)

        _admission_write.set(
            asyncio.create_task(
                self.internal_usage_cache.async_batch_set_cache(
                    cache_list=values_to_update_in_cache,
                    ttl=60,
                    litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                )  # don't block execution for cache updates
            )
        )

    async def _take_global_slot(
        self, global_limit: int | None, data: Mapping[str, object], parent_otel_span: Span | None
    ) -> GlobalParallelSlot | None:
        if global_limit is None:
            return None
        current_global_requests: Final = (
            _CACHED_REQUEST_COUNT.validate_python(
                await self.internal_usage_cache.async_get_cache(
                    key=_GLOBAL_PARALLEL_REQUESTS_COUNTER,
                    local_only=True,
                    litellm_parent_otel_span=parent_otel_span,
                )
            )
            or 0
        )
        if current_global_requests >= global_limit:
            requested_model: Final = data.get("model")
            self.raise_rate_limit_error(
                additional_details=f"Hit Global Limit: Limit={global_limit}, current: {current_global_requests}",
                requested_model=requested_model if isinstance(requested_model, str) else None,
            )
        await self.internal_usage_cache.async_increment_cache(
            key=_GLOBAL_PARALLEL_REQUESTS_COUNTER,
            value=1,
            local_only=True,
            litellm_parent_otel_span=parent_otel_span,
        )
        return GlobalParallelSlot(call_id=data.get("litellm_call_id"))

    async def _give_back_global_slot(self, slot: GlobalParallelSlot | None, parent_otel_span: Span | None) -> None:
        if slot is None or not slot.give_back():
            return
        await self.internal_usage_cache.async_increment_cache(
            key=_GLOBAL_PARALLEL_REQUESTS_COUNTER,
            value=-1,
            local_only=True,
            litellm_parent_otel_span=parent_otel_span,
        )

    async def _admit_scope(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,
        scope: _RateLimitScope,
        model_limits: _KeyModelLimits | None,
        values_to_update_in_cache: list[tuple[str, object]],
    ) -> None:
        counted: Final = await self.check_key_in_limits(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type=call_type,
            max_parallel_requests=scope.max_parallel_requests,
            current=scope.current,
            request_count_api_key=scope.counter_key,
            tpm_limit=scope.tpm_limit,
            rpm_limit=scope.rpm_limit,
            rate_limit_type=scope.rate_limit_type,
            values_to_update_in_cache=values_to_update_in_cache,
        )
        if scope.rate_limit_type != "model_per_key" or model_limits is None:
            return
        if "metadata" not in data:
            data["metadata"] = {}
        data["metadata"].update(_remaining_model_limits(data.get("model"), model_limits, counted))

    @with_service_target(RATE_LIMITS_TARGET)
    async def enforce_token_limits_for_frame(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        requested_model: str | None,
        call_type: str = CallTypes.aresponses_websocket.value,
    ) -> None:
        scopes: Final = await self._rate_limit_scopes(
            user_api_key_dict, requested_model, _key_model_limits(user_api_key_dict, requested_model)
        )
        refused: Final = next((scope for scope in scopes if _token_limit_reached(scope)), None)
        if refused is not None:
            self._raise_limit_reached(refused, RateLimitType.TOKENS, requested_model)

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
        """Release the slot this request's ``async_pre_call_hook`` took, once its counter write has landed, and
        nothing when it never admitted."""
        admission_write: Final = _admission_write.get()
        if admission_write is None:
            return
        _admission_write.set(None)
        await admission_write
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
            if released:
                await self._give_back_global_slot(
                    _global_slot_of(kwargs),  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                    litellm_parent_otel_span,
                )
            uncounted_minute_requests: Final = _request_count_for_an_uncounted_minute(
                kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            )

            key_metadata: Final = get_litellm_metadata_from_kwargs(
                kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            )
            user_api_key: Final = _unless_session_key(key_metadata["user_api_key"], key_metadata)  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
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

            precise_minute: Final = _precise_minute(self._clock())

            total_tokens: Final = _response_total_tokens(
                kwargs,  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                response_obj,
            )

            # ------------
            # Update usage - API Key
            # ------------

            values_to_update_in_cache: Final[list[tuple[str, object]]] = []

            if user_api_key is not None:
                request_count_api_key = f"{user_api_key}::{precise_minute}::request_count"

                current: dict[str, int] = await self.internal_usage_cache.async_get_cache(
                    key=request_count_api_key,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                ) or {
                    "current_requests": uncounted_minute_requests,
                    "current_tpm": 0,
                    "current_rpm": 0,
                }

                new_val = {
                    "current_requests": max(current["current_requests"] - released, 0),
                    "current_tpm": current["current_tpm"] + total_tokens,
                    "current_rpm": current["current_rpm"],
                }

                self.print_verbose(f"updated_value in success call: {new_val}, precise_minute: {precise_minute}")
                values_to_update_in_cache.append((request_count_api_key, new_val))

            # ------------
            # Update usage - model group + API Key
            # ------------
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
                request_count_api_key = f"{user_api_key}::{model_group}::{precise_minute}::request_count"

                current = await self.internal_usage_cache.async_get_cache(
                    key=request_count_api_key,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                ) or {
                    "current_requests": uncounted_minute_requests,
                    "current_tpm": 0,
                    "current_rpm": 0,
                }

                new_val = {
                    "current_requests": max(current["current_requests"] - released, 0),
                    "current_tpm": current["current_tpm"] + total_tokens,
                    "current_rpm": current["current_rpm"],
                }

                self.print_verbose(f"updated_value in success call: {new_val}, precise_minute: {precise_minute}")
                values_to_update_in_cache.append((request_count_api_key, new_val))

            # ------------
            # Update usage - User
            # ------------
            if user_api_key_user_id is not None:
                request_count_api_key = f"{user_api_key_user_id}::{precise_minute}::request_count"

                current = await self.internal_usage_cache.async_get_cache(
                    key=request_count_api_key,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                ) or {
                    "current_requests": uncounted_minute_requests,
                    "current_tpm": 0,
                    "current_rpm": uncounted_minute_requests,
                }

                new_val = {
                    "current_requests": max(current["current_requests"] - released, 0),
                    "current_tpm": current["current_tpm"] + total_tokens,
                    "current_rpm": current["current_rpm"],
                }

                self.print_verbose(f"updated_value in success call: {new_val}, precise_minute: {precise_minute}")
                values_to_update_in_cache.append((request_count_api_key, new_val))

            # ------------
            # Update usage - Team
            # ------------
            if user_api_key_team_id is not None:
                request_count_api_key = f"{user_api_key_team_id}::{precise_minute}::request_count"

                current = await self.internal_usage_cache.async_get_cache(
                    key=request_count_api_key,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                ) or {
                    "current_requests": uncounted_minute_requests,
                    "current_tpm": 0,
                    "current_rpm": uncounted_minute_requests,
                }

                new_val = {
                    "current_requests": max(current["current_requests"] - released, 0),
                    "current_tpm": current["current_tpm"] + total_tokens,
                    "current_rpm": current["current_rpm"],
                }

                self.print_verbose(f"updated_value in success call: {new_val}, precise_minute: {precise_minute}")
                values_to_update_in_cache.append((request_count_api_key, new_val))

            # ------------
            # Update usage - End User
            # ------------
            if user_api_key_end_user_id is not None:
                request_count_api_key = f"{user_api_key_end_user_id}::{precise_minute}::request_count"

                current = await self.internal_usage_cache.async_get_cache(
                    key=request_count_api_key,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                ) or {
                    "current_requests": uncounted_minute_requests,
                    "current_tpm": 0,
                    "current_rpm": uncounted_minute_requests,
                }

                new_val = {
                    "current_requests": max(current["current_requests"] - released, 0),
                    "current_tpm": current["current_tpm"] + total_tokens,
                    "current_rpm": current["current_rpm"],
                }

                self.print_verbose(f"updated_value in success call: {new_val}, precise_minute: {precise_minute}")
                values_to_update_in_cache.append((request_count_api_key, new_val))

            await self.internal_usage_cache.async_batch_set_cache(
                cache_list=values_to_update_in_cache,
                ttl=60,
                litellm_parent_otel_span=litellm_parent_otel_span,
            )
        except Exception as e:
            self.print_verbose(e)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_log_failure_event(self, kwargs, response_obj: object, start_time: object, end_time: object) -> None:
        try:
            self.print_verbose("Inside Max Parallel Request Failure Hook")
            litellm_parent_otel_span: Final[Span | None] = get_parent_otel_span_from_kwargs(kwargs=kwargs)
            released: Final = _slots_released(kwargs)  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            if released:
                await self._give_back_global_slot(
                    _global_slot_of(kwargs),  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                    litellm_parent_otel_span,
                )
            key_metadata: Final = get_litellm_metadata_from_kwargs(
                kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            )
            user_api_key: Final = _unless_session_key(key_metadata.get("user_api_key"), key_metadata)  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
            self.print_verbose(f"user_api_key: [set={user_api_key is not None}]")

            ## decrement call count if call failed
            if CommonProxyErrors.max_parallel_request_limit_reached.value in str(kwargs["exception"]):
                pass  # ignore failed calls due to max limit being reached
            else:
                if user_api_key is None:
                    return

                precise_minute: Final = _precise_minute(self._clock())

                request_count_api_key: Final = f"{user_api_key}::{precise_minute}::request_count"

                # ------------
                # Update usage
                # ------------
                current: Final = await self.internal_usage_cache.async_get_cache(
                    key=request_count_api_key,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                ) or {
                    "current_requests": _request_count_for_an_uncounted_minute(
                        kwargs  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                    ),
                    "current_tpm": 0,
                    "current_rpm": 0,
                }

                new_val: Final = {
                    "current_requests": max(current["current_requests"] - released, 0),
                    "current_tpm": current["current_tpm"],
                    "current_rpm": current["current_rpm"],
                }

                self.print_verbose(f"updated_value in failure call: {new_val}")
                await self.internal_usage_cache.async_set_cache(
                    request_count_api_key,
                    new_val,
                    ttl=60,
                    litellm_parent_otel_span=litellm_parent_otel_span,
                )  # save in cache for up to 1 min.
        except Exception as e:
            verbose_proxy_logger.exception("Inside Parallel Request Limiter: An exception occurred - %s", e)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_release_max_parallel_requests_on_disconnect(self, user_api_key_dict: UserAPIKeyAuth) -> None:
        """Release the slot ``async_pre_call_hook`` took for a connection whose per-turn callbacks released none."""
        now: Final = self._clock()
        await self.async_log_success_event(  # pyright: ignore[reportUnknownMemberType]  # legacy callback signature is untyped
            kwargs={
                GLOBAL_PARALLEL_SLOT_KEY: _global_slot_held_here(),
                "litellm_params": {
                    "metadata": {
                        "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
                        "user_api_key_user_id": user_api_key_dict.user_id,
                        "user_api_key_team_id": user_api_key_dict.team_id,
                        "user_api_key_model_max_budget": user_api_key_dict.model_max_budget,  # pyright: ignore[reportUnknownMemberType]  # UserAPIKeyAuth.model_max_budget is a bare dict
                    }
                },
                "user": user_api_key_dict.end_user_id,
            },
            response_obj=None,
            start_time=now,
            end_time=now,
        )

    async def release_realtime_session_slot(self, user_api_key_dict: UserAPIKeyAuth) -> None:
        await self.async_release_max_parallel_requests_on_disconnect(user_api_key_dict)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_release_request_global_slot(self) -> None:
        """Give back the global slot of a request that ended without a log, such as a stream its client left."""
        await self._give_back_global_slot(_global_slot_held_here(), None)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],  # mutable-ok: the base hook declares this parameter as a dict
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        """Give back the global slot of a request that ended in an error or a guardrail's answer, which not every
        way of ending logs."""
        await self._give_back_global_slot(_global_slot_of(request_data), user_api_key_dict.parent_otel_span)

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_release_slot_before_logging(self, logging_obj: "LiteLLMLoggingObj") -> None:
        now: Final = self._clock()
        details: Final[Mapping[str, object]] = logging_obj.model_call_details
        await self.async_log_success_event(  # pyright: ignore[reportUnknownMemberType]  # legacy callback signature is untyped
            kwargs={
                GLOBAL_PARALLEL_SLOT_KEY: details.get(GLOBAL_PARALLEL_SLOT_KEY),
                "litellm_call_id": details.get("litellm_call_id"),
                "litellm_params": details.get("litellm_params"),
                "user": details.get("user"),
            },
            response_obj=None,
            start_time=now,
            end_time=now,
        )
        released: Final = {SLOT_RELEASED_BEFORE_LOGGING: True}
        logging_obj.model_call_details |= released  # rebind-ok: the row's details reach its later success callback

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
    ) -> None:
        """
        Retrieve the key's remaining rate limits.
        """
        api_key: Final = LiteLLMProxyRequestSetup.get_own_api_key(user_api_key_dict)
        precise_minute: Final = _precise_minute(self._clock())
        request_count_api_key: Final = f"{api_key}::{precise_minute}::request_count"
        current: Final[CurrentItemRateLimit | None] = await self.internal_usage_cache.async_get_cache(
            key=request_count_api_key,
            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
        )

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
