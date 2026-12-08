import asyncio
import sys
from collections.abc import Callable, Mapping
from contextvars import Context, ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property
from time import monotonic
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, NoReturn, TypeAlias
from uuid import uuid4

from pydantic import BaseModel, TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm import DualCache, EmbeddingResponse, ModelResponse, TextCompletionResponse
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_batch import Batch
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
from litellm.proxy.hooks.parallel_request_limiter_v3 import native_rate_limit_store
from litellm.proxy.hooks.rate_limiter_utils import resolve_llm_provider_for_rate_limit, socket_session_usage
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.middleware.redis_request_batch_middleware import legacy_parallel_slots
from litellm.redis.stores.rate_limits import RATE_LIMITS_TARGET, GaugeOverLimit, RateLimitScope, RateLimitStore
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.rust_bridge._rust import RedisStoreError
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
# Soniox caps a stream at 300 minutes. Allow time for setup and transport teardown.
_NATIVE_WEBSOCKET_SLOT_TTL_SECONDS: Final = 6 * 60 * 60
_SHARED_RELEASE_RETRY_SECONDS: Final = 2
_TRANSIENT_REDIS_ERRORS: Final = (("timeout",), ("breaker_open",), ("transport",))
_SharedSlot: TypeAlias = tuple[RateLimitScope, str]
_LocalSharedSlots: TypeAlias = dict[RateLimitScope, dict[str, bool]]
_PendingReleases: TypeAlias = dict[_SharedSlot, float]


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
_CACHED_REQUEST_COUNT: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)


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
    return 0 if _released_by_its_request(kwargs) or _is_websocket_passthrough_row(kwargs) else 1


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


def _reached_limit(scope: _RateLimitScope, carried_websockets: int) -> RateLimitType | None:
    dimensions: Final[tuple[tuple[RateLimitType, _Counter, int], ...]] = (
        (
            RateLimitType.CONCURRENT_REQUESTS,
            "current_requests",
            max(0, scope.max_parallel_requests - carried_websockets),
        ),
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


@dataclass(frozen=True, slots=True)
class _LegacyParallelAdmission:
    write: asyncio.Task[None]
    has_global_slot: bool
    websocket_slot: str | None
    shared_slot: tuple[RateLimitScope, str] | None


_admission_write: Final[ContextVar[_LegacyParallelAdmission | None]] = ContextVar(
    "legacy_parallel_request_admission_write", default=None
)
legacy_websocket_slot_id: Final[ContextVar[str | None]] = ContextVar("legacy_websocket_slot_id", default=None)


class _PROXY_MaxParallelRequestsHandler(CustomLogger):
    # Class variables or attributes
    def __init__(self, internal_usage_cache: InternalUsageCache, *, clock: Callable[[], datetime] = datetime.now):
        self.internal_usage_cache = internal_usage_cache
        self._clock: Final = clock
        # Native sockets can outlive the legacy cache's TTL.
        self._global_websocket_slots: Final[set[str]] = set()  # mutable-ok: tracks sockets until they close
        self._key_websocket_slots: Final[dict[str, set[str]]] = {}  # mutable-ok: tracks live sockets by key
        self._shared_key_slots: Final[_LocalSharedSlots] = {}
        self._pending_shared_releases: Final[_PendingReleases] = {}
        self._shared_release_retry: asyncio.Task[None] | None = None

    @cached_property
    def _shared_rate_limits(self) -> RateLimitStore:
        return native_rate_limit_store(self.internal_usage_cache.dual_cache)

    def _shared_parallel_key(self, auth: UserAPIKeyAuth) -> RateLimitScope | None:
        key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(auth)
        if key is None or self.internal_usage_cache.dual_cache.redis_cache is None:
            return None
        return RateLimitScope("legacy_parallel_key", key)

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
        *,
        native_websocket: bool = False,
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
        api_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
        locally_carried: Final = (
            len(self._key_websocket_slots.get(api_key, ())) if rate_limit_type == "key" and api_key is not None else 0
        )
        reached: Final = _reached_limit(scope, locally_carried)
        if reached is not None:
            self._raise_limit_reached(scope, reached, data.get("model") if data else None)
        request_slots: Final = int(not native_websocket)
        new_val: Final = (
            {"current_requests": request_slots, "current_tpm": 0, "current_rpm": 1}
            if current is None
            else {
                "current_requests": current["current_requests"] + request_slots,
                "current_tpm": current["current_tpm"],
                "current_rpm": current["current_rpm"] + 1,
            }
        )
        values_to_update_in_cache.append((request_count_api_key, new_val))
        if not native_websocket:
            await self._publish_local_admission(values_to_update_in_cache, user_api_key_dict)
        return new_val

    async def _publish_local_admission(
        self,
        values: list[tuple[str, object]],  # mutable-ok: the same admission batch is extended by the caller
        auth: UserAPIKeyAuth,
    ) -> None:
        await self.internal_usage_cache.async_batch_set_cache(
            cache_list=values, ttl=60, litellm_parent_otel_span=auth.parent_otel_span, local_only=True
        )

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
        api_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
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
                tpm_limit=model_limits.tpm_limit or sys.maxsize,
                rpm_limit=model_limits.rpm_limit or sys.maxsize,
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
        global_max_parallel_requests: Final = data.get("metadata", {}).get("global_max_parallel_requests", None)
        websocket_slot: Final = legacy_websocket_slot_id.get()
        request_slots: Final = legacy_parallel_slots.get()
        uses_shared_key: Final = websocket_slot is not None or (
            request_slots is not None
            and request_slots.accepting_slots
            and user_api_key_dict.max_parallel_requests is not None
        )
        shared_key: Final = self._shared_parallel_key(user_api_key_dict) if uses_shared_key else None
        shared_slot: Final = (shared_key, websocket_slot or uuid4().hex) if shared_key is not None else None

        values_to_update_in_cache: list[
            tuple[str, object]
        ] = []  # values that need to get updated in cache, will run a batch_set_cache after this function

        if global_max_parallel_requests is not None:
            # get value from cache
            _key: Final = "global_max_parallel_requests"
            current_global_requests: Final = (
                _CACHED_REQUEST_COUNT.validate_python(
                    await self.internal_usage_cache.async_get_cache(
                        key=_key,
                        local_only=True,
                        litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                    )
                )
                or 0
            )
            # if above -> raise error
            active: Final = max(0, current_global_requests) + len(self._global_websocket_slots)
            if active >= global_max_parallel_requests:
                self.raise_rate_limit_error(
                    additional_details=f"Hit Global Limit: Limit={global_max_parallel_requests}, current: {active}",
                    requested_model=data.get("model") if data else None,
                )
            if websocket_slot is None:
                await self._change_global_slots(1, user_api_key_dict.parent_otel_span)
            else:
                self._global_websocket_slots.add(websocket_slot)
        try:
            request: Final = as_str_mapping(data) or {}  # pyright: ignore[reportUnknownArgumentType]  # legacy hook data is untyped
            model_value: Final = request.get("model")
            _model: Final = model_value if isinstance(model_value, str) else None
            model_limits: Final = _key_model_limits(user_api_key_dict, _model)
            if shared_slot is not None:
                await self._acquire_shared_key(
                    shared_slot, _limit_or_unlimited(user_api_key_dict.max_parallel_requests), _model
                )
            scopes: Final = await self._rate_limit_scopes(user_api_key_dict, _model, model_limits)
            if shared_slot is not None and websocket_slot is None and request_slots is not None:
                if not request_slots.accepting_slots:
                    self.raise_rate_limit_error(
                        additional_details="Request closed during parallel admission", requested_model=_model
                    )
                request_slots.push_async_callback(self._release_shared_key, shared_slot)
            for scope in scopes:
                await self._admit_scope(
                    user_api_key_dict,
                    cache,
                    data,
                    call_type,
                    scope,
                    model_limits,
                    values_to_update_in_cache,
                    native_websocket=websocket_slot is not None,
                    shared_parallel=shared_slot is not None,
                )
            if websocket_slot is not None:
                key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
                if key is not None:
                    self._key_websocket_slots.setdefault(key, set()).add(websocket_slot)
                await self._publish_local_admission(values_to_update_in_cache, user_api_key_dict)
            _admission_write.set(
                _LegacyParallelAdmission(
                    write=asyncio.create_task(
                        self.internal_usage_cache.async_batch_set_cache(
                            cache_list=values_to_update_in_cache,
                            ttl=60,
                            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                        )
                    ),
                    has_global_slot=global_max_parallel_requests is not None and websocket_slot is None,
                    websocket_slot=websocket_slot,
                    shared_slot=shared_slot if websocket_slot is not None else None,
                )
            )
        except BaseException:  # noqa: BLE001 - return the global slot on any incomplete admission, including cancellation
            if websocket_slot is not None:
                self._global_websocket_slots.discard(websocket_slot)
                self._release_native_websocket_key(user_api_key_dict, websocket_slot)
            elif global_max_parallel_requests is not None:
                await self._change_global_slots(-1, user_api_key_dict.parent_otel_span)
            await self._release_shared_key(shared_slot)
            raise

    async def _acquire_shared_key(self, shared_slot: _SharedSlot, max_parallel: int, model: str | None) -> None:
        key, slot = shared_slot
        slots: Final = self._shared_key_slots.setdefault(key, {})

        def reject() -> NoReturn:
            self.raise_rate_limit_error(
                additional_details=f"Hit key concurrent request limit: {max_parallel}",
                rate_limit_type=RateLimitType.CONCURRENT_REQUESTS,
                requested_model=model,
                descriptor_key="key",
            )

        if len(slots) >= max_parallel:
            if not slots:
                del self._shared_key_slots[key]
            reject()
        slots[slot] = True

        async def acquire() -> None:
            try:
                result: Final = await self._shared_rate_limits.parallel_acquire(
                    ((key, max_parallel),), _NATIVE_WEBSOCKET_SLOT_TTL_SECONDS, slot, batch=Batch.NONE
                )
            except RedisStoreError as error:
                if error.args[:1] == ("breaker_open",):
                    slots[slot] = False
                raise
            if isinstance(result, GaugeOverLimit):
                slots[slot] = False
                reject()

        # The caller releases the slot on failure. Wait out a cancelled acquire so Redis sees release last.
        task: Final = asyncio.create_task(acquire())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            finally:
                raise
        except RedisStoreError as error:
            if error.args[:1] not in _TRANSIENT_REDIS_ERRORS:
                raise
            # Keep this slot counted locally after recovery. The acquire may also have reached Redis.
            verbose_proxy_logger.warning("Redis unavailable for legacy parallel admission, using local slots")

    async def _release_shared_key(self, shared_slot: _SharedSlot | None) -> None:
        if shared_slot is None:
            return
        key, slot = shared_slot
        slots: Final = self._shared_key_slots.get(key)
        if slots is None or slot not in slots:
            return
        may_hold_redis_slot: Final = slots.pop(slot)
        if not slots:
            del self._shared_key_slots[key]
        if not may_hold_redis_slot:
            return
        try:
            await self._shared_rate_limits.parallel_release((key,), slot, batch=Batch.NONE)
        except asyncio.CancelledError:
            self._queue_shared_release(shared_slot)
            raise
        except RedisStoreError as error:
            if error.args[:1] in _TRANSIENT_REDIS_ERRORS:
                self._queue_shared_release(shared_slot)
                return
            verbose_proxy_logger.warning("Could not release the legacy parallel request slot in Redis", exc_info=True)
        except Exception:  # noqa: BLE001 - always finish local cleanup even if the Redis release fails
            verbose_proxy_logger.warning("Could not release the legacy parallel request slot in Redis", exc_info=True)

    def _queue_shared_release(self, shared_slot: _SharedSlot) -> None:
        self._pending_shared_releases[shared_slot] = monotonic() + _NATIVE_WEBSOCKET_SLOT_TTL_SECONDS
        if self._shared_release_retry is None or self._shared_release_retry.done():
            self._shared_release_retry = Context().run(asyncio.create_task, self._retry_shared_releases())

    async def _retry_shared_releases(self) -> None:
        while self._pending_shared_releases:
            for shared_slot, expires in tuple(self._pending_shared_releases.items()):
                if not await self._retry_shared_release(shared_slot, expires):
                    await asyncio.sleep(_SHARED_RELEASE_RETRY_SECONDS)
                    break
                del self._pending_shared_releases[shared_slot]

    async def _retry_shared_release(self, shared_slot: _SharedSlot, expires: float) -> bool:
        if monotonic() >= expires:
            return True
        key, slot = shared_slot
        try:
            await self._shared_rate_limits.parallel_release((key,), slot, batch=Batch.NONE)
        except RedisStoreError as error:
            if error.args[:1] in _TRANSIENT_REDIS_ERRORS:
                return False
            verbose_proxy_logger.warning("Could not retry legacy parallel slot release", exc_info=True)
        except Exception:  # noqa: BLE001 - keep draining other released slots
            verbose_proxy_logger.warning("Could not retry legacy parallel slot release", exc_info=True)
        return True

    async def _change_global_slots(self, difference: int, span: "Span | None") -> None:
        await self.internal_usage_cache.async_increment_cache(
            key="global_max_parallel_requests",
            value=difference,
            local_only=True,
            litellm_parent_otel_span=span,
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
        *,
        native_websocket: bool,
        shared_parallel: bool,
    ) -> None:
        counted: Final = await self.check_key_in_limits(
            user_api_key_dict=user_api_key_dict,
            cache=cache,
            data=data,
            call_type=call_type,
            max_parallel_requests=sys.maxsize
            if shared_parallel and scope.rate_limit_type == "key"
            else scope.max_parallel_requests,
            current=scope.current,
            request_count_api_key=scope.counter_key,
            tpm_limit=scope.tpm_limit,
            rpm_limit=scope.rpm_limit,
            rate_limit_type=scope.rate_limit_type,
            values_to_update_in_cache=values_to_update_in_cache,
            native_websocket=native_websocket,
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
        admission: Final = _admission_write.get()
        if admission is None:
            return
        _admission_write.set(None)
        try:
            await admission.write
        finally:
            if admission.websocket_slot is None:
                await self._release_websocket_parallel_slot(user_api_key_dict, admission.has_global_slot)
            else:
                self._global_websocket_slots.discard(admission.websocket_slot)
                self._release_native_websocket_key(user_api_key_dict, admission.websocket_slot)
                await self._release_shared_key(admission.shared_slot)

    def _release_native_websocket_key(self, auth: UserAPIKeyAuth, slot: str) -> None:
        api_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(auth)
        if api_key is None or (slots := self._key_websocket_slots.get(api_key)) is None:
            return
        slots.discard(slot)
        if not slots:
            del self._key_websocket_slots[api_key]

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_log_success_event(self, kwargs, response_obj: object, start_time: object, end_time: object) -> None:
        from litellm.proxy.common_utils.callback_utils import (
            get_model_group_from_litellm_kwargs,
        )

        litellm_parent_otel_span: Final[Span | None] = get_parent_otel_span_from_kwargs(kwargs=kwargs)
        try:
            self.print_verbose("INSIDE parallel request limiter ASYNC SUCCESS LOGGING")
            total_tokens: Final = _response_total_tokens(
                kwargs,  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                response_obj,
            )
            # The socket releases its own slot. A tokenless callback must not write a stale slot count.
            if total_tokens == 0 and _is_websocket_passthrough_row(kwargs):  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                return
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
            if _is_websocket_passthrough_row(kwargs):  # pyright: ignore[reportUnknownArgumentType]  # legacy callback kwargs are untyped
                return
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
        from litellm.proxy.proxy_server import (
            general_settings,  # pyright: ignore[reportUnknownVariableType]  # module-level settings dict is untyped
        )

        configured_limit: Final = general_settings.get("global_max_parallel_requests")  # pyright: ignore[reportUnknownMemberType]  # module-level settings dict is untyped
        await self._release_websocket_parallel_slot(user_api_key_dict, configured_limit is not None)

    async def _release_websocket_parallel_slot(self, user_api_key_dict: UserAPIKeyAuth, has_global_slot: bool) -> None:
        now: Final = self._clock()
        await self.async_log_success_event(  # pyright: ignore[reportUnknownMemberType]  # legacy callback signature is untyped
            kwargs={
                "litellm_params": {
                    "metadata": {
                        "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
                        "user_api_key_user_id": user_api_key_dict.user_id,
                        "user_api_key_team_id": user_api_key_dict.team_id,
                        "user_api_key_model_max_budget": user_api_key_dict.model_max_budget,  # pyright: ignore[reportUnknownMemberType]  # UserAPIKeyAuth.model_max_budget is a bare dict
                        "global_max_parallel_requests": True if has_global_slot else None,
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
            kwargs={
                "litellm_params": details.get("litellm_params"),
                "user": details.get("user"),
                "litellm_call_id": details.get("litellm_call_id"),
            },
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
