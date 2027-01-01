#### What this does ####
#   picks based on response time (for streaming, this is time to first token)
import json
import random
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from itertools import chain
from math import ceil, isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import Field, TypeAdapter, ValidationError

import litellm
from litellm import ModelResponse, verbose_logger
from litellm._internal_context import with_service_target
from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import is_batch_retrieve_call_type
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_metadata_variable_name_from_kwargs,
    get_parent_otel_span_from_kwargs,
    require_get,
    safe_divide_seconds,
    subscript,
)
from litellm.litellm_core_utils.token_counter import deployment_input_tokens, deployment_input_tokens_async
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import response_tpm_tokens
from litellm.types.caching import RedisPipelineIncrementOperation
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponsesAPIResponse
from litellm.types.utils import LiteLLMPydanticObjectBase

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    Span = _Span
else:
    Span = Any


class RoutingArgs(LiteLLMPydanticObjectBase):
    ttl: float = 1 * 60 * 60  # 1 hour
    lowest_latency_buffer: float = 0
    max_latency_list_size: int = 10
    ttft_percentile: float | None = Field(default=None, gt=0, le=1)


def _average_latency(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    return sum(samples) / len(samples)


def _percentile_latency(samples: Sequence[float], percentile: float) -> float:
    values: Final = sorted(samples)
    index: Final = ceil(len(values) * percentile) - 1
    return values[index]


def _usable_latency_samples(samples: Sequence[float]) -> tuple[float, ...]:
    """Drop samples that cannot be a real elapsed time.

    ``completion_start_time - start_time`` goes negative when the timestamps invert.
    A negative or NaN sample pushes ``lowest_latency + buffer`` below every candidate,
    leaving the deployment filter empty.
    """
    return tuple(sample for sample in samples if isfinite(sample) and sample >= 0)


def _ttft_seconds(elapsed: timedelta | float) -> float:
    if isinstance(elapsed, timedelta):
        return elapsed.total_seconds()
    return float(elapsed)


SHARED_USAGE_TTL_SECONDS: Final = 60
_SHARED_USAGE_KEY_PREFIX: Final = "lowest_latency_usage"
_NO_SHARED_USAGE: Final[Mapping[str, tuple[int, int]]] = MappingProxyType({})


def _local_now() -> datetime:
    return datetime.now()


def _precise_minute(now: datetime) -> str:
    return now.strftime("%Y-%m-%d-%H-%M")


def _shared_minute(now: datetime) -> str:
    """The UTC minute of ``now``, so workers in different timezones share one Redis bucket per minute."""
    return _precise_minute(now.astimezone(timezone.utc))


def _shared_usage_key(model_group: str, deployment_id: str, minute: str, kind: Literal["tpm", "rpm"]) -> str:
    """Length-prefixing the group keeps keys unambiguous when a group or deployment id contains ``:``."""
    return f"{_SHARED_USAGE_KEY_PREFIX}:{len(model_group)}:{model_group}:{deployment_id}:{minute}:{kind}"


def _configured_limit(deployment: Mapping[str, object], kind: Literal["tpm", "rpm"]) -> float:
    sections: Final = (
        deployment,
        as_str_mapping(deployment.get("litellm_params")) or {},
        as_str_mapping(deployment.get("model_info")) or {},
    )
    limits: Final = (section.get(kind) for section in sections)
    return next((limit for limit in limits if isinstance(limit, (int, float))), float("inf"))


def _limited_deployment_id(deployment: Mapping[str, object]) -> str | None:
    model_info: Final = as_str_mapping(deployment.get("model_info")) or {}
    sections: Final = (deployment, as_str_mapping(deployment.get("litellm_params")) or {}, model_info)
    deployment_id: Final = model_info.get("id")
    if deployment_id is None or not any(section.get("tpm") or section.get("rpm") for section in sections):
        return None
    return str(deployment_id)


def _shared_usage_read_keys(model_group: str, deployment_ids: Sequence[str], minute: str) -> tuple[str, ...]:
    return tuple(
        chain.from_iterable(
            (
                _shared_usage_key(model_group, deployment_id, minute, "tpm"),
                _shared_usage_key(model_group, deployment_id, minute, "rpm"),
            )
            for deployment_id in deployment_ids
        )
    )


def _shared_usage_from(deployment_ids: Sequence[str], counts: Sequence[int | None]) -> Mapping[str, tuple[int, int]]:
    return MappingProxyType(
        {
            deployment_id: (tpm or 0, rpm or 0)
            for deployment_id, tpm, rpm in zip(deployment_ids, counts[0::2], counts[1::2], strict=True)
        }
    )


def _shared_increments(
    model_group: str, deployment_id: str, minute: str, total_tokens: int
) -> tuple[RedisPipelineIncrementOperation, ...]:
    rpm: Final = RedisPipelineIncrementOperation(
        key=_shared_usage_key(model_group, deployment_id, minute, "rpm"),
        increment_value=1,
        ttl=SHARED_USAGE_TTL_SECONDS,
    )
    if total_tokens == 0:
        return (rpm,)
    return (
        rpm,
        RedisPipelineIncrementOperation(
            key=_shared_usage_key(model_group, deployment_id, minute, "tpm"),
            increment_value=total_tokens,
            ttl=SHARED_USAGE_TTL_SECONDS,
        ),
    )


_RECORD_SHARED_SAMPLES_LUA: Final = """
local function append(deployment, field, sample)
    if not sample or sample ~= sample or math.abs(sample) == math.huge then return end
    local samples = deployment[field]
    if type(samples) ~= 'table' then samples = {} end
    table.insert(samples, sample)
    while #samples > tonumber(ARGV[2]) do table.remove(samples, 1) end
    deployment[field] = samples
end
local function merged_with(saved)
    local latency_map = cjson.decode(saved)
    local deployment = latency_map[ARGV[1]]
    if type(deployment) ~= 'table' then deployment = {} end
    append(deployment, 'latency_normalized', tonumber(ARGV[4]))
    append(deployment, 'time_to_first_token_seconds', tonumber(ARGV[5]))
    latency_map[ARGV[1]] = deployment
    return cjson.encode(latency_map)
end
local window = tonumber(ARGV[3])
local remaining = redis.call('PTTL', KEYS[1])
-- a map in its last millisecond has aged out, so its samples are not carried into a new window
local saved = remaining ~= 0 and redis.call('GET', KEYS[1]) or '{}'
local readable, merged = pcall(merged_with, saved)
if not readable and ARGV[6] ~= '' then readable, merged = pcall(merged_with, ARGV[6]) end
if not readable then return redis.error_reply('unreadable latency map') end
if remaining <= 0 or remaining > window then remaining = window end
redis.call('SET', KEYS[1], merged, 'PX', remaining)
local now = redis.call('TIME')
return {merged, now[1], now[2]}
"""
_SAMPLE_FIELDS: Final = ("latency_normalized", "time_to_first_token_seconds")
_SHARED_LATENCY_MAP: Final = TypeAdapter(Mapping[str, Mapping[str, object]])
_MERGE_REPLY: Final = TypeAdapter(tuple[str | bytes, int, int])
_SAMPLES: Final = TypeAdapter(Sequence[float])
_UNREADABLE_SHARED_MAP: Final = "unreadable latency map"
_SCRIPT_REFUSALS: Final = ("unknown command", "not supported")


def _script_readable(latency_map: Mapping[str, Mapping[str, object]]) -> Mapping[str, Mapping[str, object]]:
    """Redis's JSON decoder rejects NaN and Infinity, which routing ignores anyway."""
    return {
        deployment_id: {
            field: [sample for sample in _SAMPLES.validate_python(value) if isfinite(sample)]
            if isinstance(value, list)
            else value
            for field, value in recorded.items()
        }
        for deployment_id, recorded in latency_map.items()
    }


def _saved_by_an_older_version(shared: object) -> str:
    """Older versions saved the map as a Python repr, which only the cache's own reader can decode."""
    try:
        return json.dumps(_script_readable(_SHARED_LATENCY_MAP.validate_python(shared)))
    except ValidationError:
        return "{}"


def _refused_the_script(error: Exception) -> bool:
    """Only a Redis that cannot run scripts gets the whole-map write, since any other failure may follow a merge."""
    from redis.exceptions import (  # noqa: PLC0415  # redis is installed whenever a RedisCache exists
        NoPermissionError,
        ResponseError,
    )

    return isinstance(error, (NotImplementedError, NoPermissionError)) or (
        isinstance(error, ResponseError) and any(refusal in f"{error}".lower() for refusal in _SCRIPT_REFUSALS)
    )


def _merged_sample(redis_cache: RedisCache, latency_key: str, sample: tuple[str | int, ...]) -> object:
    try:
        return redis_cache.run_sync_script(_RECORD_SHARED_SAMPLES_LUA, (latency_key,), (*sample, ""))
    except Exception as e:
        if _UNREADABLE_SHARED_MAP not in f"{e}":
            raise
    return redis_cache.run_sync_script(
        _RECORD_SHARED_SAMPLES_LUA,
        (latency_key,),
        (*sample, _saved_by_an_older_version(redis_cache.get_cache(latency_key))),
    )


async def _async_merged_sample(redis_cache: RedisCache, latency_key: str, sample: tuple[str | int, ...]) -> object:
    merge: Final = redis_cache.async_register_script(_RECORD_SHARED_SAMPLES_LUA)
    try:
        return await merge((latency_key,), (*sample, ""))
    except Exception as e:
        if _UNREADABLE_SHARED_MAP not in f"{e}":
            raise
    return await merge(
        (latency_key,), (*sample, _saved_by_an_older_version(await redis_cache.async_get_cache(latency_key)))
    )


def _caller_hung_up_on_speech(response_obj: object, metadata: object) -> bool:
    """A streamed clip the caller hung up on lasted as long as they listened, not as long as the deployment took."""
    return (
        isinstance(response_obj, HttpxBinaryResponseContent)
        and require_get(metadata).get("client_disconnected") is True
    )


class LowestLatencyLoggingHandler(CustomLogger):
    test_flag: bool = False
    logged_success: int = 0
    logged_failure: int = 0

    def __init__(
        self,
        router_cache: DualCache,
        routing_args: Mapping[str, object] = {},
        clock: Callable[[], datetime] = _local_now,
    ):
        self.router_cache = router_cache
        self.routing_args = RoutingArgs.model_validate(routing_args)
        self.clock: Final = clock
        self._adopted_at: Final[dict[str, tuple[int, int]]] = {}  # mutable-ok: newest merge adopted per map

    def _increment_shared_usage(
        self, model_group: object, deployment_id: object, minute: str, total_tokens: int
    ) -> None:
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None:
            return
        try:
            for increment in _shared_increments(f"{model_group}", f"{deployment_id}", minute, total_tokens):
                redis_cache.increment_cache(increment["key"], int(increment["increment_value"]), ttl=increment["ttl"])
        except Exception as e:  # noqa: BLE001  # shared usage that cannot be written leaves this worker's own count
            verbose_logger.debug("lowest_latency: shared usage was not recorded - %s", e)

    async def _async_increment_shared_usage(
        self, model_group: object, deployment_id: object, minute: str, total_tokens: int
    ) -> None:
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None:
            return
        try:
            await redis_cache.async_increment_pipeline(
                list(_shared_increments(f"{model_group}", f"{deployment_id}", minute, total_tokens))
            )
        except Exception as e:  # noqa: BLE001  # see _increment_shared_usage
            verbose_logger.debug("lowest_latency: shared usage was not recorded - %s", e)

    def _shared_sample_args(
        self, deployment_id: str, latency: str, time_to_first_token: float | None
    ) -> tuple[str | int, ...]:
        return (
            deployment_id,
            max(1, self.routing_args.max_latency_list_size),
            max(1, int(self.routing_args.ttl * 1000)),
            latency,
            "" if time_to_first_token is None else f"{time_to_first_token}",
        )

    def _adopt_shared_samples(
        self,
        latency_key: str,
        latency_map: dict[str, dict[str, object]],  # mutable-ok: the map a worker's in-flight requests share
        reply: object,
    ) -> None:
        merged, seconds, microseconds = _MERGE_REPLY.validate_python(reply)
        merged_at: Final = (seconds, microseconds)
        if merged_at < self._adopted_at.get(latency_key, merged_at):
            return
        self._adopted_at[latency_key] = merged_at
        shared: Final = _SHARED_LATENCY_MAP.validate_json(merged)
        for deployment_id, recorded in shared.items():
            latency_map.setdefault(deployment_id, {}).update(
                {field: recorded[field] for field in _SAMPLE_FIELDS if isinstance(recorded.get(field), list)}
            )
        # samples the shared map no longer holds have aged out of the window
        for deployment_id in latency_map.keys() - shared.keys():
            for field in _SAMPLE_FIELDS:
                latency_map[deployment_id].pop(field, None)

    def _record_samples(
        self,
        latency_key: str,
        latency_map: dict[str, dict[str, object]],  # mutable-ok: see _adopt_shared_samples
        deployment_id: str,
        latency: str,
        time_to_first_token: float | None,
    ) -> None:
        self.router_cache.set_cache(key=latency_key, value=latency_map, local_only=True, ttl=self.routing_args.ttl)
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None:
            return
        sample: Final = self._shared_sample_args(deployment_id, latency, time_to_first_token)
        try:
            self._adopt_shared_samples(latency_key, latency_map, _merged_sample(redis_cache, latency_key, sample))
        except Exception as e:  # noqa: BLE001  # a sample that cannot be shared must not fail the request it timed
            verbose_logger.debug("lowest_latency: shared samples were not merged - %s", e)
            if not _refused_the_script(e):
                return
            redis_cache.set_cache(  # pyright: ignore[reportUnknownMemberType]  # RedisCache.set_cache is untyped
                latency_key, json.dumps(_script_readable(latency_map)), ttl=self.routing_args.ttl
            )

    async def _async_record_samples(
        self,
        latency_key: str,
        latency_map: dict[str, dict[str, object]],  # mutable-ok: see _adopt_shared_samples
        deployment_id: str,
        latency: str,
        time_to_first_token: float | None,
    ) -> None:
        await self.router_cache.async_set_cache(
            key=latency_key, value=latency_map, local_only=True, ttl=self.routing_args.ttl
        )
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None:
            return
        sample: Final = self._shared_sample_args(deployment_id, latency, time_to_first_token)
        try:
            self._adopt_shared_samples(
                latency_key, latency_map, await _async_merged_sample(redis_cache, latency_key, sample)
            )
        except Exception as e:  # noqa: BLE001  # see _record_samples
            verbose_logger.debug("lowest_latency: shared samples were not merged - %s", e)
            if not _refused_the_script(e):
                return
            await redis_cache.async_set_cache(  # pyright: ignore[reportUnknownMemberType]  # untyped, as above
                latency_key, _script_readable(latency_map), ttl=self.routing_args.ttl
            )

    def _shared_usage(
        self, model_group: str, deployments: Sequence[Mapping[str, object]], now: datetime
    ) -> Mapping[str, tuple[int, int]]:
        redis_cache: Final = self.router_cache.redis_cache
        deployment_ids: Final = tuple(
            deployment_id for deployment in deployments if (deployment_id := _limited_deployment_id(deployment))
        )
        if redis_cache is None or not deployment_ids:
            return _NO_SHARED_USAGE
        try:
            return _shared_usage_from(
                deployment_ids,
                redis_cache.batch_get_counts(
                    list(_shared_usage_read_keys(model_group, deployment_ids, _shared_minute(now)))
                ),
            )
        except Exception as e:  # noqa: BLE001  # an unreadable shared count falls back to this worker's own
            verbose_logger.debug("lowest_latency: shared usage was not read - %s", e)
            return _NO_SHARED_USAGE

    async def _async_shared_usage(
        self, model_group: str, deployments: Sequence[Mapping[str, object]], now: datetime
    ) -> Mapping[str, tuple[int, int]]:
        redis_cache: Final = self.router_cache.redis_cache
        deployment_ids: Final = tuple(
            deployment_id for deployment in deployments if (deployment_id := _limited_deployment_id(deployment))
        )
        if redis_cache is None or not deployment_ids:
            return _NO_SHARED_USAGE
        try:
            return _shared_usage_from(
                deployment_ids,
                await redis_cache.async_batch_get_counts(
                    list(_shared_usage_read_keys(model_group, deployment_ids, _shared_minute(now)))
                ),
            )
        except Exception as e:  # noqa: BLE001  # see _shared_usage
            verbose_logger.debug("lowest_latency: shared usage was not read - %s", e)
            return _NO_SHARED_USAGE

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_success_event(self, kwargs: Mapping[str, object], response_obj: object, start_time, end_time):
        if is_batch_retrieve_call_type(kwargs.get("call_type")) or kwargs.get("cache_hit") is True:
            return
        try:
            """
            Update latency usage on success
            """
            metadata_field: Final = self._select_metadata_field(kwargs)
            if metadata_field is None:
                return
            litellm_params: Final = kwargs["litellm_params"]
            if require_get(litellm_params).get(metadata_field) is None:
                pass
            else:
                model_group: Final = require_get(subscript(litellm_params, metadata_field)).get("model_group", None)

                id = require_get(require_get(litellm_params).get("model_info") or {}).get("id", None)
                if model_group is None or id is None:
                    return
                elif isinstance(id, int):
                    id = str(id)

                # ------------
                # Setup values
                # ------------
                """
                {
                    {model_group}_map: {
                        id: {
                            "latency_normalized": [..]
                            f"{date:hour:minute}" : {"tpm": 34, "rpm": 3}
                        }
                    }
                }
                """
                latency_key: Final = f"{model_group}_map"

                now: Final = self.clock()
                precise_minute: Final = _precise_minute(now)

                response_ms = end_time - start_time
                if isinstance(response_ms, timedelta):
                    # normalize to float seconds up-front: non-chat responses
                    # (embeddings, speech, image) skip the ModelResponse branch
                    # below, and a raw timedelta appended to the latency list
                    # breaks JSON serialization when the router cache syncs to
                    # Redis (issue #33169)
                    response_ms = response_ms.total_seconds()
                time_to_first_token: float | None = None

                if kwargs.get("stream", None) is not None and kwargs["stream"] is True:
                    # only log ttft for streaming request
                    time_to_first_token = _ttft_seconds(kwargs.get("completion_start_time", end_time) - start_time)

                final_value: float = response_ms
                total_tokens = 0

                if isinstance(response_obj, (ModelResponse, ResponsesAPIResponse)):
                    _usage: Final = (
                        ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response_obj.usage)
                        if isinstance(response_obj, ResponsesAPIResponse)
                        else getattr(response_obj, "usage", None)
                    )
                    if _usage is not None:
                        completion_tokens: Final = _usage.completion_tokens
                        if isinstance(response_obj, ModelResponse):
                            total_tokens = response_tpm_tokens(kwargs, response_obj, _usage.total_tokens)

                        # response_ms is already normalized to float seconds above
                        response_seconds: Final = response_ms

                        normalized_value: Final = safe_divide_seconds(response_seconds, completion_tokens)
                        if normalized_value is not None:
                            final_value = float(normalized_value)
                        else:
                            final_value = response_seconds

                # ------------
                # Update usage
                # ------------
                parent_otel_span: Final = get_parent_otel_span_from_kwargs(kwargs)
                request_count_dict: Final = (
                    self.router_cache.get_cache(key=latency_key, parent_otel_span=parent_otel_span) or {}
                )

                if id not in request_count_dict:
                    request_count_dict[id] = {}

                ## Latency
                caller_hung_up: Final = _caller_hung_up_on_speech(
                    response_obj, subscript(litellm_params, metadata_field)
                )
                if not caller_hung_up:
                    if (
                        len(request_count_dict[id].get("latency_normalized", []))
                        < self.routing_args.max_latency_list_size
                    ):
                        request_count_dict[id].setdefault("latency_normalized", []).append(final_value)
                    else:
                        request_count_dict[id]["latency_normalized"] = request_count_dict[id]["latency_normalized"][
                            1:
                        ] + [final_value]

                ## Time to first token
                if time_to_first_token is not None:
                    if (
                        len(request_count_dict[id].get("time_to_first_token_seconds", []))
                        < self.routing_args.max_latency_list_size
                    ):
                        request_count_dict[id].setdefault("time_to_first_token_seconds", []).append(time_to_first_token)
                    else:
                        request_count_dict[id]["time_to_first_token_seconds"] = request_count_dict[id][
                            "time_to_first_token_seconds"
                        ][1:] + [time_to_first_token]

                if precise_minute not in request_count_dict[id]:
                    request_count_dict[id][precise_minute] = {}

                ## TPM
                request_count_dict[id][precise_minute]["tpm"] = (
                    request_count_dict[id][precise_minute].get("tpm", 0) + total_tokens
                )

                ## RPM
                request_count_dict[id][precise_minute]["rpm"] = request_count_dict[id][precise_minute].get("rpm", 0) + 1

                self._record_samples(
                    latency_key,
                    request_count_dict,
                    f"{id}",
                    "" if caller_hung_up else f"{final_value}",
                    time_to_first_token,
                )
                self._increment_shared_usage(model_group, id, _shared_minute(now), total_tokens)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
            )

    def _with_timeout_penalty(
        self,
        latency_map: dict[str, dict[str, object]],  # mutable-ok: see _adopt_shared_samples
        deployment_id: str,
        stream: bool,
    ) -> dict[str, dict[str, object]]:  # mutable-ok: see _adopt_shared_samples
        """
        Give a 1000s penalty for failing. Streaming selection ranks by
        time_to_first_token_seconds, so a failed stream is penalized there too.
        """
        recorded: Final = latency_map.setdefault(deployment_id, {})
        max_size: Final = max(1, self.routing_args.max_latency_list_size)
        for field in _SAMPLE_FIELDS if stream else _SAMPLE_FIELDS[:1]:
            recorded[field] = [*(as_object_list(recorded.get(field)) or ()), 1000.0][-max_size:]
        return latency_map

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            if not isinstance(kwargs.get("exception", None), litellm.Timeout):
                return
            litellm_params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
            metadata: Final = as_str_mapping(litellm_params.get(get_metadata_variable_name_from_kwargs(kwargs))) or {}
            model_group: Final = metadata.get("model_group", None)
            id: Final = (as_str_mapping(litellm_params.get("model_info")) or {}).get("id", None)
            if model_group is None or id is None:
                return

            latency_key: Final = f"{model_group}_map"
            stream: Final = kwargs.get("stream", None) is True
            request_count_dict: Final = self._with_timeout_penalty(
                self.router_cache.get_cache(key=latency_key) or {}, f"{id}", stream
            )
            self._record_samples(latency_key, request_count_dict, f"{id}", "1000.0", 1000.0 if stream else None)
        except Exception as e:  # noqa: BLE001  # same as async_log_failure_event, routing stats are best effort
            verbose_logger.exception(
                "litellm.router_strategy.lowest_latency.py::log_failure_event(): Exception occured - %s", e
            )

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ):
        """
        Check if Timeout Error, if timeout set deployment latency -> 100
        """
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            metadata_field: Final = self._select_metadata_field(kwargs)
            if metadata_field is None:
                return
            _exception: Final = kwargs.get("exception", None)
            if isinstance(_exception, litellm.Timeout):
                litellm_params: Final = kwargs["litellm_params"]
                if require_get(litellm_params).get(metadata_field) is None:
                    pass
                else:
                    model_group: Final = require_get(subscript(litellm_params, metadata_field)).get("model_group", None)

                    id = require_get(require_get(litellm_params).get("model_info") or {}).get("id", None)
                    if model_group is None or id is None:
                        return
                    elif isinstance(id, int):
                        id = str(id)

                    # ------------
                    # Setup values
                    # ------------
                    """
                    {
                        {model_group}_map: {
                            id: {
                                "latency_normalized": [..]
                                f"{date:hour:minute}" : {"tpm": 34, "rpm": 3}
                            }
                        }
                    }
                    """
                    latency_key: Final = f"{model_group}_map"
                    stream: Final = kwargs.get("stream", None) is True
                    request_count_dict: Final = self._with_timeout_penalty(
                        await self.router_cache.async_get_cache(key=latency_key) or {}, f"{id}", stream
                    )
                    await self._async_record_samples(
                        latency_key, request_count_dict, f"{id}", "1000.0", 1000.0 if stream else None
                    )
            else:
                # do nothing if it's not a timeout error
                return
        except Exception as e:
            verbose_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
            )

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_success_event(self, kwargs: Mapping[str, object], response_obj: object, start_time, end_time):
        if is_batch_retrieve_call_type(kwargs.get("call_type")) or kwargs.get("cache_hit") is True:
            return
        try:
            """
            Update latency usage on success
            """
            metadata_field: Final = self._select_metadata_field(kwargs)
            if metadata_field is None:
                return
            litellm_params: Final = kwargs["litellm_params"]
            if require_get(litellm_params).get(metadata_field) is None:
                pass
            else:
                model_group: Final = require_get(subscript(litellm_params, metadata_field)).get("model_group", None)

                id = require_get(require_get(litellm_params).get("model_info") or {}).get("id", None)
                if model_group is None or id is None:
                    return
                elif isinstance(id, int):
                    id = str(id)

                # ------------
                # Setup values
                # ------------
                """
                {
                    {model_group}_map: {
                        id: {
                            "latency_normalized": [..]
                            "time_to_first_token_seconds": [..]
                            f"{date:hour:minute}" : {"tpm": 34, "rpm": 3}
                        }
                    }
                }
                """
                latency_key: Final = f"{model_group}_map"

                now: Final = self.clock()
                precise_minute: Final = _precise_minute(now)

                response_ms = end_time - start_time
                if isinstance(response_ms, timedelta):
                    # normalize to float seconds up-front: non-chat responses
                    # (embeddings, speech, image) skip the ModelResponse branch
                    # below, and a raw timedelta appended to the latency list
                    # breaks JSON serialization when the router cache syncs to
                    # Redis (issue #33169)
                    response_ms = response_ms.total_seconds()
                time_to_first_token: float | None = None
                if kwargs.get("stream", None) is not None and kwargs["stream"] is True:
                    # only log ttft for streaming request
                    time_to_first_token = _ttft_seconds(kwargs.get("completion_start_time", end_time) - start_time)

                final_value: float = response_ms
                total_tokens = 0

                if isinstance(response_obj, (ModelResponse, ResponsesAPIResponse)):
                    _usage: Final = (
                        ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response_obj.usage)
                        if isinstance(response_obj, ResponsesAPIResponse)
                        else getattr(response_obj, "usage", None)
                    )
                    if _usage is not None:
                        completion_tokens: Final = _usage.completion_tokens
                        if isinstance(response_obj, ModelResponse):
                            total_tokens = response_tpm_tokens(kwargs, response_obj, _usage.total_tokens)

                        # response_ms is already normalized to float seconds above
                        response_seconds: Final = response_ms

                        normalized_value: Final = safe_divide_seconds(response_seconds, completion_tokens)
                        if normalized_value is not None:
                            final_value = float(normalized_value)
                        else:
                            final_value = response_seconds
                # ------------
                # Update usage
                # ------------
                parent_otel_span: Final = get_parent_otel_span_from_kwargs(kwargs)
                request_count_dict: Final = (
                    await self.router_cache.async_get_cache(
                        key=latency_key,
                        parent_otel_span=parent_otel_span,
                        local_only=True,
                    )
                    or {}
                )

                if id not in request_count_dict:
                    request_count_dict[id] = {}

                ## Latency
                caller_hung_up: Final = _caller_hung_up_on_speech(
                    response_obj, subscript(litellm_params, metadata_field)
                )
                if not caller_hung_up:
                    if (
                        len(request_count_dict[id].get("latency_normalized", []))
                        < self.routing_args.max_latency_list_size
                    ):
                        request_count_dict[id].setdefault("latency_normalized", []).append(final_value)
                    else:
                        request_count_dict[id]["latency_normalized"] = request_count_dict[id]["latency_normalized"][
                            1:
                        ] + [final_value]

                ## Time to first token
                if time_to_first_token is not None:
                    if (
                        len(request_count_dict[id].get("time_to_first_token_seconds", []))
                        < self.routing_args.max_latency_list_size
                    ):
                        request_count_dict[id].setdefault("time_to_first_token_seconds", []).append(time_to_first_token)
                    else:
                        request_count_dict[id]["time_to_first_token_seconds"] = request_count_dict[id][
                            "time_to_first_token_seconds"
                        ][1:] + [time_to_first_token]

                if precise_minute not in request_count_dict[id]:
                    request_count_dict[id][precise_minute] = {}

                ## TPM
                request_count_dict[id][precise_minute]["tpm"] = (
                    request_count_dict[id][precise_minute].get("tpm", 0) + total_tokens
                )

                ## RPM
                request_count_dict[id][precise_minute]["rpm"] = request_count_dict[id][precise_minute].get("rpm", 0) + 1

                await self._async_record_samples(
                    latency_key,
                    request_count_dict,
                    f"{id}",
                    "" if caller_hung_up else f"{final_value}",
                    time_to_first_token,
                )
                await self._async_increment_shared_usage(model_group, id, _shared_minute(now), total_tokens)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_logger.exception(
                "litellm.router_strategy.lowest_latency.py::async_log_success_event(): Exception occured - %s", e
            )

    def _get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, Any]],
        input_tokens: Callable[[object], int],
        request_kwargs: dict | None = None,
        request_count_dict: dict | None = None,
        *,
        now: datetime,
        shared_usage: Mapping[str, tuple[int, int]] = _NO_SHARED_USAGE,
    ):
        """Common logic for both sync and async get_available_deployments"""

        # -----------------------
        # Find lowest used model
        # ----------------------
        _latency_per_deployment: Final = {}
        lowest_latency = float("inf")

        precise_minute: Final = _precise_minute(now)

        deployment = None

        if request_count_dict is None:  # base case
            return

        all_deployments = request_count_dict
        for d in healthy_deployments:
            ## if healthy deployment not yet used
            if d["model_info"]["id"] not in all_deployments:
                all_deployments[d["model_info"]["id"]] = {
                    "latency_normalized": [0],
                    precise_minute: {"tpm": 0, "rpm": 0},
                }

        # randomly sample from all_deployments, incase all deployments have latency=0.0
        _items: Final = all_deployments.items()

        _all_deployments: Final = random.sample(list(_items), len(_items))
        all_deployments = dict(_all_deployments)
        ### GET AVAILABLE DEPLOYMENTS ### filter out any deployments > tpm/rpm limits

        potential_deployments: Final = []
        for item, item_map in all_deployments.items():
            ## get the item from model list
            _deployment = None
            for m in healthy_deployments:
                if item == m["model_info"]["id"]:
                    _deployment = m

            if _deployment is None:
                continue  # skip to next one

            _deployment_tpm = _configured_limit(_deployment, "tpm")
            _deployment_rpm = _configured_limit(_deployment, "rpm")
            if _deployment_tpm <= 0 or _deployment_rpm <= 0:
                continue
            item_latency = item_map.get("latency_normalized", [])
            item_ttft_latency = item_map.get("time_to_first_token_seconds", [])
            item_rpm = item_map.get(precise_minute, {}).get("rpm", 0)
            item_tpm = item_map.get(precise_minute, {}).get("tpm", 0)
            shared = shared_usage.get(f"{item}")

            ttft_samples = _usable_latency_samples(item_ttft_latency)
            use_ttft = (
                request_kwargs is not None
                and request_kwargs.get("stream", None) is not None
                and request_kwargs["stream"] is True
                and len(ttft_samples) > 0
            )
            selected_latency = (
                _percentile_latency(ttft_samples, self.routing_args.ttft_percentile)
                if use_ttft and self.routing_args.ttft_percentile is not None
                else _average_latency(ttft_samples if use_ttft else _usable_latency_samples(item_latency))
            )

            # -------------- #
            # Debugging Logic
            # -------------- #
            # We use _latency_per_deployment to log to langfuse, slack - this is not used to make a decision on routing
            # this helps a user to debug why the router picked a specfic deployment      #
            _deployment_api_base = _deployment.get("litellm_params", {}).get("api_base", "")
            if _deployment_api_base is not None:
                _latency_per_deployment[_deployment_api_base] = selected_latency
            # -------------- #
            # End of Debugging Logic
            # -------------- #

            if shared is not None and (
                shared[0] + input_tokens(_deployment) > _deployment_tpm or shared[1] + 1 > _deployment_rpm
            ):
                continue
            if (
                item_tpm + input_tokens(_deployment) > _deployment_tpm or item_rpm + 1 > _deployment_rpm
            ):  # if user passed in tpm / rpm in the model_list
                continue
            else:
                potential_deployments.append((_deployment, selected_latency))

        if len(potential_deployments) == 0:
            return None

        # Sort potential deployments by latency
        sorted_deployments: Final = sorted(potential_deployments, key=lambda x: x[1])

        # Find lowest latency deployment
        lowest_latency = sorted_deployments[0][1]

        # Find deployments within buffer of lowest latency
        buffer: Final = self.routing_args.lowest_latency_buffer * lowest_latency

        valid_deployments: Final = tuple(x for x in sorted_deployments if x[1] <= lowest_latency + buffer)

        random_valid_deployment: Final = random.choice(valid_deployments or sorted_deployments)
        deployment = random_valid_deployment[0]
        metadata_field: Final = self._select_metadata_field(request_kwargs)
        if request_kwargs is not None and metadata_field in request_kwargs:
            request_kwargs[metadata_field]["_latency_per_deployment"] = _latency_per_deployment
        return deployment

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        messages: list[dict[str, str]] | None = None,
        input: str | list[str] | None = None,
        request_kwargs: dict[str, object] | None = None,
    ):
        # get list of potential deployments
        latency_key: Final = f"{model_group}_map"

        parent_otel_span: Final[Span | None] = get_parent_otel_span_from_kwargs(request_kwargs)
        request_count_dict: Final = (
            await self.router_cache.async_get_cache(key=latency_key, parent_otel_span=parent_otel_span) or {}
        )
        now: Final = self.clock()

        return self._get_available_deployments(
            model_group,
            list(healthy_deployments),
            await deployment_input_tokens_async(messages, input, healthy_deployments),
            request_kwargs,
            request_count_dict,
            now=now,
            shared_usage=await self._async_shared_usage(model_group, healthy_deployments, now),
        )

    @with_service_target(ROUTER_USAGE_TARGET)
    def get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        messages: list[dict[str, str]] | None = None,
        input: str | list[str] | None = None,
        request_kwargs: dict[str, object] | None = None,
    ):
        """
        Returns a deployment with the lowest latency
        """
        # get list of potential deployments
        latency_key: Final = f"{model_group}_map"

        parent_otel_span: Final[Span | None] = get_parent_otel_span_from_kwargs(request_kwargs)
        request_count_dict = self.router_cache.get_cache(key=latency_key, parent_otel_span=parent_otel_span) or {}
        now: Final = self.clock()

        return self._get_available_deployments(
            model_group,
            list(healthy_deployments),
            deployment_input_tokens(messages, input, healthy_deployments),
            request_kwargs,
            request_count_dict,
            now=now,
            shared_usage=self._shared_usage(model_group, healthy_deployments, now),
        )
