#### What this does ####
#   picks based on response time (for streaming, this is time to first token)
import random
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import chain
from math import ceil, isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import Field

import litellm
from litellm import ModelResponse, verbose_logger
from litellm._internal_context import with_service_target
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import is_batch_retrieve_call_type
from litellm.litellm_core_utils.core_helpers import (
    float_of,
    get_parent_otel_span_from_kwargs,
    require_get,
    safe_divide_seconds,
    subscript,
)
from litellm.litellm_core_utils.deployment_pricing import deployment_backend_models
from litellm.litellm_core_utils.token_counter import embedding_aware_token_count
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET
from litellm.responses.utils import ResponseAPILoggingUtils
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


def _limit(deployment: Mapping[str, object], kind: Literal["tpm", "rpm"]) -> int | float:
    declared: Final = (
        deployment.get(kind, None)
        or require_get(deployment.get("litellm_params", {})).get(kind, None)
        or require_get(deployment.get("model_info", {})).get(kind, None)
    )
    if not declared:
        return float("inf")
    return declared if isinstance(declared, int | float) else float_of(declared)


def _deployment_id(deployment: Mapping[str, object]) -> str:
    return str(subscript(subscript(deployment, "model_info"), "id"))


def _input_tokens(
    messages: Sequence[Mapping[str, object]] | None, input: object, deployments: Sequence[Mapping[str, object]]
) -> int:
    try:
        return embedding_aware_token_count(messages, input, partial(deployment_backend_models, deployments))
    except Exception:
        return 0


def _limited_deployment_ids(deployments: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    return tuple(
        _deployment_id(deployment)
        for deployment in deployments
        if _limit(deployment, "tpm") != float("inf") or _limit(deployment, "rpm") != float("inf")
    )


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
    tpm: Final = counts[0::2]
    rpm: Final = counts[1::2]
    return MappingProxyType(
        {
            deployment_id: (deployment_tpm or 0, deployment_rpm or 0)
            for deployment_id, deployment_tpm, deployment_rpm in zip(deployment_ids, tpm, rpm, strict=True)
        }
    )


def _within_shared_limits(
    deployment: Mapping[str, object], shared: Mapping[str, tuple[int, int]], input_tokens: int
) -> bool:
    if not shared:
        return True
    counts: Final = shared.get(_deployment_id(deployment))
    if counts is None:
        return True
    tpm, rpm = counts
    return not (tpm + input_tokens > _limit(deployment, "tpm") or rpm + 1 > _limit(deployment, "rpm"))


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
        routing_args: dict = {},
        clock: Callable[[], datetime] = _local_now,
    ):
        self.router_cache = router_cache
        self.routing_args = RoutingArgs(**routing_args)
        self.clock: Final = clock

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

    def _shared_usage(
        self, model_group: str, deployments: Sequence[Mapping[str, object]], minute: str
    ) -> Mapping[str, tuple[int, int]]:
        redis_cache: Final = self.router_cache.redis_cache
        deployment_ids: Final = _limited_deployment_ids(deployments)
        if redis_cache is None or not deployment_ids:
            return _NO_SHARED_USAGE
        try:
            return _shared_usage_from(
                deployment_ids,
                redis_cache.batch_get_counts(list(_shared_usage_read_keys(model_group, deployment_ids, minute))),
            )
        except Exception as e:  # noqa: BLE001  # an unreadable shared count falls back to this worker's own
            verbose_logger.debug("lowest_latency: shared usage was not read - %s", e)
            return _NO_SHARED_USAGE

    async def _async_shared_usage(
        self, model_group: str, deployments: Sequence[Mapping[str, object]], minute: str
    ) -> Mapping[str, tuple[int, int]]:
        redis_cache: Final = self.router_cache.redis_cache
        deployment_ids: Final = _limited_deployment_ids(deployments)
        if redis_cache is None or not deployment_ids:
            return _NO_SHARED_USAGE
        try:
            return _shared_usage_from(
                deployment_ids,
                await redis_cache.async_batch_get_counts(
                    list(_shared_usage_read_keys(model_group, deployment_ids, minute))
                ),
            )
        except Exception as e:  # noqa: BLE001  # see _shared_usage
            verbose_logger.debug("lowest_latency: shared usage was not read - %s", e)
            return _NO_SHARED_USAGE

    async def _async_select(
        self,
        model_group: str,
        deployments: Sequence[Mapping[str, object]],
        input_tokens: int,
        request_kwargs: dict[str, object] | None,
        parent_otel_span: Span | None,
    ) -> Mapping[str, object] | None:
        request_count_dict: Final = (
            await self.router_cache.async_get_cache(key=f"{model_group}_map", parent_otel_span=parent_otel_span) or {}
        )
        now: Final = self.clock()
        shared: Final = await self._async_shared_usage(model_group, deployments, _shared_minute(now))
        return self._get_available_deployments(
            model_group,
            [deployment for deployment in deployments if _within_shared_limits(deployment, shared, input_tokens)],
            request_kwargs,
            request_count_dict,
            input_tokens=input_tokens,
            usage_minute=_precise_minute(now),
        )

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_success_event(self, kwargs: Mapping[str, object], response_obj: object, start_time, end_time):
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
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
                            total_tokens = _usage.total_tokens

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
                if not _caller_hung_up_on_speech(response_obj, subscript(litellm_params, metadata_field)):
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

                self.router_cache.set_cache(
                    key=latency_key, value=request_count_dict, ttl=self.routing_args.ttl
                )  # reset map within window
                self._increment_shared_usage(model_group, id, _shared_minute(now), total_tokens)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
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
                    request_count_dict: Final = await self.router_cache.async_get_cache(key=latency_key) or {}

                    if id not in request_count_dict:
                        request_count_dict[id] = {}

                    ## Latency - give 1000s penalty for failing
                    if (
                        len(request_count_dict[id].get("latency_normalized", []))
                        < self.routing_args.max_latency_list_size
                    ):
                        request_count_dict[id].setdefault("latency_normalized", []).append(1000.0)
                    else:
                        request_count_dict[id]["latency_normalized"] = request_count_dict[id]["latency_normalized"][
                            1:
                        ] + [1000.0]

                    await self.router_cache.async_set_cache(
                        key=latency_key,
                        value=request_count_dict,
                        ttl=self.routing_args.ttl,
                    )  # reset map within window
            else:
                # do nothing if it's not a timeout error
                return
        except Exception as e:
            verbose_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
            )

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_success_event(self, kwargs: Mapping[str, object], response_obj: object, start_time, end_time):
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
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
                            total_tokens = _usage.total_tokens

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
                if not _caller_hung_up_on_speech(response_obj, subscript(litellm_params, metadata_field)):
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

                await self.router_cache.async_set_cache(
                    key=latency_key, value=request_count_dict, ttl=self.routing_args.ttl
                )  # reset map within window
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
        healthy_deployments: list,
        request_kwargs: dict | None = None,
        request_count_dict: dict | None = None,
        *,
        input_tokens: int,
        usage_minute: str,
    ):
        """Common logic for both sync and async get_available_deployments"""

        # -----------------------
        # Find lowest used model
        # ----------------------
        _latency_per_deployment: Final = {}
        lowest_latency = float("inf")

        precise_minute: Final = usage_minute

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

            _deployment_tpm = (
                _deployment.get("tpm", None)
                or _deployment.get("litellm_params", {}).get("tpm", None)
                or _deployment.get("model_info", {}).get("tpm", None)
                or float("inf")
            )

            _deployment_rpm = (
                _deployment.get("rpm", None)
                or _deployment.get("litellm_params", {}).get("rpm", None)
                or _deployment.get("model_info", {}).get("rpm", None)
                or float("inf")
            )
            item_latency = item_map.get("latency_normalized", [])
            item_ttft_latency = item_map.get("time_to_first_token_seconds", [])
            item_rpm = item_map.get(precise_minute, {}).get("rpm", 0)
            item_tpm = item_map.get(precise_minute, {}).get("tpm", 0)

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

            if (
                item_tpm + input_tokens > _deployment_tpm or item_rpm + 1 > _deployment_rpm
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
        input: str | Sequence[object] | None = None,
        request_kwargs: dict[str, object] | None = None,
    ):
        return await self._async_select(
            model_group,
            healthy_deployments,
            _input_tokens(messages, input, healthy_deployments),
            request_kwargs,
            get_parent_otel_span_from_kwargs(request_kwargs),
        )

    @with_service_target(ROUTER_USAGE_TARGET)
    def get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        messages: list[dict[str, str]] | None = None,
        input: str | Sequence[object] | None = None,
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
        input_tokens: Final = _input_tokens(messages, input, healthy_deployments)
        shared: Final = self._shared_usage(model_group, healthy_deployments, _shared_minute(now))

        return self._get_available_deployments(
            model_group,
            [
                deployment
                for deployment in healthy_deployments
                if _within_shared_limits(deployment, shared, input_tokens)
            ],
            request_kwargs,
            request_count_dict,
            input_tokens=input_tokens,
            usage_minute=_precise_minute(now),
        )
