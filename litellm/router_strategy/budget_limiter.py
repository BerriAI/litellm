"""
Provider budget limiting

Use this if you want to set $ budget limits for each provider.

Note: This is a filter, like tag-routing. Meaning it will accept healthy deployments and then filter out deployments that have exceeded their budget limit.

This means you can use this with weighted-pick, lowest-latency, simple-shuffle, routing etc

Example:
```
openai:
        budget_limit: 0.000000000001
        time_period: 1d
anthropic:
        budget_limit: 100
        time_period: 7d
```
"""

import asyncio
import builtins
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from types import MappingProxyType
from typing import Any, Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import (
    INCREMENT_IN_WINDOW_SCRIPT,
    RedisCache,
    RedisCircuitBreakerOpenError,
    RedisPipelineIncrementOperation,
    log_redis_failure,
)
from litellm.integrations.custom_logger import CustomLogger, Span
from litellm.litellm_core_utils.batch_utils import (
    ChargeOnceJob,
    defers_batch_cost,
    job_charged_once_marker_key,
    job_to_charge_once,
)
from litellm.litellm_core_utils.core_helpers import (
    require_attributes,
)
from litellm.litellm_core_utils.duration_parser import duration_in_seconds_from
from litellm.llms.gemini.empty_image_response import is_answer_without_an_image
from litellm.router_strategy.tag_based_routing import get_tags_from_request_kwargs
from litellm.router_utils.cooldown_callbacks import (
    get_prometheus_logger_from_callbacks,
)
from litellm.types.caching import RedisWindow
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import LiteLLM_Params, RouterErrors
from litellm.types.utils import BudgetConfig, FailureLoggedCost, GenericBudgetConfigType, StandardLoggingPayload
from litellm.types.utils import BudgetConfig as GenericBudgetInfo

DEFAULT_REDIS_SYNC_INTERVAL: Final = 1
_CALLBACK_FIELDS: Final = TypeAdapter(dict[str, object])
_JOB_CHARGE_VALUES: Final = TypeAdapter(tuple[object, float])
_PAYLOADLESS_CALL_TYPES: Final[frozenset[str]] = frozenset(
    (
        "_arealtime",
        "aget_interaction",
        "adelete_interaction",
        "acancel_interaction",
        "acreate_realtime_client_secret",
        "acreate_realtime_transcription_session",
        "arealtime_calls",
        "acreate_realtime_translation_client_secret",
        "arealtime_translation_calls",
    )
)


class _SupportsGet(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


def _billed_failure_cost(kwargs: Mapping[str, object]) -> float:
    payload: Final = kwargs.get("standard_logging_object")
    cost: Final = _CALLBACK_FIELDS.validate_python(payload).get("response_cost") if isinstance(payload, dict) else None
    return float(cost) if isinstance(cost, int | float) else 0.0


def cost_left_after_failed_attempts(kwargs: Mapping[str, object], response_cost: float) -> float:
    already_counted: Final = kwargs.get("failure_logged_cost_billed_on_success")
    if not isinstance(already_counted, FailureLoggedCost):
        return response_cost
    return max(response_cost - already_counted.cost, 0.0)


def _model_info_id(deployment: Mapping[str, object]) -> object:
    return require_attributes(deployment.get("model_info", {}), _SupportsGet, "get").get("id")


def _deployment_budget(deployment: Mapping[str, object]) -> tuple[object, GenericBudgetInfo] | None:
    litellm_params: Final = deployment.get("litellm_params", {})
    model_id: Final = require_attributes(deployment.get("model_info") or {}, _SupportsGet, "get").get("id")
    params: Final = require_attributes(litellm_params, _SupportsGet, "get")
    max_budget: Final = params.get("max_budget")
    budget_duration: Final = params.get("budget_duration")

    verbose_router_logger.debug(
        "Init Deployment Budget: max_budget: %s, budget_duration: %s, model_id: %s",
        max_budget,
        budget_duration,
        model_id,
    )
    if max_budget is None or budget_duration is None or model_id is None:
        return None
    return model_id, GenericBudgetInfo(time_period=budget_duration, budget_limit=max_budget)


class _LiteLLMParamsDictView:
    """
    Lightweight attribute view over `litellm_params` dict.

    This avoids pydantic construction in request hot-path while preserving
    attribute-style access used by `litellm.get_llm_provider(...)`.
    """

    __slots__ = ("_params",)

    def __init__(self, params: Mapping[str, object]):
        self._params = params

    def __getattr__(self, key: str) -> object:
        return self._params.get(key)

    def __getitem__(self, key: str) -> object:
        return self._params.get(key)

    def __contains__(self, key: str) -> bool:
        return key in self._params

    def get(self, key: str, default: object = None) -> object:
        return self._params.get(key, default)

    def keys(self):
        return self._params.keys()

    def values(self):
        return self._params.values()

    def items(self):
        return self._params.items()

    def __iter__(self):
        return iter(self._params)

    def __len__(self) -> int:
        return len(self._params)

    def dict(self) -> builtins.dict[str, object]:
        return dict(self._params)

    def model_dump(self) -> builtins.dict[str, object]:
        return dict(self._params)


@dataclass(frozen=True, slots=True)
class BudgetWindow:
    opened_at: float
    closes_at: float

    @staticmethod
    def starting(opened_at: float, budget_duration: str) -> "BudgetWindow":
        return BudgetWindow(opened_at, opened_at + budget_window_seconds(opened_at, budget_duration))

    def is_open(self, now: float) -> bool:
        return now < self.closes_at

    def in_redis(self, now: float) -> RedisWindow:
        return RedisWindow(
            remaining_ms=max(1, int((self.closes_at - now) * 1000)),
            length_ms=int((self.closes_at - self.opened_at) * 1000),
        )


class QueuedIncrement(TypedDict):
    key: ReadOnly[str]
    increment_value: ReadOnly[float]
    window: ReadOnly[BudgetWindow]


# Sets the window start unless another instance already replaced the one this caller saw end, and answers the start
# every instance then shares.
_OPEN_WINDOW_SCRIPT: Final = """
local held = redis.call("GET", KEYS[1])
if held and tonumber(held) and tonumber(held) ~= tonumber(ARGV[1]) then
    return held
end
redis.call("SET", KEYS[1], ARGV[2], "PX", ARGV[3])
return ARGV[2]
"""
_WINDOW_START: Final = TypeAdapter(float)
_WINDOW_SPEND: Final = TypeAdapter(float)


def _sum_increments_by_key(operations: Sequence[QueuedIncrement]) -> Mapping[str, float]:
    by_key: Final = groupby(
        sorted(operations, key=lambda operation: operation["key"]),
        key=lambda operation: operation["key"],
    )
    return MappingProxyType({key: sum(operation["increment_value"] for operation in group) for key, group in by_key})


def budget_window_seconds(started_at: float, budget_duration: str) -> int:
    return duration_in_seconds_from(start=datetime.fromtimestamp(started_at, tz=timezone.utc), duration=budget_duration)


class RouterBudgetLimiting(CustomLogger):
    def __init__(
        self,
        dual_cache: DualCache,
        provider_budget_config: dict | None,
        model_list: Sequence[Mapping[str, object]] | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.dual_cache = dual_cache
        self._clock = clock
        self.redis_increment_operation_queue: list[QueuedIncrement] = []
        self._redis_increment_queue_lock = asyncio.Lock()
        self._redis_increment_flush_lock = asyncio.Lock()
        self._detached_increment_operations: tuple[QueuedIncrement, ...] | None = None
        self._sync_task: asyncio.Task[None] = asyncio.create_task(self.periodic_sync_in_memory_spend_with_redis())
        self._retired = False
        self._provider_windows_to_reopen: frozenset[str] = frozenset()
        self._flush_after_retire: asyncio.Task[None] | None = None
        self.provider_budget_config: GenericBudgetConfigType | None = provider_budget_config
        self.deployment_budget_config: Mapping[object, GenericBudgetInfo] | None = None
        self.tag_budget_config: GenericBudgetConfigType | None = None
        self._init_provider_budgets()
        self._init_deployment_budgets(model_list=model_list)
        self._init_tag_budgets()

        # Add self to litellm callbacks if it's a list
        if isinstance(litellm.callbacks, list):
            litellm.logging_callback_manager.add_litellm_callback(self)

    def retire(self) -> None:
        self._sync_task.cancel()
        self._retired = True
        self._schedule_flush_after_retire()

    def _schedule_flush_after_retire(self) -> None:
        if self._flush_after_retire is not None and not self._flush_after_retire.done():
            return
        if not self._has_unwritten_increments():
            return
        try:
            loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._flush_after_retire = loop.create_task(self._drain_increments_after_retire())

    def _has_unwritten_increments(self) -> bool:
        return bool(self.redis_increment_operation_queue) or self._detached_increment_operations is not None

    async def _drain_increments_after_retire(self) -> None:
        while self._has_unwritten_increments():
            if not await self._push_in_memory_increments_to_redis():
                await asyncio.sleep(DEFAULT_REDIS_SYNC_INTERVAL)

    @with_service_target("router_budgets")
    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict[str, object] | None = None,
        parent_otel_span: Span | None = None,
    ) -> list[dict[str, object]]:
        """
        Filter out deployments that have exceeded their provider budget limit.


        Example:
        if deployment = openai/gpt-3.5-turbo
            and openai spend > openai budget limit
                then skip this deployment
        """

        # If a single deployment is passed, convert it to a list
        if isinstance(healthy_deployments, dict):
            healthy_deployments = [healthy_deployments]

        # Don't do any filtering if there are no healthy deployments
        if len(healthy_deployments) == 0:
            return healthy_deployments

        potential_deployments: list[dict] = []

        (
            cache_keys,
            provider_configs,
            deployment_configs,
            deployment_providers,
        ) = await self._async_get_cache_keys_for_router_budget_limiting(
            healthy_deployments=healthy_deployments,
            request_kwargs=request_kwargs,
        )

        # Single cache read for all spend values
        if len(cache_keys) > 0:
            _current_spends: Final = await self.dual_cache.async_batch_get_cache(
                keys=cache_keys,
                parent_otel_span=parent_otel_span,
            )
            current_spends: Final[list] = _current_spends or [0.0] * len(cache_keys)

            # Map spends to their respective keys
            spend_map: Final[dict[str, float]] = {}
            for idx, key in enumerate(cache_keys):
                spend_map[key] = float(current_spends[idx] or 0.0)

            (
                potential_deployments,
                deployment_above_budget_info,
            ) = self._filter_out_deployments_above_budget(
                healthy_deployments=healthy_deployments,
                provider_configs=provider_configs,
                deployment_configs=deployment_configs,
                deployment_providers=deployment_providers,
                spend_map=spend_map,
                potential_deployments=potential_deployments,
                request_tags=get_tags_from_request_kwargs(
                    request_kwargs=request_kwargs,
                ),
            )

            if len(potential_deployments) == 0:
                raise ValueError(
                    f"{RouterErrors.no_deployments_with_provider_budget_routing.value}: {deployment_above_budget_info}"
                )

            return potential_deployments
        else:
            return healthy_deployments

    def _filter_out_deployments_above_budget(
        self,
        potential_deployments: list[dict[str, object]],
        healthy_deployments: Sequence[dict[str, object]],
        provider_configs: dict[str, GenericBudgetInfo],
        deployment_configs: Mapping[object, GenericBudgetInfo],
        deployment_providers: list[str | None],
        spend_map: dict[str, float],
        request_tags: list[str],
    ) -> tuple[list[dict[str, object]], str]:
        """
        Filter out deployments that have exceeded their budget limit.
        Follow budget checks are run here:
            - Provider budget
            - Deployment budget
            - Request tags budget
        Returns:
            Tuple[List[Dict[str, Any]], str]:
                - A tuple containing the filtered deployments
                - A string containing debug information about deployments that exceeded their budget limit.
        """
        # Filter deployments based on both provider and deployment budgets
        deployment_above_budget_info: str = ""
        for idx, deployment in enumerate(healthy_deployments):
            is_within_budget = True

            # Check provider budget
            if self.provider_budget_config:
                if idx < len(deployment_providers):
                    provider = deployment_providers[idx]
                else:
                    provider = self._get_llm_provider_for_deployment(deployment)
                if provider in provider_configs:
                    config = provider_configs[provider]
                    if config.max_budget is None:
                        continue
                    current_spend = spend_map.get(f"provider_spend:{provider}:{config.budget_duration}", 0.0)
                    self._track_provider_remaining_budget_prometheus(
                        provider=provider,
                        spend=current_spend,
                        budget_limit=config.max_budget,
                    )

                    if config.max_budget and current_spend >= config.max_budget:
                        debug_msg = f"Exceeded budget for provider {provider}: {current_spend} >= {config.max_budget}"
                        deployment_above_budget_info += f"{debug_msg}\n"
                        is_within_budget = False
                        continue

            # Check deployment budget
            if self.deployment_budget_config and is_within_budget:
                _model_name = deployment.get("model_name")
                _litellm_params = require_attributes(deployment.get("litellm_params") or {}, _SupportsGet, "get")
                _litellm_model_name = _litellm_params.get("model")
                model_id = _model_info_id(deployment)
                if model_id in deployment_configs:
                    config = deployment_configs[model_id]
                    current_spend = spend_map.get(f"deployment_spend:{model_id}:{config.budget_duration}", 0.0)
                    if config.max_budget and current_spend >= config.max_budget:
                        debug_msg = f"Exceeded budget for deployment model_name: {_model_name}, litellm_params.model: {_litellm_model_name}, model_id: {model_id}: {current_spend} >= {config.max_budget}"
                        verbose_router_logger.debug(debug_msg)
                        deployment_above_budget_info += f"{debug_msg}\n"
                        is_within_budget = False
                        continue
            # Check tag budget
            if self.tag_budget_config and is_within_budget:
                for _tag in request_tags:
                    _tag_budget_config = self._get_budget_config_for_tag(_tag)
                    if _tag_budget_config:
                        _tag_spend = spend_map.get(
                            f"tag_spend:{_tag}:{_tag_budget_config.budget_duration}",
                            0.0,
                        )
                        if _tag_budget_config.max_budget and _tag_spend >= _tag_budget_config.max_budget:
                            debug_msg = f"Exceeded budget for tag='{_tag}', tag_spend={_tag_spend}, tag_budget_limit={_tag_budget_config.max_budget}"
                            verbose_router_logger.debug(debug_msg)
                            deployment_above_budget_info += f"{debug_msg}\n"
                            is_within_budget = False
                            continue
            if is_within_budget:
                potential_deployments.append(deployment)

        return potential_deployments, deployment_above_budget_info

    async def _async_get_cache_keys_for_router_budget_limiting(
        self,
        healthy_deployments: Sequence[Mapping[str, object]],
        request_kwargs: Mapping[str, object] | None = None,
    ) -> tuple[
        list[str],
        dict[str, GenericBudgetInfo],
        dict[object, GenericBudgetInfo],
        list[str | None],
    ]:
        """
        Returns list of cache keys to fetch from router cache for budget limiting and provider and deployment configs

        Returns:
            Tuple[List[str], Dict[str, GenericBudgetInfo], Dict[str, GenericBudgetInfo], List[Optional[str]]]:
                - List of cache keys to fetch from router cache for budget limiting
                - Dict of provider budget configs `provider_configs`
                - Dict of deployment budget configs `deployment_configs`
                - List of resolved providers aligned by deployment index `deployment_providers`
        """
        cache_keys: Final[list[str]] = []
        provider_configs: Final[dict[str, GenericBudgetInfo]] = {}
        deployment_configs: Final[dict[object, GenericBudgetInfo]] = {}
        deployment_providers: Final[list[str | None]] = []

        # Resolve tags once before the loop (loop-invariant)
        _request_tags: list[str] = []
        if self.tag_budget_config:
            _request_tags = get_tags_from_request_kwargs(
                request_kwargs=request_kwargs,
            )

        for deployment in healthy_deployments:
            # Check provider budgets
            if self.provider_budget_config:
                provider = self._get_llm_provider_for_deployment(deployment)
                deployment_providers.append(provider)
                if provider is not None:
                    budget_config = self._get_budget_config_for_provider(provider)
                    if budget_config is not None and budget_config.budget_duration is not None:
                        provider_configs[provider] = budget_config
                        cache_keys.append(f"provider_spend:{provider}:{budget_config.budget_duration}")

            # Check deployment budgets
            if self.deployment_budget_config:
                model_id = _model_info_id(deployment)
                if model_id is not None:
                    budget_config = self._get_budget_config_for_deployment(model_id)
                    if budget_config is not None:
                        deployment_configs[model_id] = budget_config
                        cache_keys.append(f"deployment_spend:{model_id}:{budget_config.budget_duration}")

        # Check tag budgets (outside loop — tags are per-request, not per-deployment)
        for _tag in _request_tags:
            _tag_budget_config = self._get_budget_config_for_tag(_tag)
            if _tag_budget_config:
                cache_keys.append(f"tag_spend:{_tag}:{_tag_budget_config.budget_duration}")
        return (
            cache_keys,
            provider_configs,
            deployment_configs,
            deployment_providers,
        )

    async def _get_or_set_budget_start_time(self, start_time_key: str, current_time: float, ttl_seconds: int) -> float:
        """
        Checks if the key = `provider_budget_start_time:{provider}` exists in cache.

        If it does, return the value.
        If it does not, set the key to `current_time` and return the value.
        """
        budget_start: Final = await self.dual_cache.async_get_cache(start_time_key)
        if budget_start is None:
            await self.dual_cache.async_set_cache(key=start_time_key, value=current_time, ttl=ttl_seconds)
            return current_time
        return float(budget_start)

    async def _open_budget_window(
        self, spend_key: str, start_time_key: str, current_time: float, budget_duration: str
    ) -> BudgetWindow:
        """
        The budget window every instance is in, opening one at `current_time` if the last one ended.

        Entering a window also resets this instance's spend to what the window already holds.
        """
        held: Final[object] = self.dual_cache.in_memory_cache.get_cache(start_time_key)
        held_start: Final = None if held is None else _WINDOW_START.validate_python(held)
        if held_start is not None:
            held_window: Final = BudgetWindow.starting(held_start, budget_duration)
            if held_window.is_open(current_time):
                return held_window
        window: Final = await self._open_shared_window(
            start_time_key=start_time_key,
            ended_start=held_start,
            current_time=current_time,
            budget_duration=budget_duration,
        )
        await self._enter_window(
            spend_key=spend_key, start_time_key=start_time_key, window=window, current_time=current_time
        )
        return window

    async def _open_shared_window(
        self, start_time_key: str, ended_start: float | None, current_time: float, budget_duration: str
    ) -> BudgetWindow:
        own_window: Final = BudgetWindow.starting(current_time, budget_duration)
        redis_cache: Final = self.dual_cache.redis_cache
        if redis_cache is None:
            return own_window
        try:
            shared_start: Final = _WINDOW_START.validate_python(
                await redis_cache.async_register_script(_OPEN_WINDOW_SCRIPT)(
                    keys=[start_time_key],
                    args=[
                        "" if ended_start is None else repr(ended_start),
                        repr(current_time),
                        own_window.in_redis(current_time)["remaining_ms"],
                    ],
                )
            )
        except Exception as e:  # noqa: BLE001  # without Redis this instance keeps enforcing the budget on its own
            log_redis_failure(verbose_router_logger, logging.ERROR, "Error opening budget window in Redis", e)
            return own_window
        shared_window: Final = BudgetWindow.starting(shared_start, budget_duration)
        if shared_start == current_time or shared_window.is_open(current_time):
            return shared_window
        return await self._open_shared_window(
            start_time_key=start_time_key,
            ended_start=shared_start,
            current_time=current_time,
            budget_duration=budget_duration,
        )

    async def _enter_window(
        self, spend_key: str, start_time_key: str, window: BudgetWindow, current_time: float
    ) -> None:
        in_memory_cache: Final = self.dual_cache.in_memory_cache
        redis_cache: Final = self.dual_cache.redis_cache
        async with self._get_redis_increment_queue_lock():
            if in_memory_cache.get_cache(start_time_key) == window.opened_at:
                return
            shared_spend: Final = (
                0.0
                if redis_cache is None or window.opened_at == current_time
                else await self._read_shared_spend(redis_cache, spend_key, window.in_redis(current_time))
            )
            for key, value in (
                (spend_key, shared_spend),
                (start_time_key, window.opened_at),
            ):
                in_memory_cache.set_cache(key, value, ttl=window.closes_at - current_time, replace_ttl=True)

    @staticmethod
    async def _read_shared_spend(redis_cache: RedisCache, spend_key: str, window: RedisWindow) -> float:
        """What the window holds in Redis. Adding nothing to it clears a counter the last window left behind."""
        try:
            return _WINDOW_SPEND.validate_python(
                await redis_cache.async_register_script(INCREMENT_IN_WINDOW_SCRIPT)(
                    keys=[spend_key], args=["0", window["remaining_ms"], window["length_ms"]]
                )
            )
        except Exception as e:  # noqa: BLE001  # without Redis this instance keeps enforcing the budget on its own
            log_redis_failure(verbose_router_logger, logging.ERROR, "Error reading budget window spend from Redis", e)
            return 0.0

    async def _increment_spend_in_window(self, spend_key: str, response_cost: float, window: BudgetWindow) -> None:
        """
        Increment spend within an open budget window

        - Increments the spend in memory cache (so spend instantly updated in memory)
        - Queues the increment for the batched Redis pipeline when Redis is configured, since only a multi instance
          deployment has anything to sync
        """
        async with self._get_redis_increment_queue_lock():
            await self.dual_cache.in_memory_cache.async_increment(
                key=spend_key,
                value=response_cost,
                ttl=window.closes_at - self._clock(),
            )
            if self.dual_cache.redis_cache is None:
                return
            self.redis_increment_operation_queue.append(
                QueuedIncrement(key=spend_key, increment_value=response_cost, window=window)
            )
            if self._retired:
                self._schedule_flush_after_retire()

    def _get_redis_increment_queue_lock(self) -> asyncio.Lock:
        return self._redis_increment_queue_lock

    async def _detach_queued_increment_operations(self) -> tuple[QueuedIncrement, ...]:
        async with self._get_redis_increment_queue_lock():
            if self._detached_increment_operations is not None:
                return self._detached_increment_operations
            increment_operations_to_flush: Final = tuple(self.redis_increment_operation_queue)
            if not increment_operations_to_flush:
                return increment_operations_to_flush
            self.redis_increment_operation_queue = []
            self._detached_increment_operations = increment_operations_to_flush
            return increment_operations_to_flush

    async def _clear_detached_increment_operations(self) -> None:
        async with self._get_redis_increment_queue_lock():
            self._detached_increment_operations = None

    async def _requeue_detached_increment_operations(self) -> None:
        async with self._get_redis_increment_queue_lock():
            detached_increment_operations: Final = self._detached_increment_operations
            if detached_increment_operations is None:
                return
            operations: Final = (*detached_increment_operations, *self.redis_increment_operation_queue)
            windows: Final = tuple(dict.fromkeys((operation["key"], operation["window"]) for operation in operations))
            self.redis_increment_operation_queue = [
                QueuedIncrement(
                    key=key,
                    increment_value=sum(
                        operation["increment_value"]
                        for operation in operations
                        if (operation["key"], operation["window"]) == (key, window)
                    ),
                    window=window,
                )
                for key, window in windows
            ]
            self._detached_increment_operations = None

    async def _flush_queued_increment_operations(self, redis_cache: RedisCache) -> bool:
        flush_task: Final = asyncio.create_task(self._write_queued_increment_operations(redis_cache))
        return await self._await_flush_task(flush_task)

    async def _await_flush_task(self, flush_task: asyncio.Task[bool]) -> bool:
        try:
            return await asyncio.shield(flush_task)
        except asyncio.CancelledError:
            while not flush_task.done():
                try:
                    await asyncio.shield(flush_task)
                except asyncio.CancelledError:
                    continue
            flush_task.result()
            raise

    @with_service_target("router_budgets")
    async def _write_queued_increment_operations(self, redis_cache: RedisCache) -> bool:
        increment_operations_to_flush: Final = await self._detach_queued_increment_operations()
        if len(increment_operations_to_flush) == 0:
            await self._clear_detached_increment_operations()
            return True

        verbose_router_logger.debug(
            "Pushing Redis Increment Pipeline for queue: %s",
            increment_operations_to_flush,
        )
        now: Final = self._clock()
        increment_list: Final = [
            RedisPipelineIncrementOperation(
                key=operation["key"],
                increment_value=operation["increment_value"],
                ttl=max(1, int(operation["window"].closes_at - now)),
                window=operation["window"].in_redis(now),
            )
            for operation in increment_operations_to_flush
        ]
        try:
            await redis_cache.async_increment_pipeline(increment_list=increment_list)
        except Exception as error:
            log_redis_failure(verbose_router_logger, logging.ERROR, "Error syncing in-memory cache with Redis", error)
            await self._requeue_detached_increment_operations()
            return False
        await self._clear_detached_increment_operations()
        return True

    @with_service_target("router_budgets")
    async def async_log_success_event(self, kwargs, response_obj: object, start_time: object, end_time: object):
        """Original method now uses helper functions"""
        verbose_router_logger.debug("in RouterBudgetLimiting.async_log_success_event")
        callback_fields: Final = _CALLBACK_FIELDS.validate_python(kwargs)
        call_type: Final = callback_fields.get("call_type")
        if isinstance(call_type, str) and call_type in _PAYLOADLESS_CALL_TYPES:
            return
        standard_logging_payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object", None)
        if standard_logging_payload is None:
            raise ValueError("standard_logging_payload is required")

        polled_response, billed_cost = _JOB_CHARGE_VALUES.validate_python(
            (response_obj, _CALLBACK_FIELDS.validate_python(standard_logging_payload).get("response_cost", 0))
        )
        response_cost: Final = cost_left_after_failed_attempts(callback_fields, billed_cost)
        model_id: Final[str] = str(standard_logging_payload.get("model_id", ""))
        custom_llm_provider: Final[str | None] = standard_logging_payload.get("custom_llm_provider")

        if defers_batch_cost(callback_fields, polled_response):
            return

        job: Final = job_to_charge_once(callback_fields, polled_response, response_cost)

        budget_config: Final = (
            self._get_budget_config_for_provider(custom_llm_provider) if custom_llm_provider is not None else None
        )
        if custom_llm_provider is not None and budget_config is not None:
            # increment spend for provider
            spend_key: Final = f"provider_spend:{custom_llm_provider}:{budget_config.budget_duration}"
            start_time_key: Final = f"provider_budget_start_time:{custom_llm_provider}"
            await self._increment_spend_for_key(
                budget_config=budget_config,
                spend_key=spend_key,
                start_time_key=start_time_key,
                response_cost=response_cost,
                job=job,
            )

        deployment_budget_config: Final = self._get_budget_config_for_deployment(model_id)
        if deployment_budget_config:
            # increment spend for specific deployment id
            deployment_spend_key: Final = f"deployment_spend:{model_id}:{deployment_budget_config.budget_duration}"
            deployment_start_time_key: Final = f"deployment_budget_start_time:{model_id}"
            await self._increment_spend_for_key(
                budget_config=deployment_budget_config,
                spend_key=deployment_spend_key,
                start_time_key=deployment_start_time_key,
                response_cost=response_cost,
                job=job,
            )

        request_tags: Final = get_tags_from_request_kwargs(
            callback_fields,
        )
        if len(request_tags) > 0:
            for _tag in request_tags:
                _tag_budget_config = self._get_budget_config_for_tag(_tag)
                if _tag_budget_config:
                    _tag_spend_key = f"tag_spend:{_tag}:{_tag_budget_config.budget_duration}"
                    _tag_start_time_key = f"tag_budget_start_time:{_tag}"
                    await self._increment_spend_for_key(
                        budget_config=_tag_budget_config,
                        spend_key=_tag_spend_key,
                        start_time_key=_tag_start_time_key,
                        response_cost=response_cost,
                        job=job,
                    )

    def logs_failed_attempt(self, exception: BaseException) -> bool:
        return is_answer_without_an_image(exception)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if _billed_failure_cost(kwargs) > 0:
            await self.async_log_success_event(kwargs, response_obj, start_time, end_time)  # pyright: ignore[reportUnknownMemberType]  # the success hook keeps CustomLogger's unannotated signature

    async def _increment_spend_for_key(
        self,
        budget_config: GenericBudgetInfo,
        spend_key: str,
        start_time_key: str,
        response_cost: float,
        job: ChargeOnceJob | None = None,
    ):
        if budget_config.budget_duration is None:
            return

        current_time: Final = self._clock()
        new_window_seconds: Final = budget_window_seconds(current_time, budget_config.budget_duration)
        if job is not None and not await self._claim_job_charge(spend_key, job, new_window_seconds):
            if job.repeat_poll_cost > 0:
                await self._increment_spend_for_key(
                    budget_config=budget_config,
                    spend_key=spend_key,
                    start_time_key=start_time_key,
                    response_cost=job.repeat_poll_cost,
                )
            return

        await self._reopen_provider_budget(start_time_key)
        window: Final = await self._open_budget_window(
            spend_key=spend_key,
            start_time_key=start_time_key,
            current_time=current_time,
            budget_duration=budget_config.budget_duration,
        )
        await self._increment_spend_in_window(spend_key=spend_key, response_cost=response_cost, window=window)

        verbose_router_logger.debug("Incremented spend for %s by %s", spend_key, response_cost)

    async def _claim_job_charge(self, spend_key: str, job: ChargeOnceJob, ttl_seconds: int) -> bool:
        marker_key: Final = job_charged_once_marker_key(spend_key=spend_key, job=job)
        redis_cache: Final = self.dual_cache.redis_cache
        if redis_cache is not None:
            polls: Final = await redis_cache.async_increment(key=marker_key, value=1, ttl=ttl_seconds, refresh_ttl=True)
            return polls == 1
        local_polls: Final = await self.dual_cache.in_memory_cache.async_increment(
            key=marker_key, value=1, ttl=ttl_seconds, refresh_ttl=True
        )
        return local_polls == 1

    @with_service_target("router_budgets")
    async def periodic_sync_in_memory_spend_with_redis(self):
        """
        Handler that triggers sync_in_memory_spend_with_redis every DEFAULT_REDIS_SYNC_INTERVAL seconds

        Required for multi-instance environment usage of provider budgets
        """
        while True:
            try:
                await self._sync_in_memory_spend_with_redis()
                await asyncio.sleep(
                    DEFAULT_REDIS_SYNC_INTERVAL
                )  # Wait for DEFAULT_REDIS_SYNC_INTERVAL seconds before next sync
            except Exception as e:
                verbose_router_logger.error("Error in periodic sync task: %s", e)
                await asyncio.sleep(
                    DEFAULT_REDIS_SYNC_INTERVAL
                )  # Still wait DEFAULT_REDIS_SYNC_INTERVAL seconds on error before retrying

    async def _push_in_memory_increments_to_redis(self) -> bool:
        """
        How this works:
        - async_log_success_event collects all provider spend increments in `redis_increment_operation_queue`
        - This function pushes all increments to Redis in a batched pipeline to optimize performance

        Only runs if Redis is initialized. Returns False when the detached batch could not be
        written, so callers must not treat Redis as up to date.
        """
        redis_cache: Final = self.dual_cache.redis_cache
        if redis_cache is None:
            return True

        flush_task: Final = asyncio.create_task(self._flush_queued_increments_with_lock(redis_cache))
        return await self._await_flush_task(flush_task)

    async def _flush_queued_increments_with_lock(self, redis_cache: RedisCache) -> bool:
        async with self._redis_increment_flush_lock:
            return await self._flush_queued_increment_operations(redis_cache)

    async def _sync_in_memory_spend_with_redis(self):
        """
        Ensures in-memory cache is updated with latest Redis values for all provider spends.

        Why Do we need this?
        - Optimization to hit sub 100ms latency. Performance was impacted when redis was used for read/write per request
        - Use provider budgets in multi-instance environment, we use Redis to sync spend across all instances

        What this does:
        1. Push all provider spend increments to Redis
        2. Fetch all current provider spend from Redis to update in-memory cache
        """

        try:
            # No need to sync if Redis cache is not initialized
            if self.dual_cache.redis_cache is None:
                return
            async with self._redis_increment_flush_lock:
                await self._flush_increments_then_copy_redis_spend()
        except Exception as e:
            log_redis_failure(verbose_router_logger, logging.ERROR, "Error syncing in-memory cache with Redis", e)

    async def _flush_increments_then_copy_redis_spend(self) -> None:
        redis_cache: Final = self.dual_cache.redis_cache
        if redis_cache is None or not await self._flush_queued_increment_operations(redis_cache):
            return

        cache_keys: Final[list[str]] = []

        if self.provider_budget_config is not None:
            for provider, config in self.provider_budget_config.items():
                if config is None:
                    continue
                cache_keys.append(f"provider_spend:{provider}:{config.budget_duration}")

        if self.deployment_budget_config is not None:
            for model_id, config in self.deployment_budget_config.items():
                if config is None:
                    continue
                cache_keys.append(f"deployment_spend:{model_id}:{config.budget_duration}")

        if self.tag_budget_config is not None:
            for tag, config in self.tag_budget_config.items():
                if config is None:
                    continue
                cache_keys.append(f"tag_spend:{tag}:{config.budget_duration}")

        redis_values: Final = await redis_cache.async_batch_get_cache(key_list=cache_keys)

        if not isinstance(redis_values, dict):
            return
        async with self._get_redis_increment_queue_lock():
            pending_spend_by_key: Final = _sum_increments_by_key(self.redis_increment_operation_queue)
            updated_spend_by_key: Final = tuple(
                (key, float(value) + pending_spend_by_key.get(key, 0.0))
                for key, value in redis_values.items()
                if value is not None
            )
            for key, updated_spend in updated_spend_by_key:
                await self.dual_cache.in_memory_cache.async_set_cache(key=key, value=updated_spend)
                verbose_router_logger.debug("Updated in-memory cache for %s: %s", key, updated_spend)

    def _get_budget_config_for_deployment(
        self,
        model_id: object,
    ) -> GenericBudgetInfo | None:
        if self.deployment_budget_config is None:
            return None
        return self.deployment_budget_config.get(model_id, None)

    def _get_budget_config_for_provider(self, provider: str) -> GenericBudgetInfo | None:
        if self.provider_budget_config is None:
            return None
        return self.provider_budget_config.get(provider, None)

    def _get_budget_config_for_tag(self, tag: str) -> GenericBudgetInfo | None:
        if self.tag_budget_config is None:
            return None
        return self.tag_budget_config.get(tag, None)

    def _get_llm_provider_for_deployment(self, deployment: Mapping[str, object]) -> str | None:
        try:
            deployment_litellm_params: Final = deployment.get("litellm_params") or {}

            if isinstance(deployment_litellm_params, LiteLLM_Params):
                model = deployment_litellm_params.model or ""
                provider_resolution_params: Any = deployment_litellm_params
            elif isinstance(deployment_litellm_params, dict):
                model = deployment_litellm_params.get("model") or ""
                provider_resolution_params = _LiteLLMParamsDictView(deployment_litellm_params)
            else:
                model = ""
                provider_resolution_params = _LiteLLMParamsDictView({})

            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=str(model),
                litellm_params=provider_resolution_params,
            )
        except Exception:
            verbose_router_logger.error("Error getting LLM provider for deployment: %s", deployment)
            return None
        return custom_llm_provider

    def _track_provider_remaining_budget_prometheus(self, provider: str, spend: float, budget_limit: float):
        """
        Optional helper - emit provider remaining budget metric to Prometheus

        This is helpful for debugging and monitoring provider budget limits.
        """

        prometheus_logger: Final = get_prometheus_logger_from_callbacks()
        if prometheus_logger:
            prometheus_logger.track_provider_remaining_budget(
                provider=provider,
                spend=spend,
                budget_limit=budget_limit,
            )

    @with_service_target("router_budgets")
    async def _get_current_provider_spend(self, provider: str) -> float | None:
        """
        GET the current spend for a provider from cache

        used for GET /provider/budgets endpoint in spend_management_endpoints.py

        Args:
            provider (str): The provider to get spend for (e.g., "openai", "anthropic")

        Returns:
            Optional[float]: The current spend for the provider, or None if not found
        """
        budget_config: Final = self._get_budget_config_for_provider(provider)
        if budget_config is None:
            return None

        spend_key: Final = f"provider_spend:{provider}:{budget_config.budget_duration}"

        if self.dual_cache.redis_cache:
            # use Redis as source of truth since that has spend across all instances
            current_spend = await self.dual_cache.redis_cache.async_get_cache(spend_key)
        else:
            # use in-memory cache if Redis is not initialized
            current_spend = await self.dual_cache.async_get_cache(spend_key)
        return float(current_spend) if current_spend is not None else 0.0

    @with_service_target("router_budgets")
    async def _get_current_provider_budget_reset_at(self, provider: str) -> str | None:
        budget_config: Final = self._get_budget_config_for_provider(provider)
        if budget_config is None:
            return None

        spend_key: Final = f"provider_spend:{provider}:{budget_config.budget_duration}"
        if self.dual_cache.redis_cache:
            ttl_seconds = await self.dual_cache.redis_cache.async_get_ttl(spend_key)
        else:
            ttl_seconds = await self.dual_cache.async_get_ttl(spend_key)

        if ttl_seconds is None:
            return None

        return datetime.fromtimestamp(self._clock() + ttl_seconds, tz=timezone.utc).isoformat()

    async def _init_provider_budget_in_cache(self, provider: str, budget_config: GenericBudgetInfo):
        """
        Initialize provider budget in cache by storing the following keys if they don't exist:
        - provider_spend:{provider}:{budget_config.time_period} - stores the current spend
        - provider_budget_start_time:{provider} - stores the start time of the budget window

        """

        spend_key: Final = f"provider_spend:{provider}:{budget_config.budget_duration}"
        start_time_key: Final = f"provider_budget_start_time:{provider}"
        if budget_config.budget_duration is None:
            return
        current_time: Final = self._clock()
        window: Final = await self._open_budget_window(
            spend_key=spend_key,
            start_time_key=start_time_key,
            current_time=current_time,
            budget_duration=budget_config.budget_duration,
        )
        if self.dual_cache.redis_cache is not None:
            await self.dual_cache.redis_cache.async_set_cache(
                spend_key, 0.0, nx=True, ttl=max(1, int(window.closes_at - current_time))
            )

    @staticmethod
    def should_init_router_budget_limiter(
        provider_budget_config: Mapping[str, object] | None,
        model_list: Sequence[Mapping[str, object]] | None = None,
    ):
        """
        Returns `True` if the router budget routing settings are set and RouterBudgetLimiting should be initialized

        Either:
         - provider_budget_config is set
         - budgets are set for deployments in the model_list
         - tag_budget_config is set
        """
        if provider_budget_config is not None:
            return True

        if litellm.tag_budget_config is not None:
            return True

        if model_list is None:
            return False

        for _model in model_list:
            _litellm_params = require_attributes(_model.get("litellm_params", {}), _SupportsGet, "get")
            if _litellm_params.get("max_budget") or _litellm_params.get("budget_duration") is not None:
                return True
        return False

    def _init_provider_budgets(self):
        if self.provider_budget_config is not None:
            # cast elements of provider_budget_config to GenericBudgetInfo
            for provider, config in self.provider_budget_config.items():
                if config is None:
                    raise ValueError(
                        f"No budget config found for provider {provider}, provider_budget_config: {self.provider_budget_config}"
                    )

                if not isinstance(config, GenericBudgetInfo):
                    self.provider_budget_config[provider] = GenericBudgetInfo(
                        budget_limit=config.get("budget_limit"),
                        time_period=config.get("time_period"),
                    )
                asyncio.create_task(
                    self._init_provider_budget_in_cache(
                        provider=provider,
                        budget_config=self.provider_budget_config[provider],
                    )
                )

            verbose_router_logger.debug("Initalized Provider budget config: %s", self.provider_budget_config)

    def reopen_provider_budgets_from_shared_cache(self) -> None:
        """
        Called once Redis is attached to `dual_cache`. A window opened in memory before then would hide the
        one the other workers share, so drop it and read or open the shared one. A provider whose window
        cannot be read yet is tried again before its next charge.
        """
        self._provider_windows_to_reopen = frozenset(
            f"provider_budget_start_time:{provider}" for provider in self.provider_budget_config or ()
        )
        try:
            loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            return
        for start_time_key in self._provider_windows_to_reopen:
            loop.create_task(self._reopen_provider_budget(start_time_key))

    @with_service_target("router_budgets")
    async def _reopen_provider_budget(self, start_time_key: str) -> None:
        redis_cache: Final = self.dual_cache.redis_cache
        if start_time_key not in self._provider_windows_to_reopen or redis_cache is None:
            return
        from redis.exceptions import RedisError

        provider: Final = start_time_key.removeprefix("provider_budget_start_time:")
        try:
            await redis_cache.async_get_cache(start_time_key, raise_on_error=True)
        except (RedisError, RedisCircuitBreakerOpenError, OSError, asyncio.TimeoutError, ValueError, SyntaxError) as e:
            # An unreadable Redis is not an empty one: keep the local window rather than open a new shared one.
            verbose_router_logger.warning("Provider budget window for %s not read from Redis: %s", provider, e)
            return
        budget_config: Final = self._get_budget_config_for_provider(provider)
        if start_time_key not in self._provider_windows_to_reopen or budget_config is None:
            return
        self._provider_windows_to_reopen = self._provider_windows_to_reopen - {start_time_key}
        await self._open_shared_provider_window(provider, budget_config)

    def _open_shared_provider_window(self, provider: str, budget_config: GenericBudgetInfo) -> Awaitable[None]:
        self.dual_cache.in_memory_cache.delete_cache(f"provider_budget_start_time:{provider}")
        self.dual_cache.in_memory_cache.delete_cache(f"provider_spend:{provider}:{budget_config.budget_duration}")
        return self._init_provider_budget_in_cache(provider=provider, budget_config=budget_config)

    def _init_deployment_budgets(
        self,
        model_list: Sequence[Mapping[str, object]] | None = None,
    ):
        if model_list is None:
            return
        for model_id, budget in filter(None, map(_deployment_budget, model_list)):
            if not isinstance(self.deployment_budget_config, MutableMapping):
                self.deployment_budget_config = dict(self.deployment_budget_config or {})
            self.deployment_budget_config[model_id] = budget

        verbose_router_logger.debug("Initialized Deployment Budget Config: %s", self.deployment_budget_config)

    def register_deployment_budget(
        self,
        deployment: Mapping[str, object],
    ) -> None:
        """
        Register or refresh deployment-level budget config for a runtime-added deployment.
        """
        self._init_deployment_budgets(model_list=[deployment])

    def unregister_deployment_budget(self, model_id: str) -> None:
        if not isinstance(self.deployment_budget_config, MutableMapping):
            return
        self.deployment_budget_config.pop(model_id, None)
        if len(self.deployment_budget_config) == 0:
            self.deployment_budget_config = None

    def _init_tag_budgets(self):
        if litellm.tag_budget_config is None:
            return
        from litellm.proxy.proxy_server import CommonProxyErrors, premium_user

        if premium_user is not True:
            raise ValueError(f"Tag budgets are an Enterprise only feature, {CommonProxyErrors.not_premium_user}")

        if self.tag_budget_config is None:
            self.tag_budget_config = {}

        for _tag, _tag_budget_config in litellm.tag_budget_config.items():
            if isinstance(_tag_budget_config, dict):
                _tag_budget_config = BudgetConfig(**_tag_budget_config)
            _generic_budget_config = GenericBudgetInfo(
                time_period=_tag_budget_config.budget_duration,
                budget_limit=_tag_budget_config.max_budget,
            )
            self.tag_budget_config[_tag] = _generic_budget_config

        verbose_router_logger.debug("Initialized Tag Budget Config: %s", self.tag_budget_config)
