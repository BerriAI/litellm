"""
Per-Session Budget Limiter for LiteLLM Proxy.

Enforces a dollar-amount cap per session (identified by `session_id` /
`x-litellm-trace-id`). After each successful LLM call the response cost is
accumulated against the session. When the accumulated spend exceeds
`max_budget_per_session` (configured in agent litellm_params), subsequent
requests for that session receive a 429.

Note: trace-id enforcement (require_trace_id_on_calls_by_agent) is handled
separately in auth_checks.py at the agent level, not in this hook.

Works across multiple proxy instances via DualCache (in-memory + Redis).
Follows the same pattern as max_iterations_limiter.py.
"""

import logging
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from pydantic import ConfigDict, TypeAdapter

from litellm import DualCache
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_cache import log_redis_failure
from litellm.exceptions import RateLimitType
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import (
    ChargeOnceJob,
    charged_poll_cost,
    defers_batch_cost,
    job_charged_once_marker_key,
    job_to_charge_once,
)
from litellm.litellm_core_utils.core_helpers import finite_cost
from litellm.llms.gemini.empty_image_response import is_answer_without_an_image
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.hooks.rate_limiter_utils import resolve_llm_provider_for_rate_limit
from litellm.router_strategy.budget_limiter import cost_left_after_failed_attempts

if TYPE_CHECKING:
    from litellm.proxy.utils import InternalUsageCache as _InternalUsageCache

    InternalUsageCache = _InternalUsageCache
else:
    InternalUsageCache = Any


_CACHE_AMOUNT_ADAPTER: Final[TypeAdapter[str | bytes | int | float]] = TypeAdapter(
    str | bytes | int | float, config=ConfigDict(strict=True, hide_input_in_errors=True)
)
_OPTIONAL_CACHE_AMOUNT_ADAPTER: Final[TypeAdapter[str | bytes | int | float | None]] = TypeAdapter(
    str | bytes | int | float | None, config=ConfigDict(strict=True, hide_input_in_errors=True)
)
_CALLBACK_FIELDS: Final = TypeAdapter(dict[str, object])


# Redis Lua script for atomic float increment with TTL.
# INCRBYFLOAT returns the new value as a string.
# Only sets EXPIRE on first call (when prior value was nil).
MAX_BUDGET_SESSION_INCREMENT_SCRIPT: Final = """
local key = KEYS[1]
local amount = ARGV[1]
local ttl = tonumber(ARGV[2])

local existed = redis.call('EXISTS', key)
local new_val = redis.call('INCRBYFLOAT', key, amount)
if existed == 0 then
    redis.call('EXPIRE', key, ttl)
end

return new_val
"""

MAX_BUDGET_SESSION_CHARGE_JOB_ONCE_SCRIPT: Final = """
local spend_key = KEYS[1]
local marker_key = KEYS[2]
local ttl = tonumber(ARGV[3])

local polls = redis.call('INCR', marker_key)
redis.call('EXPIRE', marker_key, ttl)
local amount = ARGV[2]
if polls == 1 then
    amount = ARGV[1]
end
if tonumber(amount) <= 0 then
    return '0'
end

local existed = redis.call('EXISTS', spend_key)
redis.call('INCRBYFLOAT', spend_key, amount)
if existed == 0 then
    redis.call('EXPIRE', spend_key, ttl)
end

return amount
"""

# Default TTL for session budget counters (1 hour)
DEFAULT_MAX_BUDGET_PER_SESSION_TTL: Final = 3600


class _PROXY_MaxBudgetPerSessionHandler(CustomLogger):
    """
    Pre-call hook that enforces max_budget_per_session.

    Configuration (set in agent litellm_params):
        - max_budget_per_session: dollar cap per session_id

    Cache key pattern:
        {session_budget:<session_id>}:spend
    """

    def __init__(self, internal_usage_cache: InternalUsageCache):
        self.internal_usage_cache = internal_usage_cache
        self.ttl = int(
            os.getenv(
                "LITELLM_MAX_BUDGET_PER_SESSION_TTL",
                DEFAULT_MAX_BUDGET_PER_SESSION_TTL,
            )
        )

        redis_cache: Final = self.internal_usage_cache.dual_cache.redis_cache
        self.increment_script = (
            redis_cache.async_register_script(MAX_BUDGET_SESSION_INCREMENT_SCRIPT) if redis_cache is not None else None
        )
        self.charge_job_once_script = (
            redis_cache.async_register_script(MAX_BUDGET_SESSION_CHARGE_JOB_ONCE_SCRIPT)
            if redis_cache is not None
            else None
        )

    @with_service_target("session_budgets")
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: str,
    ) -> Exception | str | dict[str, object] | None:
        """
        Before each LLM call, check if max_budget_per_session is set and
        whether accumulated spend exceeds the budget (429 if so).
        """
        max_budget = self._get_max_budget_per_session(user_api_key_dict)

        session_id: Final = self._get_session_id(data)

        if max_budget is None or session_id is None:
            return None

        max_budget = float(max_budget)
        cache_key: Final = self._make_cache_key(session_id)
        current_spend: Final = await self._get_current_spend(cache_key)

        verbose_proxy_logger.debug(
            "MaxBudgetPerSessionHandler: session_id=%s, spend=%.4f, max=%.2f",
            session_id,
            current_spend,
            max_budget,
        )

        if current_spend >= max_budget:
            resolved_model, llm_provider = resolve_llm_provider_for_rate_limit(data.get("model") if data else None)
            raise ProxyRateLimitError(
                detail=(
                    f"Session budget exceeded for session {session_id}. "
                    f"Current spend: ${current_spend:.4f}, "
                    f"max_budget_per_session: ${max_budget:.2f}."
                ),
                rate_limit_type=RateLimitType.BUDGET,
                model=resolved_model,
                llm_provider=llm_provider,
            )

        return None

    @with_service_target("session_budgets")
    async def async_log_success_event(self, kwargs, response_obj: object, start_time: object, end_time: object) -> None:
        """
        After a successful LLM call, increment the session spend by the response cost.
        """
        try:
            session_id, agent_id = self._extract_session_and_agent_id(kwargs.get("litellm_params"))
            if session_id is None or agent_id is None:
                return

            from litellm.proxy.agent_endpoints.agent_registry import (
                global_agent_registry,
            )

            agent: Final = global_agent_registry.get_agent_by_id(agent_id=str(agent_id))
            if agent is None:
                return

            agent_litellm_params: Final = agent.litellm_params or {}
            max_budget: Final = agent_litellm_params.get("max_budget_per_session")
            if max_budget is None:
                return

            callback_fields: Final = _CALLBACK_FIELDS.validate_python(kwargs)
            response_cost: Final = cost_left_after_failed_attempts(
                callback_fields, finite_cost(charged_poll_cost(callback_fields)) or 0.0
            )
            if response_cost <= 0:
                return

            if defers_batch_cost(callback_fields, response_obj):
                return

            cache_key: Final = self._make_cache_key(str(session_id))
            job: Final = job_to_charge_once(callback_fields, response_obj, response_cost)
            if job is None:
                await self._increment_spend(cache_key, response_cost)
            else:
                await self._charge_job_once(cache_key, job, response_cost)

            verbose_proxy_logger.debug(
                "MaxBudgetPerSessionHandler: charged session %s for a call that cost %.6f",
                session_id,
                response_cost,
            )
        except Exception as e:
            verbose_proxy_logger.warning(
                "MaxBudgetPerSessionHandler: error in async_log_success_event: %s",
                str(e),
            )

    def logs_failed_attempt(self, exception: BaseException) -> bool:
        return is_answer_without_an_image(exception)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        await self.async_log_success_event(kwargs, response_obj, start_time, end_time)  # pyright: ignore[reportUnknownMemberType]  # the success hook keeps CustomLogger's unannotated signature

    def _extract_session_and_agent_id(self, litellm_params: object) -> tuple[str | None, str | None]:
        """Extract session_id and agent_id from litellm_metadata first, falling back to metadata."""
        if not isinstance(litellm_params, Mapping):
            return None, None

        raw_litellm_metadata = litellm_params.get("litellm_metadata")
        raw_metadata = litellm_params.get("metadata")
        litellm_metadata = raw_litellm_metadata if isinstance(raw_litellm_metadata, Mapping) else {}
        metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}

        session_id = litellm_metadata.get("session_id")
        if session_id is None:
            session_id = metadata.get("session_id")

        agent_id = (
            litellm_metadata.get("actor_agent_id")
            or litellm_metadata.get("agent_id")
            or metadata.get("actor_agent_id")
            or metadata.get("agent_id")
        )
        return (
            str(session_id) if session_id is not None else None,
            str(agent_id) if agent_id is not None else None,
        )

    def _get_session_id(self, data: dict) -> str | None:
        """Extract session_id from request metadata."""
        metadata: Final = data.get("metadata") or {}
        session_id = metadata.get("session_id")
        if session_id is not None:
            return str(session_id)

        litellm_metadata: Final = data.get("litellm_metadata") or {}
        session_id = litellm_metadata.get("session_id")
        if session_id is not None:
            return str(session_id)

        return None

    def _get_max_budget_per_session(self, user_api_key_dict: UserAPIKeyAuth) -> float | None:
        """Extract max_budget_per_session from agent litellm_params."""
        agent_id: Final = user_api_key_dict.agent_id
        if agent_id is None:
            return None

        from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

        agent: Final = global_agent_registry.get_agent_by_id(agent_id=agent_id)
        if agent is None:
            return None

        litellm_params: Final = agent.litellm_params or {}
        max_budget: Final = litellm_params.get("max_budget_per_session")
        if max_budget is not None:
            return float(max_budget)
        return None

    def _make_cache_key(self, session_id: str) -> str:
        return f"{{session_budget:{session_id}}}:spend"

    async def _charge_job_once(self, cache_key: str, job: ChargeOnceJob, response_cost: float) -> None:
        marker_key: Final = job_charged_once_marker_key(spend_key=cache_key, job=job)
        if self.charge_job_once_script is not None:
            try:
                await self.charge_job_once_script(
                    keys=[cache_key, marker_key],
                    args=[str(response_cost), str(job.repeat_poll_cost), self.ttl],
                )
            except Exception as e:
                log_redis_failure(
                    verbose_proxy_logger,
                    logging.WARNING,
                    "MaxBudgetPerSessionHandler: Redis job charge failed, falling back to in-memory",
                    e,
                )
            else:
                return

        polls: Final = await self.internal_usage_cache.dual_cache.in_memory_cache.async_increment(
            key=marker_key, value=1, ttl=self.ttl
        )
        charge: Final = response_cost if polls == 1 else job.repeat_poll_cost
        if charge > 0:
            await self._in_memory_increment_spend(cache_key, charge)

    @with_service_target("session_budgets")
    async def _get_current_spend(self, cache_key: str) -> float:
        """Read current accumulated spend for a session."""
        if self.internal_usage_cache.dual_cache.redis_cache is not None:
            try:
                redis_result: Final[str | bytes | int | float | None] = _OPTIONAL_CACHE_AMOUNT_ADAPTER.validate_python(
                    await self.internal_usage_cache.dual_cache.redis_cache.async_get_cache(key=cache_key)
                )
                if redis_result is not None:
                    return float(redis_result)
                return 0.0
            except Exception as e:
                log_redis_failure(
                    verbose_proxy_logger,
                    logging.WARNING,
                    "MaxBudgetPerSessionHandler: Redis GET failed, falling back to in-memory",
                    e,
                )

        cache_result: Final[str | bytes | int | float | None] = _OPTIONAL_CACHE_AMOUNT_ADAPTER.validate_python(
            await self.internal_usage_cache.async_get_cache(
                key=cache_key,
                litellm_parent_otel_span=None,
                local_only=True,
            )
        )
        if cache_result is not None:
            return float(cache_result)
        return 0.0

    async def _increment_spend(self, cache_key: str, amount: float) -> float:
        """Atomically increment the session spend and return the new value."""
        if self.increment_script is not None:
            try:
                script_result: Final[str | bytes | int | float] = _CACHE_AMOUNT_ADAPTER.validate_python(
                    await self.increment_script(
                        keys=[cache_key],
                        args=[str(amount), self.ttl],
                    )
                )
                return float(script_result)
            except Exception as e:
                log_redis_failure(
                    verbose_proxy_logger,
                    logging.WARNING,
                    "MaxBudgetPerSessionHandler: Redis INCRBYFLOAT failed, falling back to in-memory",
                    e,
                )

        return await self._in_memory_increment_spend(cache_key, amount)

    async def _in_memory_increment_spend(self, cache_key: str, amount: float) -> float:
        current: Final[str | bytes | int | float | None] = _OPTIONAL_CACHE_AMOUNT_ADAPTER.validate_python(
            await self.internal_usage_cache.async_get_cache(
                key=cache_key,
                litellm_parent_otel_span=None,
                local_only=True,
            )
        )
        current_spend: Final = float(current) if current is not None else 0.0
        new_value: Final = current_spend + amount
        await self.internal_usage_cache.async_set_cache(
            key=cache_key,
            value=new_value,
            ttl=self.ttl,
            litellm_parent_otel_span=None,
            local_only=True,
        )
        return new_value


PROXY_MaxBudgetPerSessionHandler: Final = _PROXY_MaxBudgetPerSessionHandler
