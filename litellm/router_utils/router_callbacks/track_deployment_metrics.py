"""
Helper functions to get/set num success and num failures per deployment


set_deployment_failures_for_current_minute
set_deployment_successes_for_current_minute

get_deployment_failures_for_current_minute
get_deployment_successes_for_current_minute
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from litellm.constants import ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from litellm.router import Router as _Router

    LitellmRouter = _Router
else:
    LitellmRouter = Any

_METADATA_CHANNELS: Final = ("litellm_metadata", "metadata")
TOKENS_COUNTED_ON_FAILURE: Final = "tokens_counted_on_failure"
_SETTLED_BY_THE_ASYNC_FAILURE_HOOK: Final = frozenset({CallTypes.aimage_generation.value, CallTypes.aimage_edit.value})


def find_deployment_metadata(kwargs: Mapping[str, object]) -> dict[str, object] | None:
    buckets: Final = (kwargs.get(channel) for channel in _METADATA_CHANNELS)
    return next((bucket for bucket in buckets if isinstance(bucket, dict) and "model_info" in bucket), None)


def get_counted_usage_tokens(litellm_params: Mapping[str, object]) -> int | None:
    buckets: Final = (litellm_params.get(channel) for channel in _METADATA_CHANNELS)
    counted: Final = next(
        (
            bucket[ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY]
            for bucket in buckets
            if isinstance(bucket, dict) and ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY in bucket
        ),
        None,
    )
    return counted if isinstance(counted, int) and not isinstance(counted, bool) else None


@dataclass(frozen=True, slots=True)
class BilledDeploymentTokens:
    deployment_id: str
    deployment_name: str
    model_group: str | None
    tokens: int


def billed_deployment_tokens(kwargs: Mapping[str, object]) -> BilledDeploymentTokens | None:
    logged: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
    params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
    routed: Final = ((as_str_mapping(params.get(channel)) or {}).get("deployment") for channel in _METADATA_CHANNELS)
    deployment_name: Final = next((name for name in routed if isinstance(name, str)), None)
    deployment_id: Final = logged.get("model_id")
    model_group: Final = logged.get("model_group")
    tokens: Final = logged.get("total_tokens")
    if not isinstance(tokens, int) or tokens <= 0:
        return None
    if deployment_name is None or not isinstance(deployment_id, (str, int)):
        return None
    return BilledDeploymentTokens(
        str(deployment_id), deployment_name, model_group if isinstance(model_group, str) else None, tokens
    )


def failure_counted_by_the_async_hook(call_details: Mapping[str, object]) -> bool:
    return (
        call_details.get("call_type") in _SETTLED_BY_THE_ASYNC_FAILURE_HOOK
        or call_details.get("has_logged_async_failure") is True
    )


def success_tokens_not_counted_on_failure(call_details: Mapping[str, object], total_tokens: int) -> int:
    counted_on_failure: Final = call_details.get(TOKENS_COUNTED_ON_FAILURE)
    if not isinstance(counted_on_failure, int):
        return total_tokens
    return max(total_tokens - counted_on_failure, 0)


def increment_deployment_successes_for_current_minute(
    litellm_router_instance: LitellmRouter,
    deployment_id: str,
) -> str:
    """
    In-Memory: Increments the number of successes for the current minute for a deployment_id
    """
    key: Final = f"{deployment_id}:successes"
    litellm_router_instance.cache.increment_cache(
        local_only=True,
        key=key,
        value=1,
        ttl=60,
    )
    return key


def increment_deployment_failures_for_current_minute(
    litellm_router_instance: LitellmRouter,
    deployment_id: str,
):
    """
    In-Memory: Increments the number of failures for the current minute for a deployment_id
    """
    key: Final = f"{deployment_id}:fails"
    litellm_router_instance.cache.increment_cache(
        local_only=True,
        key=key,
        value=1,
        ttl=60,
    )


def get_deployment_successes_for_current_minute(
    litellm_router_instance: LitellmRouter,
    deployment_id: str,
) -> int:
    """
    Returns the number of successes for the current minute for a deployment_id

    Returns 0 if no value found
    """
    key: Final = f"{deployment_id}:successes"
    return (
        litellm_router_instance.cache.get_cache(
            local_only=True,
            key=key,
        )
        or 0
    )


def get_deployment_failures_for_current_minute(
    litellm_router_instance: LitellmRouter,
    deployment_id: str,
) -> int:
    """
    Returns the number of fails for the current minute for a deployment_id

    Returns 0 if no value found
    """
    key: Final = f"{deployment_id}:fails"
    return (
        litellm_router_instance.cache.get_cache(
            local_only=True,
            key=key,
        )
        or 0
    )
