"""
Helper functions to get/set num success and num failures per deployment


set_deployment_failures_for_current_minute
set_deployment_successes_for_current_minute

get_deployment_failures_for_current_minute
get_deployment_successes_for_current_minute
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from litellm.constants import ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.router_deprecated import renamed_router_param
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import deployment_tpm_tokens
from litellm.types.utils import FailureLoggedCost

if TYPE_CHECKING:
    from litellm.router_api import RoutingContext

_METADATA_CHANNELS: Final = ("litellm_metadata", "metadata")


def find_deployment_metadata(kwargs: Mapping[str, object]) -> dict[str, object] | None:
    buckets: Final = (kwargs.get(channel) for channel in _METADATA_CHANNELS)
    return next((bucket for bucket in buckets if isinstance(bucket, dict) and "model_info" in bucket), None)


def get_counted_usage_tokens(
    litellm_params: Mapping[str, object], marker: str = ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY
) -> int | None:
    buckets: Final = (litellm_params.get(channel) for channel in _METADATA_CHANNELS)
    counted: Final = next(
        (bucket[marker] for bucket in buckets if isinstance(bucket, dict) and marker in bucket),
        None,
    )
    return counted if isinstance(counted, int) and not isinstance(counted, bool) else None


@dataclass(frozen=True, slots=True)
class BilledDeploymentTokens:
    deployment_id: str
    deployment_name: str
    model_group: str | None
    tokens: int
    tpm_tokens: int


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
        str(deployment_id),
        deployment_name,
        model_group if isinstance(model_group, str) else None,
        tokens,
        deployment_tpm_tokens(kwargs, None, tokens),
    )


def tokens_counted_on_failure(kwargs: Mapping[str, object]) -> int:
    logged: Final = kwargs.get("failure_logged_cost_billed_on_success")
    return logged.total_tokens if isinstance(logged, FailureLoggedCost) else 0


async def count_before_callbacks(
    deployment_metadata: dict[str, object],  # mutable-ok: the success callbacks read the marker off it
    marker: str,
    tokens: int,
    count: Callable[[], Awaitable[object]],
) -> None:
    deployment_metadata[marker] = tokens  # rebind-ok: the success callbacks read the marker off this call's metadata
    try:
        await count()
    except Exception:
        _ = deployment_metadata.pop(marker, None)
        raise


def deployment_successes_key(deployment_id: str) -> str:
    return f"{deployment_id}:successes"


@renamed_router_param("litellm_router_instance")
def increment_deployment_successes_for_current_minute(
    ctx: "RoutingContext",
    deployment_id: str,
) -> str:
    """
    In-Memory: Increments the number of successes for the current minute for a deployment_id
    """
    key: Final = deployment_successes_key(deployment_id)
    ctx.health().store.increment_cache(
        local_only=True,
        key=key,
        value=1,
        ttl=60,
    )
    return key


@renamed_router_param("litellm_router_instance")
def increment_deployment_failures_for_current_minute(
    ctx: "RoutingContext",
    deployment_id: str,
):
    """
    In-Memory: Increments the number of failures for the current minute for a deployment_id
    """
    key: Final = f"{deployment_id}:fails"
    ctx.health().store.increment_cache(
        local_only=True,
        key=key,
        value=1,
        ttl=60,
    )


@renamed_router_param("litellm_router_instance")
def get_deployment_successes_for_current_minute(
    ctx: "RoutingContext",
    deployment_id: str,
) -> int:
    """
    Returns the number of successes for the current minute for a deployment_id

    Returns 0 if no value found
    """
    key: Final = deployment_successes_key(deployment_id)
    return (
        ctx.health().store.get_cache(
            local_only=True,
            key=key,
        )
        or 0
    )


@renamed_router_param("litellm_router_instance")
def get_deployment_failures_for_current_minute(
    ctx: "RoutingContext",
    deployment_id: str,
) -> int:
    """
    Returns the number of fails for the current minute for a deployment_id

    Returns 0 if no value found
    """
    key: Final = f"{deployment_id}:fails"
    return (
        ctx.health().store.get_cache(
            local_only=True,
            key=key,
        )
        or 0
    )
