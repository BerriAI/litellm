"""
Helper functions to get/set num success and num failures per deployment


set_deployment_failures_for_current_minute
set_deployment_successes_for_current_minute

get_deployment_failures_for_current_minute
get_deployment_successes_for_current_minute
"""

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Final

from litellm.constants import ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY
from litellm.router_deprecated import renamed_router_param
from litellm.router_utils.cooldown_cache import CooldownId, ModelCooldownId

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


def _outcome_key(deployment_id: CooldownId, outcome: str) -> str:
    if isinstance(deployment_id, ModelCooldownId):
        identity: Final = [deployment_id.deployment_id, deployment_id.model, "batch-calls"][: 2 + deployment_id.batch]
        encoded: Final = json.dumps(identity, separators=(",", ":"), ensure_ascii=True)
        return f"model-outcome:{encoded}:{outcome}:model"
    return f"{deployment_id}:{outcome}"


def deployment_successes_key(deployment_id: CooldownId) -> str:
    return _outcome_key(deployment_id, "successes")


@renamed_router_param("litellm_router_instance")
def increment_deployment_successes_for_current_minute(
    ctx: "RoutingContext",
    deployment_id: CooldownId,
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
    deployment_id: CooldownId,
):
    """
    In-Memory: Increments the number of failures for the current minute for a deployment_id
    """
    key: Final = _outcome_key(deployment_id, "fails")
    ctx.health().store.increment_cache(
        local_only=True,
        key=key,
        value=1,
        ttl=60,
    )


@renamed_router_param("litellm_router_instance")
def get_deployment_successes_for_current_minute(
    ctx: "RoutingContext",
    deployment_id: CooldownId,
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
    deployment_id: CooldownId,
) -> int:
    """
    Returns the number of fails for the current minute for a deployment_id

    Returns 0 if no value found
    """
    key: Final = _outcome_key(deployment_id, "fails")
    return (
        ctx.health().store.get_cache(
            local_only=True,
            key=key,
        )
        or 0
    )
