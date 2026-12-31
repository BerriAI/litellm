"""
Callbacks triggered on cooling down deployments
"""

import copy
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import mask_api_base_credentials
from litellm.router_deprecated import renamed_router_param

if TYPE_CHECKING:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.router_api import RoutingContext
    from litellm.types.router import Deployment
else:
    PrometheusLogger = Any


@dataclass(frozen=True, slots=True)
class _DeploymentLabels:
    model_name: str
    model_id: str | None
    api_base: str
    api_provider: str


def _deployment_labels(deployment: "Deployment") -> _DeploymentLabels:
    litellm_params: Final = dict(copy.deepcopy(deployment.litellm_params))
    model_name: Final = deployment.model_name or ""
    return _DeploymentLabels(
        model_name=model_name,
        model_id=deployment.model_info.id,
        api_base=mask_api_base_credentials(
            litellm.get_api_base(model=model_name, optional_params=litellm_params) or ""
        ),
        api_provider=_api_provider(litellm_params.get("model") or "", litellm_params.get("custom_llm_provider")),
    )


def _api_provider(model: str, custom_llm_provider: str | None) -> str:
    try:
        _, provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:
        return ""
    return provider


def wall_seconds() -> float:
    return time.time()


async def cooldown_seconds_left(ctx: "RoutingContext", deployment_id: str, cooldown_time: float) -> float:
    """
    The seconds until the router's stored cooldown of the deployment ends, 0 once the store no longer holds it, or
    ``cooldown_time`` when the store cannot be read.
    """
    try:
        active: Final = await ctx.health().cooldowns.async_get_active_cooldowns([deployment_id], parent_otel_span=None)
    except Exception:  # noqa: BLE001  # an unreadable cooldown keeps the length the event carried
        return cooldown_time
    stored: Final = next((cooldown for active_id, cooldown in active if active_id == deployment_id), None)
    return 0.0 if stored is None else stored["timestamp"] + stored["cooldown_time"] - wall_seconds()


def _serves_cooling_deployments(ctx: "RoutingContext") -> bool:
    """Whether the router sends requests to a group whose deployments all cool down: health-check routing with an
    allowed fails policy."""
    settings: Final = ctx.settings()
    return bool(settings.enable_health_check_routing) and settings.allowed_fails_policy is not None


@renamed_router_param("litellm_router_instance")
async def router_cooldown_event_callback(
    ctx: "RoutingContext",
    deployment_id: str,
    exception_status: str | int,
    cooldown_time: float | None,
):
    """
    Callback triggered when a deployment is put into cooldown by litellm

    - Updates deployment state on Prometheus
    - Increments cooldown metric for deployment on Prometheus
    """
    verbose_logger.debug("In router_cooldown_event_callback - updating prometheus")
    deployment: Final = ctx.registry().deployment(deployment_id)
    if deployment is None:
        verbose_logger.warning(
            "in router_cooldown_event_callback but _deployment is None for deployment_id=%s. Doing nothing",
            deployment_id,
        )
        return
    prometheusLogger: Final[PrometheusLogger | None] = get_prometheus_logger_from_callbacks()
    if prometheusLogger is None:
        return
    labels: Final = _deployment_labels(deployment)
    report: Final = prometheusLogger.set_deployment_complete_outage(
        litellm_model_name=labels.model_name,
        model_id=labels.model_id,
        api_base=labels.api_base,
        api_provider=labels.api_provider,
        served_while_cooling=_serves_cooling_deployments(ctx),
    )
    cooldown_length: Final = ctx.health().cooldowns.default_cooldown_time if cooldown_time is None else cooldown_time
    prometheusLogger.set_deployment_cooldown_time(
        model_id=labels.model_id, cooldown_time=cooldown_length, report=report
    )
    prometheusLogger.increment_deployment_cooled_down(
        litellm_model_name=labels.model_name,
        model_id=str(labels.model_id),
        api_base=labels.api_base,
        api_provider=labels.api_provider,
        exception_status=str(exception_status),
    )
    prometheusLogger.set_deployment_cooldown_time(
        model_id=labels.model_id,
        cooldown_time=await cooldown_seconds_left(ctx, deployment_id, cooldown_length),
        report=report,  # a later cooldown reported while the store was read keeps its own length
    )


def pod_cooldown_event(deployment: "Deployment", exception_status: str | int) -> None:
    prometheus: Final = get_prometheus_logger_from_callbacks()
    if prometheus is None:
        return
    labels: Final = _deployment_labels(deployment)
    prometheus.increment_deployment_pod_cooled_down(
        litellm_model_name=labels.model_name,
        model_id=str(labels.model_id),
        api_base=labels.api_base,
        api_provider=labels.api_provider,
        exception_status=str(exception_status),
    )


def get_prometheus_logger_from_callbacks() -> PrometheusLogger | None:
    """
    Checks if prometheus is a initalized callback, if yes returns it
    """
    from litellm.integrations.prometheus import PrometheusLogger

    if PrometheusLogger is None:
        return None

    for _callback in litellm._async_success_callback:
        if isinstance(_callback, PrometheusLogger):
            return _callback
    for global_callback in litellm.callbacks:
        if isinstance(global_callback, PrometheusLogger):
            return global_callback

    return None


_get_prometheus_logger_from_callbacks = get_prometheus_logger_from_callbacks
