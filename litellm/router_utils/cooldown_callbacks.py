"""
Callbacks triggered on cooling down deployments
"""

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import litellm
from litellm._logging import verbose_logger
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
        api_base=litellm.get_api_base(model=model_name, optional_params=litellm_params) or "",
        api_provider=_api_provider(litellm_params.get("model") or "", litellm_params.get("custom_llm_provider")),
    )


def _api_provider(model: str, custom_llm_provider: str | None) -> str:
    try:
        _, provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:
        return ""
    return provider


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
    prometheusLogger.set_deployment_complete_outage(
        litellm_model_name=labels.model_name,
        model_id=labels.model_id,
        api_base=labels.api_base,
        api_provider=labels.api_provider,
    )
    prometheusLogger.increment_deployment_cooled_down(
        litellm_model_name=labels.model_name,
        model_id=str(labels.model_id),
        api_base=labels.api_base,
        api_provider=labels.api_provider,
        exception_status=str(exception_status),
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
