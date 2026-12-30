"""
Utils used for slack alerting
"""

import asyncio
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Final, cast

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.secret_managers.main import get_secret
from litellm.types.integrations.slack_alerting import AlertType

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _Logging

    Logging = _Logging
else:
    Logging = Any


_WEBHOOK_LIST: Final = TypeAdapter(tuple[object, ...])


def _resolved_webhook(alert_type: str, webhook: object) -> str:
    if not isinstance(webhook, str):
        verbose_proxy_logger.error(
            "Ignoring a %s Slack webhook in general_settings.alert_to_webhook_url that is not text", alert_type
        )
        return ""
    if "os.environ/" not in webhook:
        return webhook
    env_value: Final = get_secret(secret_name=webhook)
    if isinstance(env_value, str):
        return env_value
    verbose_proxy_logger.error(
        "Ignoring the %s Slack webhook %s in general_settings.alert_to_webhook_url, which is not set",
        alert_type,
        webhook,
    )
    return ""


def _resolved_webhooks(alert_type: str, webhooks: object) -> list[str] | str:
    if not isinstance(webhooks, list):
        return _resolved_webhook(alert_type, webhooks)
    return [_resolved_webhook(alert_type, webhook) for webhook in _WEBHOOK_LIST.validate_python(webhooks)]


def process_slack_alerting_variables(
    alert_to_webhook_url: Mapping[AlertType, object] | None,
) -> dict[AlertType, list[str] | str] | None:
    if alert_to_webhook_url is None:
        return None
    return {
        alert_type: _resolved_webhooks(alert_type, webhooks) for alert_type, webhooks in alert_to_webhook_url.items()
    }


async def add_langfuse_trace_id_to_alert(
    request_data: dict[str, object] | None = None,
) -> str | None:
    """
    Returns langfuse trace url

    - check:
    -> existing_trace_id
    -> trace_id
    -> litellm_call_id
    """
    from litellm.integrations.langfuse.langfuse import LangFuseLogger, resolve_langfuse_host

    callbacks: Final[list[CustomLogger | Callable[..., object] | str]] = (
        litellm.logging_callback_manager.get_all_callbacks()
    )
    if not any(callback == "langfuse" or isinstance(callback, LangFuseLogger) for callback in callbacks):
        return None

    if request_data is None or request_data.get("litellm_logging_obj", None) is None:
        return None

    litellm_logging_obj: Final = cast(  # cast-ok: logging object crosses the dynamic callback payload boundary
        Logging, request_data["litellm_logging_obj"]
    )
    instance_host: Final = next(
        (callback.langfuse_host for callback in callbacks if isinstance(callback, LangFuseLogger)), None
    )
    host: Final = resolve_langfuse_host(
        litellm_logging_obj.standard_callback_dynamic_params.get("langfuse_host") or instance_host
    )
    for _ in range(3):
        if (trace_id := litellm_logging_obj.get_trace_id(service_name="langfuse")) is not None:
            return f"{host}/trace/{trace_id}"
        await asyncio.sleep(3)  # wait 3s before retrying for trace id

    return None


_add_langfuse_trace_id_to_alert = add_langfuse_trace_id_to_alert
