from typing import TYPE_CHECKING, Final, Literal

from pydantic import TypeAdapter, ValidationError, field_validator

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.types.guardrails import SupportedGuardrailIntegrations
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.guardrails.guardrail_hooks.straiker import StraikerStreamMode

from .straiker import StraikerGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


class _V3Routing(LiteLLMBaseModel):
    api_version: Literal["v1", "v3"] | None = None
    agent_ref: str | None = None
    client: str | None = None
    format_hint: Literal["anthropic.messages", "openai.chat"] | None = None

    @field_validator("api_version", mode="before")
    @classmethod
    def _unknown_api_version_is_unset(cls, value: object) -> object:
        if value is None or value in ("v1", "v3"):
            return value
        verbose_proxy_logger.warning(
            "Straiker guardrail: ignoring api_version %r, expected 'v1', 'v3' or unset; "
            "the route follows the api_key prefix",
            value,
        )
        return None


_STREAM_MODE: Final[TypeAdapter[StraikerStreamMode]] = TypeAdapter(StraikerStreamMode)
_HOLD_TOOL_CALLS: Final[TypeAdapter[bool | None]] = TypeAdapter(bool | None)

_OPTIONAL_INIT_FIELDS: Final = (
    "timeout",
    "max_retries",
    "initial_backoff",
    "max_backoff",
    "unreachable_fallback",
    "fail_on_error",
    "max_payload_bytes",
    "custom_headers",
    "metadata",
    "verbose",
)


def _hold_tool_calls(value: object) -> bool | None:
    """An unreadable value keeps the hold. Raising here would start the proxy without this guardrail."""
    try:
        return _HOLD_TOOL_CALLS.validate_python(value)
    except ValidationError:
        verbose_proxy_logger.warning(
            "Straiker guardrail: ignoring hold_tool_calls %r, expected true or false; tool calls are held", value
        )
        return None


def _get_config_value(litellm_params: "LitellmParams", optional_params: object, attribute_name: str) -> object:
    if optional_params is not None:
        if isinstance(optional_params, dict):
            value = optional_params.get(attribute_name)
        else:
            value = getattr(optional_params, attribute_name, None)
        if value is not None:
            return value
    return getattr(litellm_params, attribute_name, None)


def initialize_guardrail(
    litellm_params: "LitellmParams", guardrail: "Guardrail", loaded_from: Literal["db", "config"] | None = None
):
    optional_params: Final = getattr(litellm_params, "optional_params", None)
    api_key: Final = litellm_params.api_key
    if not api_key:
        raise ValueError("api_key is required for straiker")

    api_base: Final = litellm_params.api_base or "https://api.prod.straiker.ai"
    default_app: Final = getattr(litellm_params, "default_app", None) or getattr(litellm_params, "source", None)
    source: Final = default_app if isinstance(default_app, str) and default_app else "LiteLLM Gateway"
    kwargs: Final[dict[str, object]] = {
        field: value
        for field in _OPTIONAL_INIT_FIELDS
        for value in [_get_config_value(litellm_params, optional_params, field)]
        if value is not None
    }
    routing: Final = _V3Routing.model_validate(
        {
            field: _get_config_value(litellm_params, optional_params, field)
            for field in ("api_version", "agent_ref", "client", "format_hint")
        }
    )
    guardrail_name: Final = guardrail.get("guardrail_name", "straiker")
    pools_blocked_turns: Final = loaded_from == "config"
    _callback: Final = StraikerGuardrail(
        api_key=api_key,
        api_base=api_base if isinstance(api_base, str) else "https://api.prod.straiker.ai",
        source=source,
        guardrail_name=guardrail_name,
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
        api_version=routing.api_version,
        agent_ref=routing.agent_ref,
        client=routing.client,
        format_hint=routing.format_hint,
        stream_mode=_STREAM_MODE.validate_python(
            _get_config_value(litellm_params, optional_params, "stream_mode") or "buffered"
        ),
        hold_tool_calls=_hold_tool_calls(_get_config_value(litellm_params, optional_params, "hold_tool_calls")),
        blocked_turns=StraikerGuardrail.pooled_blocked_turns(litellm.callbacks, guardrail_name, litellm_params.mode)
        if pools_blocked_turns
        else None,
        pools_blocked_turns=pools_blocked_turns,
        **kwargs,
    )

    litellm.logging_callback_manager.add_litellm_callback(_callback)
    return _callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.STRAIKER.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.STRAIKER.value: StraikerGuardrail,
}
