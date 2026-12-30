from typing import TYPE_CHECKING, Final, TypeVar

from pydantic import TypeAdapter, ValidationError

from litellm.types.guardrails import SupportedGuardrailIntegrations

from .opami_protect import OpamiProtectGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


_Setting = TypeVar("_Setting")
_ROUTE_TYPE_NAMES: Final = TypeAdapter(tuple[str, ...])
_MODEL_NAME: Final = TypeAdapter(str)
_SWITCH: Final = TypeAdapter(bool)


def _setting(litellm_params: "LitellmParams", name: str, expected: TypeAdapter[_Setting]) -> _Setting | None:
    """A setting of ours. A wrong one is refused by name only, as it may be a secret in the wrong place."""
    raw: Final[object] = getattr(litellm_params, name, None)
    try:
        return None if raw is None or raw == "" else expected.validate_python(raw)
    except ValidationError:
        raise ValueError(f"Opami Protect: the setting `{name}` has the wrong type") from None


def initialize_guardrail(litellm_params: "LitellmParams", guardrail: "Guardrail") -> OpamiProtectGuardrail:
    import litellm

    callback: Final = OpamiProtectGuardrail(
        api_key=litellm_params.api_key,
        api_base=litellm_params.api_base,
        opami_model=_setting(litellm_params, "opami_model", _MODEL_NAME),
        guardrail_name=guardrail["guardrail_name"],
        event_hook=litellm_params.mode,  # pyright: ignore[reportArgumentType]  # the parent validates the names
        default_on=bool(litellm_params.default_on),
        timeout=litellm_params.timeout,
        restore_system_values=_setting(litellm_params, "restore_system_values", _SWITCH) is not False,
        unprotected_route_types=_setting(litellm_params, "unprotected_route_types", _ROUTE_TYPE_NAMES) or (),
    )
    litellm.logging_callback_manager.add_litellm_callback(callback)
    return callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.OPAMI_PROTECT.value: initialize_guardrail,
}


guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.OPAMI_PROTECT.value: OpamiProtectGuardrail,
}
