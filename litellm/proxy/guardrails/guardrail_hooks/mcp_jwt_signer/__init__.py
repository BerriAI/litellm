"""MCP JWT Signer guardrail for zero trust MCP and A2A authentication."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Final, TypeVar

from pydantic import BeforeValidator, FiniteFloat, TypeAdapter, ValidationError
from pydantic_core import PydanticCustomError

from litellm._logging import verbose_proxy_logger
from litellm.proxy.guardrails.guardrail_initializers import configured_event_hooks
from litellm.types.guardrails import GuardrailEventHooks, SupportedGuardrailIntegrations

from .mcp_jwt_signer import (
    A2ASignedResult,
    MCPJWTSigner,
    get_active_mcp_jwt_signers,
    get_all_mcp_jwt_jwks,
    get_all_mcp_jwt_signing_algorithms,
    get_mcp_jwt_signer,
    validate_jwt_header_name,
)

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def _not_a_bool(value: object) -> object:
    if isinstance(value, bool):
        raise PydanticCustomError("bool_is_not_a_number", "a boolean is not a number")
    return value


_SUPPORTED_MODES: Final = frozenset({GuardrailEventHooks.pre_mcp_call.value, GuardrailEventHooks.pre_a2a_call.value})
_STR_ADAPTER: Final = TypeAdapter(str)
_INT_ADAPTER: Final[TypeAdapter[int]] = TypeAdapter(Annotated[int, BeforeValidator(_not_a_bool)])
_SECONDS_ADAPTER: Final[TypeAdapter[float]] = TypeAdapter(Annotated[FiniteFloat, BeforeValidator(_not_a_bool)])
_BOOL_ADAPTER: Final = TypeAdapter(bool)
_STR_OR_STR_LIST_ADAPTER: Final[TypeAdapter[str | tuple[str, ...]]] = TypeAdapter(str | tuple[str, ...])
_CLAIM_MAP_ADAPTER: Final = TypeAdapter(Mapping[str, object])

_T = TypeVar("_T")


def _get_raw_param(litellm_params: "LitellmParams", optional_params: object, key: str) -> object:
    if optional_params is not None:
        nested_value: Final[object] = getattr(optional_params, key, None)
        if nested_value is not None:
            return nested_value
    return getattr(litellm_params, key, None)


def _get_validated_param(
    litellm_params: "LitellmParams", optional_params: object, key: str, adapter: TypeAdapter[_T], expected: str
) -> _T | None:
    value: Final = _get_raw_param(litellm_params, optional_params, key)
    if value is None:
        return None
    try:
        return adapter.validate_python(value)
    except ValidationError as exc:
        raise ValueError(f"MCPJWTSigner: '{key}' must be {expected}") from exc


def _get_optional_str(litellm_params: "LitellmParams", optional_params: object, key: str) -> str | None:
    return _get_validated_param(litellm_params, optional_params, key, _STR_ADAPTER, "a string")


def _get_optional_int(litellm_params: "LitellmParams", optional_params: object, key: str) -> int | None:
    return _get_validated_param(litellm_params, optional_params, key, _INT_ADAPTER, "a whole number")


def _get_optional_seconds(litellm_params: "LitellmParams", optional_params: object, key: str) -> int | None:
    seconds: Final = _get_validated_param(litellm_params, optional_params, key, _SECONDS_ADAPTER, "a number of seconds")
    return None if seconds is None else int(seconds)


def _get_optional_bool(litellm_params: "LitellmParams", optional_params: object, key: str) -> bool:
    return _get_validated_param(litellm_params, optional_params, key, _BOOL_ADAPTER, "true or false") or False


def _get_optional_str_list(
    litellm_params: "LitellmParams", optional_params: object, key: str
) -> list[str] | None:  # mutable-ok: MCPJWTSigner.__init__ accepts list[str] | None for existing params
    validated: Final = _get_validated_param(
        litellm_params, optional_params, key, _STR_OR_STR_LIST_ADAPTER, "a string or a list of strings"
    )
    if validated is None:
        return None
    if validated == "":
        return []
    return [validated] if isinstance(validated, str) else list(validated)


def _get_optional_str_or_str_list(
    litellm_params: "LitellmParams", optional_params: object, key: str
) -> str | tuple[str, ...] | None:
    validated: Final = _get_validated_param(
        litellm_params, optional_params, key, _STR_OR_STR_LIST_ADAPTER, "a string or a list of strings"
    )
    if validated is None:
        return None
    if not validated:
        raise ValueError(f"MCPJWTSigner: '{key}' must not be empty")
    return validated


def _get_optional_claim_map(
    litellm_params: "LitellmParams", optional_params: object, key: str
) -> Mapping[str, object] | None:
    return _get_validated_param(
        litellm_params, optional_params, key, _CLAIM_MAP_ADAPTER, "a mapping of claim names to values"
    )


def _usable_header_name(litellm_params: "LitellmParams", optional_params: object, key: str) -> str | None:
    value: Final = _get_raw_param(litellm_params, optional_params, key)
    if not isinstance(value, str):
        return None
    try:
        return validate_jwt_header_name(value)
    except ValueError:
        return None


def _build_signer(
    litellm_params: "LitellmParams", guardrail_name: str, *, reject_invalid_options: bool
) -> MCPJWTSigner:
    mode: Final = litellm_params.mode
    event_hooks: Final[list[GuardrailEventHooks]] = [  # mutable-ok: CustomGuardrail expects list[GuardrailEventHooks]
        GuardrailEventHooks(hook) for hook in configured_event_hooks(mode)
    ]
    event_hook: Final = (
        GuardrailEventHooks(mode) if isinstance(mode, str) else event_hooks if isinstance(mode, list) else mode
    )
    default_on: Final = bool(litellm_params.default_on)
    optional_params: Final[object] = getattr(litellm_params, "optional_params", None)
    try:
        return MCPJWTSigner(
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            timeout=litellm_params.timeout,
            issuer=_get_optional_str(litellm_params, optional_params, "issuer"),
            audience=_get_optional_str_or_str_list(litellm_params, optional_params, "audience"),
            ttl_seconds=_get_optional_seconds(litellm_params, optional_params, "ttl_seconds"),
            access_token_discovery_uri=_get_optional_str(litellm_params, optional_params, "access_token_discovery_uri"),
            token_introspection_endpoint=_get_optional_str(
                litellm_params, optional_params, "token_introspection_endpoint"
            ),
            verify_issuer=_get_optional_str_or_str_list(litellm_params, optional_params, "verify_issuer"),
            verify_audience=_get_optional_str_or_str_list(litellm_params, optional_params, "verify_audience"),
            end_user_claim_sources=_get_optional_str_list(litellm_params, optional_params, "end_user_claim_sources"),
            add_claims=_get_optional_claim_map(litellm_params, optional_params, "add_claims"),
            set_claims=_get_optional_claim_map(litellm_params, optional_params, "set_claims"),
            remove_claims=_get_optional_str_list(litellm_params, optional_params, "remove_claims"),
            channel_token_audience=_get_optional_str(litellm_params, optional_params, "channel_token_audience"),
            channel_token_ttl=_get_optional_seconds(litellm_params, optional_params, "channel_token_ttl"),
            required_claims=_get_optional_str_list(litellm_params, optional_params, "required_claims"),
            optional_claims=_get_optional_str_list(litellm_params, optional_params, "optional_claims"),
            debug_headers=_get_optional_bool(litellm_params, optional_params, "debug_headers"),
            allowed_scopes=_get_optional_str_list(litellm_params, optional_params, "allowed_scopes"),
            a2a_target_header=_get_optional_str(litellm_params, optional_params, "a2a_target_header"),
            end_user_token_header=_get_optional_str(litellm_params, optional_params, "end_user_token_header"),
            max_act_chain_depth=_get_optional_int(litellm_params, optional_params, "max_act_chain_depth"),
        )
    except ValueError as exc:
        if reject_invalid_options:
            raise
        refusing_signer: Final = MCPJWTSigner(
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            timeout=litellm_params.timeout,
            config_error=str(exc),
            a2a_target_header=_usable_header_name(litellm_params, optional_params, "a2a_target_header"),
            end_user_token_header=_usable_header_name(litellm_params, optional_params, "end_user_token_header"),
        )
        verbose_proxy_logger.error(
            "MCPJWTSigner guardrail '%s' has an invalid configuration and refuses to sign MCP and A2A requests "
            "until it is fixed: %s",
            guardrail_name,
            exc,
        )
        return refusing_signer


def _checked_guardrail_name(litellm_params: "LitellmParams", guardrail: "Guardrail") -> str:
    guardrail_name: Final = guardrail.get("guardrail_name")
    if not guardrail_name:
        raise ValueError("MCPJWTSigner guardrail requires a guardrail_name")

    mode: Final = litellm_params.mode
    hooks: Final = configured_event_hooks(mode)
    if not isinstance(mode, (str, list)) or not hooks or any(hook not in _SUPPORTED_MODES for hook in hooks):
        raise ValueError(
            f"MCPJWTSigner guardrail '{guardrail_name}' has mode={mode!r} but must use "
            "a non-empty subset of {'pre_mcp_call', 'pre_a2a_call'}."
        )
    return guardrail_name


def invalid_options_reason(litellm_params: "LitellmParams", guardrail: "Guardrail") -> str | None:
    try:
        _build_signer(litellm_params, _checked_guardrail_name(litellm_params, guardrail), reject_invalid_options=True)
    except ValueError as exc:
        return str(exc)
    return None


def initialize_guardrail(
    litellm_params: "LitellmParams", guardrail: "Guardrail", *, reject_invalid_options: bool = True
) -> MCPJWTSigner:
    import litellm

    signer: Final = _build_signer(
        litellm_params,
        _checked_guardrail_name(litellm_params, guardrail),
        reject_invalid_options=reject_invalid_options,
    )
    if get_active_mcp_jwt_signers():
        verbose_proxy_logger.warning(
            "MCPJWTSigner: multiple mcp_jwt_signer guardrails active; publishing combined JWKS."
        )
    litellm.logging_callback_manager.add_litellm_callback(signer)
    return signer


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.MCP_JWT_SIGNER.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.MCP_JWT_SIGNER.value: MCPJWTSigner,
}

__all__ = [
    "A2ASignedResult",
    "MCPJWTSigner",
    "get_active_mcp_jwt_signers",
    "get_all_mcp_jwt_jwks",
    "get_all_mcp_jwt_signing_algorithms",
    "get_mcp_jwt_signer",
    "initialize_guardrail",
    "invalid_options_reason",
    "validate_jwt_header_name",
]
