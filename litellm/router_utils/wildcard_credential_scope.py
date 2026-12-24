import itertools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

from litellm.constants import CREDENTIAL_HEADER_NAMES
from litellm.exceptions import CredentialScopeError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.get_llm_provider_logic import (
    declared_authenticating_provider,
    get_llm_provider,
    inferred_provider,
)
from litellm.types.router import CredentialLiteLLMParams, Deployment
from litellm.types.utils import LlmProviders

_PROVIDERS: Final = frozenset(provider.value for provider in LlmProviders)
_SECRET_WORDS: Final = ("key", "secret", "token", "password", "credential")
_OWN_CREDENTIAL_FIELDS: Final = frozenset(
    (
        "aws_profile_name",
        "aws_role_name",
        "litellm_credential_name",
        *(field for field in CredentialLiteLLMParams.model_fields if any(word in field for word in _SECRET_WORDS)),
    )
)
_HEADER_FIELDS: Final = ("headers", "extra_headers")
_DESTINATION_FIELDS: Final = ("api_base", "base_url")
_NO_REQUEST: Final[Mapping[str, object]] = MappingProxyType({})


def carries_own_credentials(litellm_params: Mapping[str, object]) -> bool:
    header_names: Final = frozenset(
        str(name).lower()
        for name in itertools.chain.from_iterable(
            as_str_mapping(litellm_params.get(field)) or {} for field in _HEADER_FIELDS
        )
    )
    return any(litellm_params.get(field) for field in _OWN_CREDENTIAL_FIELDS) or bool(
        header_names & CREDENTIAL_HEADER_NAMES
    )


def _provider_named_by(name: str) -> str | None:
    prefix, has_prefix, _ = name.partition("/")
    return prefix if has_prefix and prefix in _PROVIDERS else None


def _provider_when_pinned(model: str, provider: str) -> str | None:
    declared: Final = declared_authenticating_provider(model, provider)
    if declared is not None:
        return declared
    try:
        return get_llm_provider(model=model, custom_llm_provider=provider)[1]
    except Exception:  # noqa: BLE001  # get_llm_provider raises for a pair it cannot resolve, which then has no provider
        return None


def _refusal_message(name: str, target: str | None, model: str, provider: str) -> str:
    if target is None:
        return (
            f"The '{name}' model group does not name a provider, so '{model}', which resolves to {provider}, is "
            "refused. An admin can set custom_llm_provider on its deployment to the provider it serves."
        )
    return (
        f"The '{name}' model group sends requests only to {target}, and '{model}' resolves to {provider}. An admin "
        f"can set custom_llm_provider: {target} on its deployment to send every name to {target}."
    )


def _deployment_settings(params: Mapping[str, object]) -> Mapping[str, object]:
    credential_name: Final = params.get("litellm_credential_name")
    if not isinstance(credential_name, str) or not credential_name:
        return params
    return {**CredentialAccessor.get_credential_values(credential_name), **params}


def _provider_of(model: str, provider: object) -> str | None:
    return (
        _provider_when_pinned(model, provider) if isinstance(provider, str) and provider else inferred_provider(model)
    )


def own_credentials_refusal(
    routed: Mapping[str, object],
    configured_by_id: Callable[[str], Deployment | None],
    request: Mapping[str, object] = _NO_REQUEST,
) -> CredentialScopeError | None:
    model_info: Final = as_str_mapping(routed.get("model_info")) or {}
    name: Final = model_info.get("team_public_model_name") or routed.get("model_name")
    model_id: Final = model_info.get("id")
    if not isinstance(name, str) or "*" not in name or not isinstance(model_id, str):
        return None
    configured: Final = configured_by_id(model_id)
    if configured is None or not configured.litellm_params.model.startswith("*"):
        return None
    deployment: Final = _deployment_settings(as_str_mapping(routed.get("litellm_params")) or {})
    if any(deployment.get(field) for field in _DESTINATION_FIELDS):
        return None
    kept: Final = {field: value for field, value in deployment.items() if not request.get(field)}
    if not carries_own_credentials(kept):
        return None
    model: Final = str(deployment.get("model"))
    pinned: Final = deployment.get("custom_llm_provider")
    provider: Final = _provider_of(model, request.get("custom_llm_provider") or pinned)
    if provider is None:
        return None
    target: Final = pinned if isinstance(pinned, str) and pinned else _provider_named_by(name)
    if target is not None and _provider_when_pinned(model, target) == provider:
        return None
    return CredentialScopeError(
        message=_refusal_message(name, target, model, provider),
        model=model,
        llm_provider=provider,
        deployment_id=model_id,
    )
