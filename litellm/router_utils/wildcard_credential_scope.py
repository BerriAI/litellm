import itertools
from collections.abc import Callable, Mapping
from typing import Final

from litellm.constants import CREDENTIAL_HEADER_NAMES
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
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
_DESTINATION_FIELDS: Final = ("custom_llm_provider", "api_base", "base_url")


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
            f"The '{name}' deployment has its own credentials and a model starting with '*', which does not say "
            f"which provider they belong to, so they are not sent to {provider} for '{model}'. Set "
            "custom_llm_provider on the deployment, or start its model_name with the provider, like 'openai/*'."
        )
    return (
        f"The '{name}' deployment sends its own credentials only to {target}, and '{model}' resolves to "
        f"{provider}. Request one of its {target} models, or set custom_llm_provider on the deployment."
    )


def own_credentials_refusal(
    routed: Mapping[str, object], configured_by_id: Callable[[str], Deployment | None]
) -> BadRequestError | None:
    model_info: Final = as_str_mapping(routed.get("model_info")) or {}
    name: Final = model_info.get("team_public_model_name") or routed.get("model_name")
    model_id: Final = model_info.get("id")
    if not isinstance(name, str) or "*" not in name or not isinstance(model_id, str):
        return None
    configured: Final = configured_by_id(model_id)
    if configured is None or not configured.litellm_params.model.startswith("*"):
        return None
    params: Final = as_str_mapping(routed.get("litellm_params")) or {}
    if any(params.get(field) for field in _DESTINATION_FIELDS) or not carries_own_credentials(params):
        return None
    model: Final = str(params.get("model"))
    provider: Final = inferred_provider(model)
    if provider is None:
        return None
    target: Final = _provider_named_by(name)
    if target is not None and _provider_when_pinned(model, target) == provider:
        return None
    return BadRequestError(message=_refusal_message(name, target, model, provider), model=model, llm_provider=provider)
