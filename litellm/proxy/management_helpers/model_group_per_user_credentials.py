from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.models.credentials import ModelGroupPerUserCredential
from litellm.proxy.credential_endpoints.user_provider_credentials import per_user_connection_provider
from litellm.proxy.management_helpers.model_group_custom_fields import model_group_custom_fields

_LITELLM_PARAMS: Final = TypeAdapter(Mapping[str, object])


def _credential_name(deployment: Mapping[str, object]) -> str | None:
    litellm_params: Final = deployment.get("litellm_params")
    if not isinstance(litellm_params, Mapping):
        return None
    name: Final = _LITELLM_PARAMS.validate_python(litellm_params).get("litellm_credential_name")
    return name if isinstance(name, str) and name else None


def _credential_names(deployments: Sequence[Mapping[str, object]]) -> Iterator[str]:
    return (name for name in map(_credential_name, deployments) if name is not None)


def _per_user_credential(credential_name: str) -> ModelGroupPerUserCredential | None:
    provider: Final = per_user_connection_provider(CredentialAccessor.find_credential(credential_name))
    return None if provider is None else ModelGroupPerUserCredential(credential_name=credential_name, provider=provider)


def model_group_per_user_credentials(
    deployments: Sequence[Mapping[str, object]],
) -> tuple[ModelGroupPerUserCredential, ...]:
    candidates: Final = (_per_user_credential(name) for name in dict.fromkeys(_credential_names(deployments)))
    return tuple(credential for credential in candidates if credential is not None)


def model_group_caller_fields(deployments: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return MappingProxyType(
        {
            **model_group_custom_fields(deployments),
            "per_user_credentials": model_group_per_user_credentials(deployments),
        }
    )
