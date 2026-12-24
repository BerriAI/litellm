from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.models.credentials import ModelGroupPerUserCredential
from litellm.proxy.credential_endpoints.user_provider_credentials import is_github_copilot_per_user_credential
from litellm.proxy.management_helpers.model_group_custom_fields import model_group_custom_fields


def _credential_name(deployment: Mapping[str, object]) -> str | None:
    litellm_params: Final = as_str_mapping(deployment.get("litellm_params"))
    name: Final = litellm_params.get("litellm_credential_name") if litellm_params is not None else None
    return name if isinstance(name, str) and name else None


def _per_user_credential_name(deployment: Mapping[str, object]) -> str | None:
    name: Final = _credential_name(deployment)
    if name is None or not is_github_copilot_per_user_credential(CredentialAccessor.find_credential(name)):
        return None
    return name


def model_group_caller_fields(deployments: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    names: Final = tuple(map(_per_user_credential_name, deployments))
    per_user_names: Final = tuple(dict.fromkeys(name for name in names if name is not None))
    return MappingProxyType(
        {
            **model_group_custom_fields(deployments),
            "per_user_credentials": tuple(
                ModelGroupPerUserCredential(credential_name=name, provider="github_copilot") for name in per_user_names
            ),
            "per_user_credential_required": bool(names) and None not in names,
        }
    )
