"""Builds a client for any secret manager LiteLLM supports, without making it the one the whole proxy uses."""

import os
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from typing_extensions import assert_never

from litellm.secret_managers.native_config import environment_names
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

_ENVIRONMENT_NAMES: Final[Mapping[KeyManagementSystem, frozenset[str]]] = MappingProxyType(
    {
        KeyManagementSystem.HASHICORP_VAULT: environment_names(KeyManagementSystem.HASHICORP_VAULT),
        KeyManagementSystem.CYBERARK: environment_names(KeyManagementSystem.CYBERARK),
        KeyManagementSystem.GOOGLE_SECRET_MANAGER: environment_names(KeyManagementSystem.GOOGLE_SECRET_MANAGER)
        | {"GCS_PATH_SERVICE_ACCOUNT"},
        KeyManagementSystem.AZURE_KEY_VAULT: frozenset(("AZURE_KEY_VAULT_URI",)),
        KeyManagementSystem.AWS_KMS: frozenset(("AWS_REGION_NAME",)),
        KeyManagementSystem.ONEPASSWORD_CONNECT: frozenset(("OP_CONNECT_HOST", "OP_CONNECT_TOKEN")),
    }
)


def build_secret_manager(
    system: KeyManagementSystem,
    settings: KeyManagementSettings,
    environment: Mapping[str, str],
    config_file_path: str | None,
) -> object:
    """``environment`` replaces the one of the process. When it is empty, the one of the process is used."""
    unknown: Final = environment.keys() - _ENVIRONMENT_NAMES.get(system, frozenset())
    if unknown:
        raise ValueError(f"{system.value} is not set up with {', '.join(sorted(unknown))}")
    environ: Final = environment or os.environ
    match system:
        case KeyManagementSystem.AWS_SECRET_MANAGER:
            from litellm.secret_managers.aws_secret_manager_v2 import AWSSecretsManagerV2

            return AWSSecretsManagerV2.from_settings(settings)
        case KeyManagementSystem.HASHICORP_VAULT:
            from litellm.secret_managers.hashicorp_secret_manager import HashicorpSecretManager

            return HashicorpSecretManager(environ, make_default=False)
        case KeyManagementSystem.CYBERARK:
            from litellm.secret_managers.cyberark_secret_manager import CyberArkSecretManager

            return CyberArkSecretManager(environ, make_default=False)
        case KeyManagementSystem.GOOGLE_SECRET_MANAGER:
            from litellm.secret_managers.google_secret_manager import GoogleSecretManager

            return GoogleSecretManager(environ=environ, make_default=False)
        case KeyManagementSystem.AZURE_KEY_VAULT:
            from litellm.secret_managers.azure_key_vault import azure_key_vault_client

            return azure_key_vault_client(environ.get("AZURE_KEY_VAULT_URI"))
        case KeyManagementSystem.AWS_KMS:
            from litellm.secret_managers.aws_secret_manager import aws_kms_client

            return aws_kms_client(environ.get("AWS_REGION_NAME"))
        case KeyManagementSystem.GOOGLE_KMS:
            from litellm.secret_managers.google_kms import google_kms_client

            if not settings.google_kms_resource_name:
                raise ValueError("google_kms needs google_kms_resource_name in its key_management_settings")
            return google_kms_client()
        case KeyManagementSystem.CUSTOM:
            from litellm.secret_managers.custom_secret_manager_loader import build_custom_secret_manager

            return build_custom_secret_manager(settings.custom_secret_manager, config_file_path)
        case KeyManagementSystem.ONEPASSWORD_CONNECT:
            from litellm.secret_managers.onepassword_connect import OnePasswordConnect

            return OnePasswordConnect.from_environ(environ)
        case KeyManagementSystem.LOCAL:
            raise ValueError("local is the proxy's own environment, not a secret manager")
    assert_never(system)
