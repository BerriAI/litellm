"""
Secret Manager Handler

Handles retrieving secrets from different secret management systems.
"""

import asyncio
import base64
import os
import threading
import weakref
from collections.abc import Mapping
from typing import Final, Protocol

import litellm
from litellm._logging import print_verbose
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

_VAULT_CYBERARK_WORKER_LOCK: Final = threading.Lock()
_GOOGLE_SECRET_MANAGER_WORKER_LOCK: Final = threading.Lock()
_LOOP_SYNC_LOCKS: Final[weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)
_LOOP_GOOGLE_SECRET_MANAGER_LOCKS: Final[weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)


def _get_loop_sync_lock(key_manager: str) -> asyncio.Lock:
    locks: Final = (
        _LOOP_GOOGLE_SECRET_MANAGER_LOCKS
        if key_manager == KeyManagementSystem.GOOGLE_SECRET_MANAGER.value
        else _LOOP_SYNC_LOCKS
    )
    loop: Final = asyncio.get_running_loop()
    existing: Final = locks.get(loop)
    if existing is not None:
        return existing
    lock: Final = asyncio.Lock()
    locks[loop] = lock
    return lock


class _AzureKeyVaultSecret(Protocol):
    @property
    def value(self) -> str | None: ...


class _AzureKeyVaultClient(Protocol):
    def get_secret(self, name: str) -> _AzureKeyVaultSecret: ...


class _GoogleKmsDecryptResponse(Protocol):
    @property
    def plaintext(self) -> bytes: ...


class _GoogleKmsClient(Protocol):
    def decrypt(self, request: Mapping[str, object]) -> _GoogleKmsDecryptResponse: ...


class _AwsKmsClient(Protocol):
    def decrypt(self, CiphertextBlob: bytes) -> Mapping[str, bytes]: ...


class _GoogleSecretManagerClient(Protocol):
    def get_secret_from_google_secret_manager(self, secret_name: str) -> str | None: ...


class _SyncSecretReader(Protocol):
    def sync_read_secret(self, secret_name: str) -> str | None: ...


class _AsyncOptionalParamsSecretReader(Protocol):
    async def async_read_secret(
        self, secret_name: str, optional_params: Mapping[str, object] | None = None
    ) -> str | None: ...


class _InfisicalSecret(Protocol):
    @property
    def secret_value(self) -> str | None: ...


class _InfisicalClient(Protocol):
    def get_secret(self, secret_name: str) -> _InfisicalSecret: ...


def resolve_secret_manager_type(client: object, key_manager: str) -> str:
    if (
        key_manager == KeyManagementSystem.AZURE_KEY_VAULT.value
        or type(client).__module__ + "." + type(client).__name__ == "azure.keyvault.secrets._client.SecretClient"
    ):
        return KeyManagementSystem.AZURE_KEY_VAULT.value
    if client.__class__.__name__ == "KeyManagementServiceClient":
        return KeyManagementSystem.GOOGLE_KMS.value
    return key_manager


def _is_base64(s: str) -> bool:
    """Check if a string is valid base64."""
    import binascii

    try:
        return base64.b64encode(base64.b64decode(s)).decode() == s
    except binascii.Error:
        return False


def get_secret_from_manager(
    client: object,
    key_manager: str,
    secret_name: str,
    key_management_settings: KeyManagementSettings | None = None,
) -> str | None:
    """
    Get a secret from the configured secret manager.

    Args:
        client: The secret manager client instance
        key_manager: The type of key manager (e.g., "azure_key_vault", "google_kms", etc.)
        secret_name: The name/path of the secret to retrieve
        key_management_settings: Optional settings for the key management system

    Returns:
        The secret value as a string, or None if not found

    Raises:
        ValueError: If the secret cannot be retrieved or required parameters are missing
        Exception: For other errors during secret retrieval
    """
    secret = None
    manager_type: Final = resolve_secret_manager_type(client, key_manager)

    if manager_type == KeyManagementSystem.AZURE_KEY_VAULT.value:
        azure_client: Final = require_attributes(client, _AzureKeyVaultClient, "get_secret")
        vault_name: Final = "MICROSOFT-CLIENT-SECRET" if secret_name == "MICROSOFT_CLIENT_SECRET" else secret_name
        secret = azure_client.get_secret(vault_name).value

    elif manager_type == KeyManagementSystem.GOOGLE_KMS.value:
        encrypted_secret: Final = os.getenv(secret_name)
        if encrypted_secret is None:
            raise ValueError("Google KMS requires the encrypted secret to be in the environment!")
        b64_flag: Final = _is_base64(encrypted_secret)
        if b64_flag is True:  # if passed in as encoded b64 string
            ciphertext: Final = base64.b64decode(encrypted_secret)
        else:
            raise ValueError(
                "Google KMS requires the encrypted secret to be encoded in base64"
            )  # fix for this vulnerability https://huntr.com/bounties/ae623c2f-b64b-4245-9ed4-f13a0a5824ce
        google_kms_client: Final = require_attributes(client, _GoogleKmsClient, "decrypt")
        google_kms_response: Final = google_kms_client.decrypt(
            request={
                "name": litellm._google_kms_resource_name,
                "ciphertext": ciphertext,
            }
        )
        secret = google_kms_response.plaintext.decode("utf-8")  # assumes the original value was encoded with utf-8

    elif manager_type == KeyManagementSystem.AWS_KMS.value:
        """
        Only check the tokens which start with 'aws_kms/'. This prevents latency impact caused by checking all keys.
        """
        encrypted_value: Final = os.getenv(secret_name, None)
        if encrypted_value is None:
            raise Exception(f"AWS KMS - Encrypted Value of Key={secret_name} is None")
        # Decode the base64 encoded ciphertext
        ciphertext_blob: Final = base64.b64decode(encrypted_value)

        # Perform the decryption
        aws_kms_client: Final = require_attributes(client, _AwsKmsClient, "decrypt")
        aws_kms_response: Final = aws_kms_client.decrypt(CiphertextBlob=ciphertext_blob)

        # Extract and decode the plaintext
        plaintext: Final = aws_kms_response["Plaintext"]
        secret = plaintext.decode("utf-8")
        if isinstance(secret, str):
            secret = secret.strip()

    elif manager_type == KeyManagementSystem.AWS_SECRET_MANAGER.value:
        from litellm.secret_managers.aws_secret_manager_v2 import (
            AWSSecretsManagerV2,
        )

        if isinstance(client, AWSSecretsManagerV2):
            primary_secret_name = None
            if key_management_settings is not None:
                primary_secret_name = key_management_settings.primary_secret_name

            secret = client.sync_read_secret(
                secret_name=secret_name,
                primary_secret_name=primary_secret_name,
            )
            print_verbose(f"get_secret_value_response: [set={secret is not None}]")

    elif manager_type == KeyManagementSystem.GOOGLE_SECRET_MANAGER.value:
        try:
            google_secret_manager_client: Final = require_attributes(
                client, _GoogleSecretManagerClient, "get_secret_from_google_secret_manager"
            )
            secret = google_secret_manager_client.get_secret_from_google_secret_manager(secret_name)
            print_verbose(f"secret from google secret manager: [set={secret is not None}]")
            if secret is None:
                raise ValueError(f"No secret found in Google Secret Manager for {secret_name}")
        except Exception as e:
            print_verbose(f"An error occurred - {e}")
            raise e

    elif manager_type == KeyManagementSystem.HASHICORP_VAULT.value:
        try:
            hashicorp_client: Final = require_attributes(client, _SyncSecretReader, "sync_read_secret")
            secret = hashicorp_client.sync_read_secret(secret_name=secret_name)
            if secret is None:
                raise ValueError(f"No secret found in Hashicorp Secret Manager for {secret_name}")
        except Exception as e:
            print_verbose(f"An error occurred - {e}")
            raise e

    elif manager_type == KeyManagementSystem.CYBERARK.value:
        try:
            cyberark_client: Final = require_attributes(client, _SyncSecretReader, "sync_read_secret")
            secret = cyberark_client.sync_read_secret(secret_name=secret_name)
            if secret is None:
                raise ValueError(f"No secret found in CyberArk Secret Manager for {secret_name}")
        except Exception as e:
            print_verbose(f"An error occurred - {e}")
            raise e

    elif manager_type == KeyManagementSystem.CUSTOM.value:
        # Check if client is a CustomSecretManager instance
        from litellm.integrations.custom_secret_manager import CustomSecretManager

        if isinstance(client, CustomSecretManager):
            secret = client.sync_read_secret(
                secret_name=secret_name,
                optional_params=(key_management_settings.model_dump() if key_management_settings else None),
            )
            if secret is None:
                raise ValueError(f"No secret found in Custom Secret Manager for {secret_name}")
        else:
            raise ValueError(
                f"Custom secret manager client must be an instance of CustomSecretManager, got {type(client).__name__}"
            )

    elif manager_type == KeyManagementSystem.LOCAL.value:
        secret = os.getenv(secret_name)

    else:  # assume the default is infisicial client
        infisical_client: Final = require_attributes(client, _InfisicalClient, "get_secret")
        secret = infisical_client.get_secret(secret_name).secret_value

    return secret


def _read_secret_in_worker(
    client: object,
    key_manager: str,
    secret_name: str,
    key_management_settings: KeyManagementSettings | None,
) -> str | None:
    if key_manager == KeyManagementSystem.GOOGLE_SECRET_MANAGER.value:
        with _GOOGLE_SECRET_MANAGER_WORKER_LOCK:
            return get_secret_from_manager(client, key_manager, secret_name, key_management_settings)
    if key_manager in (KeyManagementSystem.HASHICORP_VAULT.value, KeyManagementSystem.CYBERARK.value):
        with _VAULT_CYBERARK_WORKER_LOCK:
            return get_secret_from_manager(client, key_manager, secret_name, key_management_settings)
    return get_secret_from_manager(client, key_manager, secret_name, key_management_settings)


async def async_get_secret_from_manager(
    client: object,
    key_manager: str,
    secret_name: str,
    key_management_settings: KeyManagementSettings | None = None,
) -> str | None:
    """Async counterpart to ``get_secret_from_manager``.

    Uses native ``async_read_secret`` on secret managers whose async path is fully
    non-blocking and key-compatible (AWS Secrets Manager v2, CustomSecretManager),
    and runs synchronous reads off the event loop. Per-loop locks keep waiting callers
    out of worker threads. Worker locks serialize Google Secret Manager reads
    separately from Vault/CyberArk reads without making synchronous callers wait
    for a worker's remote request.
    """
    manager_type: Final = resolve_secret_manager_type(client, key_manager)
    if manager_type == KeyManagementSystem.AWS_SECRET_MANAGER.value:
        from litellm.secret_managers.aws_secret_manager_v2 import (
            AWS_BOOTSTRAP_ENV_VARS,
            MICROSOFT_CLIENT_SECRET_NAME,
            AWSSecretsManagerV2,
        )

        if isinstance(client, AWSSecretsManagerV2):
            if secret_name in AWS_BOOTSTRAP_ENV_VARS:
                return client.sync_read_secret(secret_name)
            primary_secret_name: Final = (
                key_management_settings.primary_secret_name if key_management_settings is not None else None
            )
            if secret_name == MICROSOFT_CLIENT_SECRET_NAME:
                return await client.async_read_microsoft_client_secret(primary_secret_name)
            aws_secret: Final = await client.async_read_secret(
                secret_name=secret_name,
                primary_secret_name=primary_secret_name,
            )
            print_verbose(f"get_secret_value_response: [set={aws_secret is not None}]")
            return aws_secret
        return None

    if manager_type == KeyManagementSystem.CUSTOM.value:
        from litellm.integrations.custom_secret_manager import CustomSecretManager

        if isinstance(client, CustomSecretManager):
            custom_async_client: Final = require_attributes(
                client, _AsyncOptionalParamsSecretReader, "async_read_secret"
            )
            custom_secret: Final = await custom_async_client.async_read_secret(
                secret_name=secret_name,
                optional_params=(key_management_settings.model_dump() if key_management_settings else None),
            )
            if custom_secret is None:
                raise ValueError(f"No secret found in Custom Secret Manager for {secret_name}")
            return custom_secret
        raise ValueError(
            f"Custom secret manager client must be an instance of CustomSecretManager, got {type(client).__name__}"
        )

    if manager_type == KeyManagementSystem.LOCAL.value:
        return os.getenv(secret_name)

    async with _get_loop_sync_lock(manager_type):
        return await asyncio.to_thread(
            _read_secret_in_worker,
            client=client,
            key_manager=manager_type,
            secret_name=secret_name,
            key_management_settings=key_management_settings,
        )
