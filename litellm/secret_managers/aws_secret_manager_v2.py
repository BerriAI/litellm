"""
This is a file for the AWS Secret Manager Integration

Handles Async Operations for:
- Read Secret
- Write Secret (CreateSecret)
- Update Secret (PutSecretValue) - for in-place rotation when alias is preserved
- Delete Secret

Relevant issue: https://github.com/BerriAI/litellm/issues/1883

Requires:
* `os.environ["AWS_REGION_NAME"],
* `pip install boto3>=1.28.57`
"""

import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import httpx
from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import SECRET_MANAGER_MISSING_SECRET_TTL
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.optional_imports import ensure_optional_import
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.web_identity_session_policy import SECRETS_MANAGER_SESSION_POLICY, WebIdentitySessionPolicy
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.secret_managers.cache_write_guard import CacheWriteGuard
from litellm.secret_managers.main import configured_key_management_settings, get_secret_str
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

from .base_secret_manager import BaseSecretManager

if TYPE_CHECKING:
    from botocore.awsrequest import HTTPHeaders


@with_config(ConfigDict(extra="allow", strict=True))
class _SecretStringResponse(TypedDict):
    SecretString: ReadOnly[str]


_SECRET_STRING_RESPONSE: Final = TypeAdapter(_SecretStringResponse)
_AWS_SECRET_MANAGER_RESPONSE: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True))
_PRIMARY_SECRET_JSON: Final = TypeAdapter(object)
AWS_BOOTSTRAP_ENV_VARS: Final = frozenset(
    {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_REGION_NAME",
        "AWS_REGION",
        "AWS_BEDROCK_RUNTIME_ENDPOINT",
    }
)
_SECRET_NOT_FOUND_ERROR_TYPE: Final = "ResourceNotFoundException"


def _is_secret_not_found(error: httpx.HTTPStatusError) -> bool:
    try:
        body: Final = _AWS_SECRET_MANAGER_RESPONSE.validate_python(error.response.json())
    except ValueError:
        return False
    error_type: Final = body.get("__type")
    return isinstance(error_type, str) and error_type.rpartition("#")[2] == _SECRET_NOT_FOUND_ERROR_TYPE


class AWSSecretsManagerV2(BaseAWSLLM, BaseSecretManager):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = SECRETS_MANAGER_SESSION_POLICY

    def __init__(
        self,
        aws_region_name: str | None = None,
        aws_role_name: str | None = None,
        aws_session_name: str | None = None,
        aws_external_id: str | None = None,
        aws_profile_name: str | None = None,
        aws_web_identity_token: str | None = None,
        aws_sts_endpoint: str | None = None,
        replica_regions: list[str] | None = None,
        kms_key_id: str | None = None,
        **kwargs: object,
    ):
        BaseSecretManager.__init__(self, **kwargs)
        BaseAWSLLM.__init__(self, **kwargs)

        # Store AWS authentication settings
        self.aws_region_name = aws_region_name
        self.aws_role_name = aws_role_name
        self.aws_session_name = aws_session_name
        self.aws_external_id = aws_external_id
        self.aws_profile_name = aws_profile_name
        self.aws_web_identity_token = aws_web_identity_token
        self.aws_sts_endpoint = aws_sts_endpoint
        self.replica_regions: list[str] = replica_regions or []
        self.kms_key_id = kms_key_id
        self._missing_secrets: Final = InMemoryCache()
        self._missing_secrets_guard: Final = CacheWriteGuard()

    def _is_known_missing(self, secret_name: str) -> bool:
        return self._missing_secrets.get_cache(secret_name) is not None  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache.get_cache is untyped

    def forget_cached_secret(self, secret_name: str) -> None:
        self._missing_secrets_guard.forget(self._missing_secrets, secret_name)
        settings: Final = configured_key_management_settings()
        if settings is not None and settings.primary_secret_name:
            self._missing_secrets_guard.forget(self._missing_secrets, settings.primary_secret_name)

    @classmethod
    def validate_environment(cls):
        # AWS_REGION_NAME is only strictly required if not using a profile or role
        # When using IAM roles, the region can come from multiple sources
        if (
            "AWS_REGION_NAME" not in os.environ
            and "AWS_REGION" not in os.environ
            and "AWS_DEFAULT_REGION" not in os.environ
        ):
            verbose_logger.warning(
                "No AWS region found in environment. Ensure aws_region_name is set in key_management_settings "
                "or AWS_REGION_NAME/AWS_REGION/AWS_DEFAULT_REGION is set in environment."
            )

    @classmethod
    def load_aws_secret_manager(
        cls,
        use_aws_secret_manager: bool | None,
        key_management_settings: KeyManagementSettings | None = None,
    ):
        """
        Initialize AWSSecretsManagerV2 with settings from key_management_settings
        """
        if use_aws_secret_manager is None or use_aws_secret_manager is False:
            return
        try:
            cls.validate_environment()

            # Extract AWS settings from key_management_settings if provided
            aws_kwargs = {}
            if key_management_settings is not None:
                aws_kwargs = {
                    "aws_region_name": getattr(key_management_settings, "aws_region_name", None),
                    "aws_role_name": getattr(key_management_settings, "aws_role_name", None),
                    "aws_session_name": getattr(key_management_settings, "aws_session_name", None),
                    "aws_external_id": getattr(key_management_settings, "aws_external_id", None),
                    "aws_profile_name": getattr(key_management_settings, "aws_profile_name", None),
                    "aws_web_identity_token": getattr(key_management_settings, "aws_web_identity_token", None),
                    "aws_sts_endpoint": getattr(key_management_settings, "aws_sts_endpoint", None),
                    "replica_regions": key_management_settings.replica_regions,
                }
                # Remove None values
                aws_kwargs = {k: v for k, v in aws_kwargs.items() if v is not None}

            kms_key_id: Final = key_management_settings.kms_key_id if key_management_settings is not None else None
            litellm.secret_manager_client = cls(kms_key_id=kms_key_id, **aws_kwargs)
            litellm._key_management_system = KeyManagementSystem.AWS_SECRET_MANAGER

        except Exception as e:
            raise e

    async def async_read_secret(
        self,
        secret_name: str,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        primary_secret_name: str | None = None,
    ) -> str | None:
        """
        Async function to read a secret from AWS Secrets Manager

        Returns:
            str: Secret value
        Raises:
            ValueError: If the secret is not found or an HTTP error occurs
        """
        if primary_secret_name:
            return await self.async_read_secret_from_primary_secret(
                secret_name=secret_name, primary_secret_name=primary_secret_name
            )

        remembers_miss: Final = not optional_params
        epoch: Final = self._missing_secrets_guard.read_started(secret_name)
        if remembers_miss and self._is_known_missing(secret_name):
            return None

        endpoint_url, headers, body = await asyncio.to_thread(
            self._prepare_request,
            action="GetSecretValue",
            secret_name=secret_name,
            optional_params=optional_params,
        )

        async_client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.SecretManager,
            params={"timeout": timeout},
        )

        try:
            response: Final = await async_client.post(url=endpoint_url, headers=headers, data=body.decode("utf-8"))
            response.raise_for_status()
            return _SECRET_STRING_RESPONSE.validate_python(response.json())["SecretString"]
        except httpx.TimeoutException:
            raise ValueError("Timeout error occurred")
        except Exception as e:
            if remembers_miss and isinstance(e, httpx.HTTPStatusError) and _is_secret_not_found(e):
                self._missing_secrets_guard.store_if_current(
                    self._missing_secrets, secret_name, epoch, True, ttl=SECRET_MANAGER_MISSING_SECRET_TTL
                )
                return None
            verbose_logger.exception(
                "Error reading secret='%s' from AWS Secrets Manager: %s",
                secret_name,
                str(e),
            )
        return None

    def sync_read_secret(
        self,
        secret_name: str,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        primary_secret_name: str | None = None,
    ) -> str | None:
        """
        Sync function to read a secret from AWS Secrets Manager

        Done for backwards compatibility with existing codebase, since get_secret is a sync function
        """
        # self._prepare_request uses these env vars, we cannot read them from AWS Secrets Manager. If we do we'd get stuck in an infinite loop
        if secret_name in AWS_BOOTSTRAP_ENV_VARS:
            return os.getenv(secret_name)

        if primary_secret_name:
            return self.sync_read_secret_from_primary_secret(
                secret_name=secret_name, primary_secret_name=primary_secret_name
            )

        remembers_miss: Final = not optional_params
        epoch: Final = self._missing_secrets_guard.read_started(secret_name)
        if remembers_miss and self._is_known_missing(secret_name):
            return None

        endpoint_url, headers, body = self._prepare_request(
            action="GetSecretValue",
            secret_name=secret_name,
            optional_params=optional_params,
        )

        sync_client: Final = get_httpx_client(
            params={"timeout": timeout},
        )

        try:
            response: Final = sync_client.post(url=endpoint_url, headers=headers, data=body.decode("utf-8"))
            return _SECRET_STRING_RESPONSE.validate_python(response.json())["SecretString"]
        except httpx.TimeoutException:
            raise ValueError("Timeout error occurred")
        except httpx.HTTPStatusError as e:
            if remembers_miss and _is_secret_not_found(e):
                self._missing_secrets_guard.store_if_current(
                    self._missing_secrets, secret_name, epoch, True, ttl=SECRET_MANAGER_MISSING_SECRET_TTL
                )
                return None
            verbose_logger.exception(
                "Error reading secret='%s' from AWS Secrets Manager: %s, %s",
                secret_name,
                str(e.response.text),
                str(e.response.status_code),
            )
        except Exception as e:
            verbose_logger.exception(
                "Error reading secret='%s' from AWS Secrets Manager: %s",
                secret_name,
                str(e),
            )
        return None

    def _parse_primary_secret(self, primary_secret_json_str: str | None) -> dict:
        """
        Parse the primary secret JSON string into a dictionary

        Args:
            primary_secret_json_str: JSON string containing key-value pairs

        Returns:
            Dictionary of key-value pairs from the primary secret
        """
        decoded: Final = _PRIMARY_SECRET_JSON.validate_python(json.loads(primary_secret_json_str or "{}"))
        return require_attributes(decoded, dict[str, object], "get")

    def sync_read_secret_from_primary_secret(self, secret_name: str, primary_secret_name: str) -> str | None:
        """
        Read a secret from the primary secret
        """
        primary_secret_json_str: Final = self.sync_read_secret(secret_name=primary_secret_name)
        primary_secret_kv_pairs: Final = self._parse_primary_secret(primary_secret_json_str)
        return primary_secret_kv_pairs.get(secret_name)

    async def async_read_secret_from_primary_secret(self, secret_name: str, primary_secret_name: str) -> str | None:
        """
        Read a secret from the primary secret
        """
        primary_secret_json_str: Final = await self.async_read_secret(secret_name=primary_secret_name)
        primary_secret_kv_pairs: Final = self._parse_primary_secret(primary_secret_json_str)
        return primary_secret_kv_pairs.get(secret_name)

    async def async_write_secret(
        self,
        secret_name: str,
        secret_value: str,
        description: str | None = None,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        tags: Mapping[str, object] | Sequence[object] | None = None,
    ) -> dict[str, object]:
        """
        Async function to write a secret to AWS Secrets Manager

        Args:
            secret_name: Name of the secret
            secret_value: Value to store (can be a JSON string)
            description: Optional description for the secret
            optional_params: Additional AWS parameters
            timeout: Request timeout
            tags: Optional dict or list of tags to apply, e.g.
                  {"Environment": "Prod", "Owner": "AI-Platform"} or
                  [{"Key": "Environment", "Value": "Prod"}]
        """
        from litellm._uuid import uuid

        data: Final[dict[str, object]] = {
            "Name": secret_name,
            "SecretString": secret_value,
            "ClientRequestToken": str(uuid.uuid4()),
        }

        if description:
            data["Description"] = description

        if self.kms_key_id:
            data["KmsKeyId"] = self.kms_key_id

        # ✅ Normalize tags to AWS format
        if tags:
            if isinstance(tags, dict):
                tags_list = [{"Key": k, "Value": str(v)} for k, v in tags.items()]
            elif isinstance(tags, list):
                tags_list = tags
            else:
                raise ValueError("Tags must be a dict or list of {Key, Value} pairs")
            data["Tags"] = tags_list

        create_response: Final = await self._async_create_or_restore_secret(
            secret_name=secret_name,
            request_data=data,
            optional_params=optional_params,
            timeout=timeout,
        )
        self.forget_cached_secret(secret_name)

        if self.replica_regions:
            try:
                await self.async_replicate_secret(
                    secret_name=secret_name,
                    replica_regions=self.replica_regions,
                    optional_params=optional_params,
                    timeout=timeout,
                )
                verbose_logger.debug(
                    "Replicated secret '%s' to regions: %s",
                    secret_name,
                    self.replica_regions,
                )
            except Exception as replication_err:  # noqa: BLE001
                verbose_logger.warning(
                    "Failed to replicate secret '%s' to regions %s: %s — key was created successfully.",
                    secret_name,
                    self.replica_regions,
                    str(replication_err),
                )

        return create_response

    async def _async_create_or_restore_secret(
        self,
        secret_name: str,
        request_data: Mapping[str, object],
        optional_params: dict[str, object] | None,
        timeout: float | httpx.Timeout | None,
    ) -> dict[str, object]:
        try:
            return await self._async_post_action(
                action="CreateSecret",
                secret_name=secret_name,
                request_data=request_data,
                optional_params=optional_params,
                timeout=timeout,
            )
        except ValueError:
            if not await self._async_is_scheduled_for_deletion(
                secret_name=secret_name,
                optional_params=optional_params,
                timeout=timeout,
            ):
                raise

        verbose_logger.info(
            "Secret %s is scheduled for deletion, restoring and updating in place (RestoreSecret + UpdateSecret)",
            secret_name,
        )
        await self._async_post_action(
            action="RestoreSecret",
            secret_name=secret_name,
            request_data=None,
            optional_params=optional_params,
            timeout=timeout,
        )
        update_data: Final = MappingProxyType(
            {("SecretId" if key == "Name" else key): value for key, value in request_data.items() if key != "Tags"}
        )
        tags: Final = request_data.get("Tags")
        try:
            updated: Final = await self._async_post_action(
                action="UpdateSecret",
                secret_name=secret_name,
                request_data=update_data,
                optional_params=optional_params,
                timeout=timeout,
            )
            if tags is not None:
                await self._async_post_action(
                    action="TagResource",
                    secret_name=secret_name,
                    request_data=MappingProxyType({"SecretId": secret_name, "Tags": tags}),
                    optional_params=optional_params,
                    timeout=timeout,
                )
        except ValueError:
            await self.async_delete_secret(secret_name=secret_name, optional_params=optional_params, timeout=timeout)
            raise
        return updated

    async def _async_is_scheduled_for_deletion(
        self,
        secret_name: str,
        optional_params: dict[str, object] | None,
        timeout: float | httpx.Timeout | None,
    ) -> bool:
        try:
            described: Final = await self._async_post_action(
                action="DescribeSecret",
                secret_name=secret_name,
                request_data=None,
                optional_params=optional_params,
                timeout=timeout,
            )
        except ValueError:
            return False
        return described.get("DeletedDate") is not None

    async def _async_post_action(
        self,
        action: str,
        secret_name: str,
        request_data: Mapping[str, object] | None,
        optional_params: dict[str, object] | None,
        timeout: float | httpx.Timeout | None,
    ) -> dict[str, object]:
        endpoint_url, headers, body = self._prepare_request(
            action=action,
            secret_name=secret_name,
            optional_params=optional_params,
            request_data=dict(request_data) if request_data is not None else None,
        )
        async_client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.SecretManager,
            params={"timeout": timeout},
        )
        try:
            response: Final = await async_client.post(url=endpoint_url, headers=headers, data=body.decode("utf-8"))
            response.raise_for_status()
            return _AWS_SECRET_MANAGER_RESPONSE.validate_python(response.json())
        except httpx.HTTPStatusError as err:
            raise ValueError(f"HTTP error occurred: {err.response.text}")
        except httpx.TimeoutException:
            raise ValueError("Timeout error occurred")

    async def async_replicate_secret(
        self,
        secret_name: str,
        replica_regions: list[str],
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> dict[str, object]:
        """
        Replicate a secret to additional AWS regions using ReplicateSecretToRegions.

        Called after a successful CreateSecret when replica_regions is configured.
        Replication is best-effort — callers should not depend on this for correctness.

        Args:
            secret_name: Name or ARN of the secret to replicate
            replica_regions: List of target AWS region names, e.g. ["us-west-2"]
            optional_params: Additional AWS parameters
            timeout: Request timeout

        Returns:
            dict: AWS response, or {} if replica_regions is empty
        """
        if not replica_regions:
            return {}

        verbose_logger.info(
            "ReplicateSecretToRegions called for secret '%s' in regions %s",
            secret_name,
            replica_regions,
        )

        data: Final[dict[str, object]] = {
            "SecretId": secret_name,
            "AddReplicaRegions": [{"Region": r} for r in replica_regions],
        }

        endpoint_url, headers, body = self._prepare_request(
            action="ReplicateSecretToRegions",
            secret_name=secret_name,
            optional_params=optional_params,
            request_data=data,
        )

        async_client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.SecretManager,
            params={"timeout": timeout},
        )

        try:
            response: Final = await async_client.post(url=endpoint_url, headers=headers, data=body.decode("utf-8"))
            response.raise_for_status()
            return _AWS_SECRET_MANAGER_RESPONSE.validate_python(response.json())
        except httpx.HTTPStatusError as err:
            raise ValueError(f"HTTP error occurred: {err.response.text}")
        except httpx.TimeoutException:
            raise ValueError("Timeout error occurred")

    async def async_put_secret_value(
        self,
        secret_name: str,
        secret_value: str,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> dict[str, object]:
        """
        Async function to update an existing secret's value in AWS Secrets Manager.

        Uses PutSecretValue to update in place. Use this when rotating a secret
        that keeps the same name (current_secret_name == new_secret_name).

        Args:
            secret_name: Name of the existing secret to update
            secret_value: New value to store
            optional_params: Additional AWS parameters
            timeout: Request timeout

        Returns:
            dict: Response from AWS Secrets Manager containing update details
        """
        from litellm._uuid import uuid

        data: Final[dict[str, object]] = {
            "SecretId": secret_name,
            "SecretString": secret_value,
            "ClientRequestToken": str(uuid.uuid4()),
        }

        endpoint_url, headers, body = self._prepare_request(
            action="PutSecretValue",
            secret_name=secret_name,
            secret_value=secret_value,
            optional_params=optional_params,
            request_data=data,
        )

        async_client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.SecretManager,
            params={"timeout": timeout},
        )

        try:
            response: Final = await async_client.post(url=endpoint_url, headers=headers, data=body.decode("utf-8"))
            response.raise_for_status()
            self.forget_cached_secret(secret_name)
            return _AWS_SECRET_MANAGER_RESPONSE.validate_python(response.json())
        except httpx.HTTPStatusError as err:
            raise ValueError(f"HTTP error occurred: {err.response.text}")
        except httpx.TimeoutException:
            raise ValueError("Timeout error occurred")

    async def async_rotate_secret(
        self,
        current_secret_name: str,
        new_secret_name: str,
        new_secret_value: str,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> dict[str, object]:
        """
        Rotate a secret. When current_secret_name == new_secret_name (in-place
        update), uses PutSecretValue instead of create+delete to avoid
        ResourceExistsException.
        """
        if current_secret_name == new_secret_name:
            # Same alias: update in place via PutSecretValue
            verbose_logger.info(
                "Secret rotated in-place (PutSecretValue): secret_name=%s",
                current_secret_name,
            )
            return await self.async_put_secret_value(
                secret_name=current_secret_name,
                secret_value=new_secret_value,
                optional_params=optional_params,
                timeout=timeout,
            )
        # Different names: create new, delete old (base class logic)
        return await super().async_rotate_secret(
            current_secret_name=current_secret_name,
            new_secret_name=new_secret_name,
            new_secret_value=new_secret_value,
            optional_params=optional_params,
            timeout=timeout,
        )

    async def async_delete_secret(
        self,
        secret_name: str,
        recovery_window_in_days: int | None = 7,
        optional_params: dict[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> dict[str, object]:
        """
        Async function to delete a secret from AWS Secrets Manager

        Args:
            secret_name: Name of the secret to delete
            recovery_window_in_days: Number of days before permanent deletion (default: 7)
            optional_params: Additional AWS parameters
            timeout: Request timeout

        Returns:
            dict: Response from AWS Secrets Manager containing deletion details
        """
        # Prepare the request data
        data: Final = {
            "SecretId": secret_name,
            "RecoveryWindowInDays": recovery_window_in_days,
        }

        endpoint_url, headers, body = self._prepare_request(
            action="DeleteSecret",
            secret_name=secret_name,
            optional_params=optional_params,
            request_data=data,
        )

        async_client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.SecretManager,
            params={"timeout": timeout},
        )

        try:
            response: Final = await async_client.post(url=endpoint_url, headers=headers, data=body.decode("utf-8"))
            response.raise_for_status()
            return _AWS_SECRET_MANAGER_RESPONSE.validate_python(response.json())
        except httpx.HTTPStatusError as err:
            raise ValueError(f"HTTP error occurred: {err.response.text}")
        except httpx.TimeoutException:
            raise ValueError("Timeout error occurred")

    def _prepare_request(
        self,
        action: str,  # "GetSecretValue" or "PutSecretValue"
        secret_name: str,
        secret_value: str | None = None,
        optional_params: dict[str, object] | None = None,
        request_data: Mapping[str, object] | None = None,
    ) -> tuple[str, "HTTPHeaders", bytes]:
        """Prepare the AWS Secrets Manager request"""
        ensure_optional_import("botocore")
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        optional_params = optional_params or {}

        # Build optional_params from instance settings if not provided
        # This allows the IAM role settings to be used for Secret Manager calls
        if not optional_params.get("aws_role_name") and self.aws_role_name:
            optional_params["aws_role_name"] = self.aws_role_name
        if not optional_params.get("aws_session_name") and self.aws_session_name:
            optional_params["aws_session_name"] = self.aws_session_name
        if not optional_params.get("aws_region_name") and self.aws_region_name:
            optional_params["aws_region_name"] = self.aws_region_name
        if not optional_params.get("aws_external_id") and self.aws_external_id:
            optional_params["aws_external_id"] = self.aws_external_id
        if not optional_params.get("aws_profile_name") and self.aws_profile_name:
            optional_params["aws_profile_name"] = self.aws_profile_name
        if not optional_params.get("aws_web_identity_token") and self.aws_web_identity_token:
            optional_params["aws_web_identity_token"] = self.aws_web_identity_token
        if not optional_params.get("aws_sts_endpoint") and self.aws_sts_endpoint:
            optional_params["aws_sts_endpoint"] = self.aws_sts_endpoint

        boto3_credentials_info: Final = self._get_boto_credentials_from_optional_params(optional_params)

        region_name: Final = boto3_credentials_info.aws_region_name
        explicit_runtime_endpoint: Final = boto3_credentials_info.aws_bedrock_runtime_endpoint or get_secret_str(
            "AWS_BEDROCK_RUNTIME_ENDPOINT"
        )
        endpoint_url: Final = (
            explicit_runtime_endpoint.replace("bedrock-runtime", "secretsmanager")
            if explicit_runtime_endpoint
            else f"https://secretsmanager.{region_name}.{get_aws_dns_suffix(region_name)}"
        )

        # Use provided request_data if available, otherwise build default data
        if request_data:
            data = request_data
        else:
            data = {"SecretId": secret_name}
            if secret_value and action == "PutSecretValue":
                data["SecretString"] = secret_value

        body: Final = json.dumps(data).encode("utf-8")
        headers: Final = {
            "Content-Type": "application/x-amz-json-1.1",
            "X-Amz-Target": f"secretsmanager.{action}",
        }

        # Sign request
        request: Final = AWSRequest(method="POST", url=endpoint_url, data=body, headers=headers)
        SigV4Auth(
            boto3_credentials_info.credentials,
            "secretsmanager",
            boto3_credentials_info.aws_region_name,
        ).add_auth(request)
        prepped: Final = request.prepare()

        return endpoint_url, prepped.headers, body
