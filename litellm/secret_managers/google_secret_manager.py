import asyncio
import base64
import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from threading import Lock
from typing import Final, Protocol, TypeAlias
from weakref import WeakValueDictionary

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.caching.caching import InMemoryCache
from litellm.constants import SECRET_MANAGER_REFRESH_INTERVAL
from litellm.integrations.gcs_bucket.gcs_bucket_base import GCSBucketBase
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.llms.custom_httpx.http_handler import get_httpx_client
from litellm.secret_managers.base_secret_manager import BaseSecretManager
from litellm.types.proxy.common_proxy_errors import CommonProxyErrors
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_BASE64_TEXT: Final = TypeAdapter(str, config=ConfigDict(strict=True, hide_input_in_errors=True))
_INVALID_SECRET_ID_CHAR: Final = re.compile(r"[^A-Za-z0-9_-]")
_MAX_SECRET_ID_LENGTH: Final = 255
_SecretMutationResponse: TypeAlias = dict[str, object]


def _google_secret_id(secret_name: str) -> str:
    suffix: Final = "-" + hashlib.sha256(secret_name.encode("utf-8")).hexdigest()[:16]
    prefix: Final = _INVALID_SECRET_ID_CHAR.sub("-", secret_name)[: _MAX_SECRET_ID_LENGTH - len(suffix)]
    return prefix + suffix


class _SecretCache(Protocol):
    @property
    def cache_dict(self) -> Mapping[str, object]: ...

    def set_cache(self, key: str, value: object) -> None: ...

    def evict_element_if_expired(self, key: str) -> bool: ...


class _SecretReadEpoch:
    pass


class GoogleSecretManager(GCSBucketBase, BaseSecretManager):
    def __init__(
        self,
        refresh_interval: int | None = SECRET_MANAGER_REFRESH_INTERVAL,
        always_read_secret_manager: bool | None = False,
        environ: Mapping[str, str] | None = None,
        *,
        make_default: bool = True,
    ) -> None:
        """
        Args:
            refresh_interval (int, optional): The refresh interval in seconds. Defaults to 86400. (24 hours)
            always_read_secret_manager (bool, optional): Whether to always read from the secret manager. Defaults to False. Since we do want to cache values
            environ: replaces the process environment as the only place settings come from.
            make_default: without it the proxy keeps the secret manager it has.
        """
        from litellm.proxy.proxy_server import premium_user

        if premium_user is not True:
            raise ValueError(
                f"Google Secret Manager requires an Enterprise License {CommonProxyErrors.not_premium_user.value}"
            )
        super().__init__()
        env: Final = os.environ if environ is None else environ
        self.path_service_account_json = env.get("GCS_PATH_SERVICE_ACCOUNT")
        self.PROJECT_ID = env.get("GOOGLE_SECRET_MANAGER_PROJECT_ID", None)
        if self.PROJECT_ID is None:
            raise ValueError(
                "Google Secret Manager requires a project ID, please set 'GOOGLE_SECRET_MANAGER_PROJECT_ID' in your .env"
            )
        self.sync_httpx_client = get_httpx_client()
        if make_default:
            litellm.secret_manager_client = self
            litellm._key_management_system = KeyManagementSystem.GOOGLE_SECRET_MANAGER
        _refresh_interval = env.get("GOOGLE_SECRET_MANAGER_REFRESH_INTERVAL", refresh_interval)
        _refresh_interval = int(_refresh_interval) if _refresh_interval else refresh_interval
        self.cache = InMemoryCache(default_ttl=_refresh_interval)  # store in memory for 1 day
        self._read_epochs = WeakValueDictionary[str, _SecretReadEpoch]()
        self._cache_lock = Lock()

        _always_read_secret_manager: Final = env.get(
            "GOOGLE_SECRET_MANAGER_ALWAYS_READ_SECRET_MANAGER",
        )
        if _always_read_secret_manager and _always_read_secret_manager.lower() == "true":
            self.always_read_secret_manager = True
        else:
            # by default this should be False, we want to use in memory caching for this. It's a bad idea to fetch from secret manager for all requests
            self.always_read_secret_manager = always_read_secret_manager or False

    def _token_project(self) -> str | None:
        return self.PROJECT_ID

    def forget_cached_secret(self, secret_name: str, settings: KeyManagementSettings | None = None) -> None:
        self._invalidate_secret_cache(secret_name)

    def get_secret_from_google_secret_manager(self, secret_name: str) -> str | None:
        """
        Retrieve a secret from Google Secret Manager or cache.

        Args:
            secret_name (str): The name of the secret.

        Returns:
            str: The secret value if successful, None otherwise.
        """
        epoch: Final = self._secret_read_epoch(secret_name)
        if self.always_read_secret_manager is not True:
            cached_secret: Final = self.cache.get_cache(secret_name)
            if cached_secret is not None:
                return cached_secret
            if secret_name in self.cache.cache_dict:
                return cached_secret

        _secret_name: Final = f"projects/{self.PROJECT_ID}/secrets/{secret_name}/versions/latest"
        headers: Final = self.sync_construct_request_headers()
        url: Final = f"https://secretmanager.googleapis.com/v1/{_secret_name}:access"

        # Send the GET request to retrieve the secret
        response: Final = self.sync_httpx_client.get(url=url, headers=headers)

        if response.status_code != 200:
            verbose_logger.error("Google Secret Manager retrieval error: %s", str(response.text))
            self._cache_secret_if_current(secret_name, epoch, None)  # Cache that the secret was not found
            raise ValueError(f"secret {secret_name} not found in Google Secret Manager. Error: {response.text}")

        verbose_logger.debug(
            "Google Secret Manager retrieval response status code: %s",
            response.status_code,
        )

        # Parse the JSON response and return the secret value
        secret_data: Final = _JSON_OBJECT.validate_python(response.json())
        _base64_encoded_value: Final = _JSON_OBJECT.validate_python(secret_data.get("payload", {})).get("data")

        # decode the base64 encoded value
        if _base64_encoded_value is not None:
            _decoded_value: Final = base64.b64decode(_BASE64_TEXT.validate_python(_base64_encoded_value)).decode(
                "utf-8"
            )
            self._cache_secret_if_current(secret_name, epoch, _decoded_value)  # Cache the retrieved secret
            return _decoded_value

        self._cache_secret_if_current(secret_name, epoch, None)  # Cache that the secret was not found
        raise ValueError(f"secret {secret_name} not found in Google Secret Manager")

    @property
    def _secrets_url(self) -> str:
        return f"https://secretmanager.googleapis.com/v1/projects/{self.PROJECT_ID}/secrets"

    @property
    def _secret_cache(self) -> _SecretCache:
        return require_attributes(self.cache, _SecretCache, "cache_dict", "set_cache", "evict_element_if_expired")

    def _read_cached_secret(self, secret_id: str) -> tuple[bool, str | None]:
        cache: Final = self._secret_cache
        if self.always_read_secret_manager or cache.evict_element_if_expired(secret_id):
            return False, None
        cached_value: Final = cache.cache_dict.get(secret_id)
        return secret_id in cache.cache_dict, cached_value if isinstance(cached_value, str) else None

    def _secret_read_epoch(self, secret_id: str) -> _SecretReadEpoch:
        with self._cache_lock:
            epoch: Final = self._read_epochs.get(secret_id)
            if epoch is not None:
                return epoch
            new_epoch: Final = _SecretReadEpoch()
            self._read_epochs[secret_id] = new_epoch
            return new_epoch

    def _cache_secret_if_current(self, secret_id: str, epoch: _SecretReadEpoch, value: str | None) -> None:
        with self._cache_lock:
            if self._read_epochs.get(secret_id) is epoch:
                self._secret_cache.set_cache(secret_id, value)

    def _invalidate_secret_cache(self, secret_id: str) -> None:
        with self._cache_lock:
            self._read_epochs.pop(secret_id, None)
            self.cache.delete_cache(secret_id)

    def _read_secret_response(self, secret_id: str, epoch: _SecretReadEpoch, response: httpx.Response) -> str | None:
        if response.status_code == 404:
            self._cache_secret_if_current(secret_id, epoch, None)
            return None
        response.raise_for_status()
        secret: Final = _JSON_OBJECT.validate_python(response.json())
        data: Final = _JSON_OBJECT.validate_python(secret.get("payload", {})).get("data")
        value: Final = (
            base64.b64decode(_BASE64_TEXT.validate_python(data)).decode("utf-8") if data is not None else None
        )
        self._cache_secret_if_current(secret_id, epoch, value)
        return value

    def sync_read_secret(
        self,
        secret_name: str,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        secret_id: Final = _google_secret_id(secret_name)
        epoch: Final = self._secret_read_epoch(secret_id)
        cached, value = self._read_cached_secret(secret_id)
        if cached:
            return value
        response: Final = self.sync_httpx_client.get(
            url=f"{self._secrets_url}/{secret_id}/versions/latest:access",
            headers=self.sync_construct_request_headers(),
            timeout=timeout,
        )
        return self._read_secret_response(secret_id, epoch, response)

    async def async_read_secret(
        self,
        secret_name: str,
        optional_params: Mapping[object, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        secret_id: Final = _google_secret_id(secret_name)
        epoch: Final = self._secret_read_epoch(secret_id)
        cached, value = self._read_cached_secret(secret_id)
        if cached:
            return value
        headers: Final = await asyncio.to_thread(self.sync_construct_request_headers)
        response: Final = await self.async_httpx_client.get(
            url=f"{self._secrets_url}/{secret_id}/versions/latest:access", headers=headers, timeout=timeout
        )
        return self._read_secret_response(secret_id, epoch, response)

    async def _add_secret_version(
        self,
        secret_id: str,
        secret_value: str,
        headers: Mapping[str, str],
        timeout: float | httpx.Timeout | None,
    ) -> _SecretMutationResponse:
        data: Final = base64.b64encode(secret_value.encode("utf-8")).decode("ascii")
        response: Final = await self.async_httpx_client.post(
            url=f"{self._secrets_url}/{secret_id}:addVersion",
            headers=headers,
            json={"payload": {"data": data}},
            timeout=timeout,
        )
        self._invalidate_secret_cache(secret_id)
        return dict(_JSON_OBJECT.validate_python(response.json()))

    async def async_write_secret(
        self,
        secret_name: str,
        secret_value: str,
        description: str | None = None,
        optional_params: Mapping[object, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        tags: Mapping[str, object] | Sequence[object] | None = None,
    ) -> _SecretMutationResponse:
        secret_id: Final = _google_secret_id(secret_name)
        headers: Final = await asyncio.to_thread(self.sync_construct_request_headers)
        try:
            await self.async_httpx_client.post(
                url=self._secrets_url,
                params={"secretId": secret_id},
                json={"replication": {"automatic": {}}},
                headers=headers,
                timeout=timeout,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 409:
                raise
        return await self._add_secret_version(secret_id, secret_value, headers, timeout)

    async def async_delete_secret(
        self,
        secret_name: str,
        recovery_window_in_days: int | None = 7,
        optional_params: Mapping[object, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Mapping[str, object]:
        secret_id: Final = _google_secret_id(secret_name)
        headers: Final = await asyncio.to_thread(self.sync_construct_request_headers)
        try:
            response: Final = await self.async_httpx_client.delete(
                url=f"{self._secrets_url}/{secret_id}", headers=headers, timeout=timeout
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            self._invalidate_secret_cache(secret_id)
            return {}
        self._invalidate_secret_cache(secret_id)
        return _JSON_OBJECT.validate_python(response.json()) if response.content else {}

    async def async_rotate_secret(
        self,
        current_secret_name: str,
        new_secret_name: str,
        new_secret_value: str,
        optional_params: Mapping[object, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> _SecretMutationResponse:
        current_secret_id: Final = _google_secret_id(current_secret_name)
        new_secret_id: Final = _google_secret_id(new_secret_name)
        if current_secret_id == new_secret_id:
            headers: Final = await asyncio.to_thread(self.sync_construct_request_headers)
            try:
                return await self._add_secret_version(new_secret_id, new_secret_value, headers, timeout)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:
                    raise
            return await self.async_write_secret(
                new_secret_name, new_secret_value, optional_params=optional_params, timeout=timeout
            )
        result: Final = await self.async_write_secret(
            new_secret_name, new_secret_value, optional_params=optional_params, timeout=timeout
        )
        await self.async_delete_secret(current_secret_name, optional_params=optional_params, timeout=timeout)
        return result
