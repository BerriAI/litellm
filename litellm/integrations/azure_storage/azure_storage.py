import asyncio
import contextlib
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import cache
from typing import ClassVar, Final, Protocol, runtime_checkable
from urllib.parse import quote, unquote

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import (
    _DEFAULT_TTL_FOR_HTTPX_CLIENTS,
    AZURE_STORAGE_DEFAULT_ENDPOINT_SUFFIX,
    AZURE_STORAGE_MSFT_VERSION,
)
from litellm.integrations.additional_logging_utils import AdditionalLoggingUtils
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.litellm_core_utils.internal_call_metadata import (
    BACKGROUND_RESPONSE_COST_REQUEST_ID_SUFFIX,
    logged_event_key,
)
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.azure.common_utils import get_azure_ad_token_from_entra_id
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.secret_managers.get_azure_ad_token_provider import (
    get_azure_ad_token_provider,
)
from litellm.types.integrations.base_health_check import IntegrationHealthCheckStatus
from litellm.types.secret_managers.get_azure_ad_token_provider import (
    AzureCredentialType,
)
from litellm.types.utils import StandardAuditLogPayload, StandardLoggingPayload

AZURE_STORAGE_TOKEN_SCOPE: Final = "https://storage.azure.com/.default"
_ADLS_SAFE_NAME: Final = str.maketrans("/", "_", "=")
_DOT_OR_EMPTY_SEGMENTS: Final = frozenset(("", ".", ".."))
AZURE_STORAGE_LOG_READ_TIMEOUT_SECONDS: Final = 5.0
_LOG_FOLDER_DAY_OFFSETS: Final = (0, 1, -1)
_READ_CLIENT_CLOSE_TIMEOUT_SECONDS: Final = 1.0
_READ_CLIENT_CLOSES: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: keeps each close task alive until done
_FILE_NOT_FOUND: Final = 404
_LOG_FILE_PAYLOAD: Final = TypeAdapter(dict[str, object])


def adls_safe_file_name(payload_id: str | None) -> str:
    """A Responses API id is base64 behind `resp_`, and the Data Lake service rejects its `=` padding and `/`, so
    that name drops the padding and maps `/` to `_`. Standard base64 has no `_` and its padding is fixed by the
    length, so those ids stay distinct. Every other id, including a caller's `x-litellm-call-id`, is used as is
    unless it has an empty, `.` or `..` path segment, which gets the same rewrite so the file keeps its own name in
    the log directory"""
    name: Final = payload_id or str(uuid.uuid4())
    if not name.startswith("resp_") and _DOT_OR_EMPTY_SEGMENTS.isdisjoint(unquote(name).split("/")):
        return f"{name}.json"
    return f"{name.translate(_ADLS_SAFE_NAME)}.json"


def _payload_filed_under(request_id: str, content: bytes) -> dict[str, object] | None:  # mutable-ok: reader's return
    """The log in `content` when the writer filed it under `request_id`, else None. Two ids can share one file
    name, for example a `resp_` id and the same id with one more `=`, so the id the file records decides whose
    file it is"""
    payload: Final = _LOG_FILE_PAYLOAD.validate_json(content)
    payload_id: Final = payload.get("id")
    if isinstance(payload_id, str) and request_id in (
        payload_id,
        f"{payload_id}{BACKGROUND_RESPONSE_COST_REQUEST_ID_SUFFIX}",
    ):
        return payload
    verbose_logger.warning("AzureBlobStorageLogger: the log file found for %s records another id", request_id)
    return None


class _DataLakeFileDownload(Protocol):
    async def readall(self) -> bytes: ...


class _DataLakeFileClient(Protocol):
    async def create_file(self) -> object: ...

    async def download_file(self) -> _DataLakeFileDownload: ...

    async def append_data(self, *, data: bytes, offset: int, length: int) -> object: ...

    async def flush_data(self, *, position: int, offset: int) -> object: ...


class _DataLakeDirectoryClient(Protocol):
    async def exists(self) -> bool: ...

    async def create_directory(self) -> object: ...

    def get_file_client(self, file: str, /) -> _DataLakeFileClient: ...


class _DataLakeFileSystemClient(Protocol):
    async def exists(self) -> bool: ...

    async def create_file_system(self) -> object: ...

    def get_directory_client(self, directory: str, /) -> _DataLakeDirectoryClient: ...

    def get_file_client(self, file_path: str, /) -> _DataLakeFileClient: ...


class _DataLakeServiceClient(Protocol):
    async def close(self) -> object: ...

    def get_file_system_client(self, *, file_system: str) -> _DataLakeFileSystemClient: ...


class _AzureStorageLoggingKwargs(TypedDict, total=False):
    standard_logging_object: ReadOnly[StandardLoggingPayload | None]


@dataclass(frozen=True, slots=True)
class AzureStorageLogQueueItem:
    payload: StandardLoggingPayload
    file_name: str


def _queued_log(kwargs: Mapping[str, object], payload: StandardLoggingPayload) -> AzureStorageLogQueueItem:
    payload_id: Final = payload.get("id")
    return AzureStorageLogQueueItem(
        payload=payload,
        file_name=adls_safe_file_name(payload_id and logged_event_key(kwargs, payload_id)),
    )


@runtime_checkable
class _HasStatusCode(Protocol):
    status_code: int | None


@cache
def _cached_credential_chain_token_provider() -> Callable[[], str]:
    return get_azure_ad_token_provider(
        azure_scope=AZURE_STORAGE_TOKEN_SCOPE,
        azure_credential=AzureCredentialType.DeploymentIdentityCredential,
    )


_URL_PATH_SAFE: Final = "/%"
_TOKEN_REQUESTS_IN_FLIGHT: Final[  # mutable-ok: the requests in flight per event loop and owner, oldest first
    dict[tuple[asyncio.AbstractEventLoop, object], list[asyncio.Future[str]]]
] = {}
_CHAIN_TOKEN_THREADS: Final = 2


def _forget_token_request(key: tuple[asyncio.AbstractEventLoop, object], token_request: asyncio.Future[str]) -> None:
    in_flight: Final = _TOKEN_REQUESTS_IN_FLIGHT.get(key, [])
    if token_request in in_flight:
        in_flight.remove(token_request)
    if not in_flight:
        _TOKEN_REQUESTS_IN_FLIGHT.pop(key, None)
    if not token_request.cancelled():
        token_request.exception()


async def _token_from_shared_threads(
    owner: object, request_token: Callable[[], str], *, threads: int, waiters_share_a_failure: bool
) -> str:
    """One owner's token requests hold at most `threads` worker threads. A caller that finds them all busy waits
    for the newest request and takes its token, and a caller that stops waiting leaves its request running for
    the others. An identity that fails slowly would otherwise hold one default executor thread per waiting caller,
    and every chat completion runs on that executor too.

    When the request a caller waited for fails, the caller takes that error only if `waiters_share_a_failure`.
    Otherwise it asks again, so each caller gets a token or the error of a request made after it asked.

    The credential chain gets two threads because its provider answers a second caller with the token it still
    holds while the first caller refreshes, so a slow refresh delays only the caller that started it"""
    key: Final = (asyncio.get_running_loop(), owner)
    while len(in_flight := _TOKEN_REQUESTS_IN_FLIGHT.setdefault(key, [])) >= threads:
        newest = in_flight[-1]
        await asyncio.wait((newest,))
        if waiters_share_a_failure or not (newest.cancelled() or newest.exception()):
            return newest.result()
    token_request: Final = asyncio.ensure_future(asyncio.to_thread(request_token))
    in_flight.append(token_request)
    token_request.add_done_callback(lambda done: _forget_token_request(key, done))
    return await asyncio.shield(token_request)


async def _close_quietly(service_client: _DataLakeServiceClient) -> None:
    with contextlib.suppress(Exception):
        await asyncio.wait_for(service_client.close(), timeout=_READ_CLIENT_CLOSE_TIMEOUT_SECONDS)


async def _first_found(download: Callable[[str], Awaitable[bytes | None]], file_paths: tuple[str, ...]) -> bytes | None:
    for file_path in file_paths:
        content = await download(file_path)
        if content is not None:
            return content
    return None


class AzureBlobStorageLogger(CustomBatchLogger, AdditionalLoggingUtils):
    reads_only_rows_without_stored_bodies: ClassVar[bool] = True

    def __init__(
        self,
        build_credential_chain_token_provider: Callable[
            [], Callable[[], str]
        ] = _cached_credential_chain_token_provider,
        clock: Callable[[], float] = time.time,
        **kwargs,
    ):
        try:
            verbose_logger.debug("AzureBlobStorageLogger: in init azure blob storage logger")

            # Env Variables used for Azure Storage Authentication
            self.tenant_id = os.getenv("AZURE_STORAGE_TENANT_ID") or None
            self.client_id = os.getenv("AZURE_STORAGE_CLIENT_ID") or None
            self.client_secret = os.getenv("AZURE_STORAGE_CLIENT_SECRET") or None
            self.azure_storage_account_key: str | None = os.getenv("AZURE_STORAGE_ACCOUNT_KEY")

            # Required Env Variables for Azure Storage
            _azure_storage_account_name: Final = os.getenv("AZURE_STORAGE_ACCOUNT_NAME")
            if not _azure_storage_account_name:
                raise ValueError("Missing required environment variable: AZURE_STORAGE_ACCOUNT_NAME")
            self.azure_storage_account_name: str = _azure_storage_account_name
            _azure_storage_file_system: Final = os.getenv("AZURE_STORAGE_FILE_SYSTEM")
            if not _azure_storage_file_system:
                raise ValueError("Missing required environment variable: AZURE_STORAGE_FILE_SYSTEM")
            self.azure_storage_file_system: str = _azure_storage_file_system
            self.azure_storage_endpoint_suffix: str = (
                os.getenv("AZURE_STORAGE_ENDPOINT_SUFFIX") or AZURE_STORAGE_DEFAULT_ENDPOINT_SUFFIX
            )
            self._clock: Callable[[], float] = clock
            self._service_client: _DataLakeServiceClient | None = None
            # Time that the azure service client expires, in order to reset the connection pool and keep it fresh
            self._service_client_timeout: float | None = None

            # Internal variables used for Token based authentication
            self.azure_auth_token: str | None = None  # the Azure AD token to use for Azure Storage API requests
            self.token_expiry: datetime | None = None  # the expiry time of the currentAzure AD token
            self._build_credential_chain_token_provider: Callable[[], Callable[[], str]] = (
                build_credential_chain_token_provider
            )

            asyncio.create_task(self.periodic_flush())
            self.flush_lock = asyncio.Lock()
            self.log_queue: list[AzureStorageLogQueueItem] = []
            super().__init__(**kwargs, flush_lock=self.flush_lock)
        except Exception as e:
            verbose_logger.exception(
                "AzureBlobStorageLogger: Got exception on init AzureBlobStorageLogger client %s", e
            )
            raise e

    @property
    def azure_storage_dfs_endpoint(self) -> str:
        return f"https://{self.azure_storage_account_name}.dfs.{self.azure_storage_endpoint_suffix}"

    @property
    def azure_storage_blob_endpoint(self) -> str:
        return f"https://{self.azure_storage_account_name}.blob.{self.azure_storage_endpoint_suffix}"

    async def async_log_success_event(
        self, kwargs: _AzureStorageLoggingKwargs, response_obj: object, start_time: datetime, end_time: datetime
    ):
        """
        Async Log success events to Azure Blob Storage

        Raises:
            Raises a NON Blocking verbose_logger.exception if an error occurs
        """
        try:
            self._premium_user_check()
            verbose_logger.debug(
                "AzureBlobStorageLogger: Logging - Enters logging function for model %s",
                kwargs,
            )
            standard_logging_payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object")

            if standard_logging_payload is None:
                raise ValueError("standard_logging_payload is not set")

            self.log_queue.append(_queued_log(kwargs, standard_logging_payload))

        except Exception as e:
            verbose_logger.exception("AzureBlobStorageLogger Layer Error - %s", e)

    async def async_log_failure_event(
        self, kwargs: _AzureStorageLoggingKwargs, response_obj: object, start_time: datetime, end_time: datetime
    ):
        """
        Async Log failure events to Azure Blob Storage

        Raises:
            Raises a NON Blocking verbose_logger.exception if an error occurs
        """
        try:
            self._premium_user_check()
            verbose_logger.debug(
                "AzureBlobStorageLogger: Logging - Enters logging function for model %s",
                kwargs,
            )
            standard_logging_payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object")

            if standard_logging_payload is None:
                raise ValueError("standard_logging_payload is not set")

            self.log_queue.append(_queued_log(kwargs, standard_logging_payload))
        except Exception as e:
            verbose_logger.exception("AzureBlobStorageLogger Layer Error - %s", e)

    async def async_log_audit_log_event(self, audit_log: StandardAuditLogPayload) -> None:
        now: Final = datetime.now(timezone.utc)
        file_path: Final = f"audit_logs/{now.strftime('%Y-%m-%d')}/{now.strftime('%H-%M-%S')}_{audit_log['id']}.json"
        await self._upload_json_to_file_path(file_path=file_path, json_payload=safe_dumps(audit_log))

    async def _upload_json_to_file_path(self, file_path: str, json_payload: str) -> None:
        payload_bytes: Final = json_payload.encode("utf-8")
        if self.azure_storage_account_key:
            await self._upload_bytes_with_account_key(file_path=file_path, content=payload_bytes)
            return

        await self.set_valid_azure_ad_token()
        async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        base_url: Final = f"{self.azure_storage_dfs_endpoint}/{self.azure_storage_file_system}/{file_path}"
        await self._create_file(async_client, base_url)
        await self._append_data(async_client, base_url, json_payload)
        await self._flush_data(async_client, base_url, len(payload_bytes))

    async def async_send_batch(self):
        """
        Sends the in memory logs queue to Azure Blob Storage

        Raises:
            Raises a NON Blocking verbose_logger.exception if an error occurs
        """
        try:
            if not self.log_queue:
                verbose_logger.exception("Datadog: log_queue does not exist")
                return

            verbose_logger.debug(
                "AzureBlobStorageLogger - about to flush %s events",
                len(self.log_queue),
            )

            for item in self.log_queue:
                await self.async_upload_payload_to_azure_blob_storage(payload=item.payload, file_name=item.file_name)

        except Exception as e:
            verbose_logger.exception("AzureBlobStorageLogger Error sending batch API - %s", e)

    async def async_upload_payload_to_azure_blob_storage(
        self, payload: StandardLoggingPayload, file_name: str | None = None
    ):
        """
        Uploads the payload to Azure Blob Storage using a 3-step process:
        1. Create file resource
        2. Append data
        3. Flush the data
        """
        try:
            if self.azure_storage_account_key:
                await self.upload_to_azure_data_lake_with_azure_account_key(payload=payload, file_name=file_name)
            else:
                # Get a valid token instead of always requesting a new one
                await self.set_valid_azure_ad_token()
                async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
                json_payload: Final = safe_dumps(payload) + "\n"  # Add newline for each log entry
                payload_bytes: Final = json_payload.encode("utf-8")
                filename: Final = file_name or adls_safe_file_name(payload.get("id"))
                base_url = f"{self.azure_storage_dfs_endpoint}/{self.azure_storage_file_system}/{filename}"

                # Execute the 3-step upload process
                await self._create_file(async_client, base_url)
                await self._append_data(async_client, base_url, json_payload)
                await self._flush_data(async_client, base_url, len(payload_bytes))

                verbose_logger.debug("Successfully uploaded log to Azure Blob Storage: %s", filename)

        except Exception as e:
            verbose_logger.exception("Error uploading to Azure Blob Storage: %s", e)
            raise e

    async def _create_file(self, client: AsyncHTTPHandler, base_url: str):
        """Helper method to create the file resource"""
        try:
            verbose_logger.debug("Creating file resource at: %s", base_url)
            headers: Final = {
                "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
                "Content-Length": "0",
                "Authorization": f"Bearer {self.azure_auth_token}",
            }
            response: Final = await client.put(f"{base_url}?resource=file", headers=headers)
            response.raise_for_status()
            verbose_logger.debug("Successfully created file resource")
        except Exception as e:
            verbose_logger.exception("Error creating file resource: %s", e)
            raise

    async def _append_data(self, client: AsyncHTTPHandler, base_url: str, json_payload: str):
        """Helper method to append data to the file"""
        try:
            verbose_logger.debug("Appending data to file: %s", base_url)
            headers: Final = {
                "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.azure_auth_token}",
            }
            response: Final = await client.patch(
                f"{base_url}?action=append&position=0",
                headers=headers,
                data=json_payload,
            )
            response.raise_for_status()
            verbose_logger.debug("Successfully appended data")
        except Exception as e:
            verbose_logger.exception("Error appending data: %s", e)
            raise

    async def _flush_data(self, client: AsyncHTTPHandler, base_url: str, position: int):
        """Helper method to flush the data"""
        try:
            verbose_logger.debug("Flushing data at position %s", position)
            headers: Final = {
                "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
                "Content-Length": "0",
                "Authorization": f"Bearer {self.azure_auth_token}",
            }
            response: Final = await client.patch(f"{base_url}?action=flush&position={position}", headers=headers)
            response.raise_for_status()
            verbose_logger.debug("Successfully flushed data")
        except Exception as e:
            verbose_logger.exception("Error flushing data: %s", e)
            raise

    async def async_health_check(self) -> IntegrationHealthCheckStatus:
        raise NotImplementedError("Azure Blob Storage does not support health check")

    async def get_request_response_payload(
        self,
        request_id: str,
        start_time_utc: datetime | None,
        end_time_utc: datetime | None,
    ) -> dict[str, object] | None:  # mutable-ok: return type set by AdditionalLoggingUtils
        """
        The log file this logger wrote for `request_id`, or None when it cannot be found or read in time

        With an account key the file sits in a folder named after the proxy's local date at upload, so the
        request's start day is tried first, then the day after and the day before. With Entra ID the file sits
        at the root of the file system and needs no date
        """
        try:
            content: Final = await asyncio.wait_for(
                self._first_log_file(self._log_file_paths(request_id, start_time_utc)),
                timeout=AZURE_STORAGE_LOG_READ_TIMEOUT_SECONDS,
            )
            return None if content is None else _payload_filed_under(request_id, content)
        except ValidationError as e:
            # the error text quotes the file, so only its kind is logged
            verbose_logger.warning(
                "AzureBlobStorageLogger: the log file for %s is not a JSON object (%s)",
                request_id,
                ", ".join(sorted({error["type"] for error in e.errors(include_input=False, include_url=False)})),
            )
            return None
        except Exception as e:  # noqa: BLE001  # no storage, auth or SDK error may fail the Logs page
            verbose_logger.warning("AzureBlobStorageLogger: could not read the log file for %s: %r", request_id, e)
            return None

    def _log_file_paths(self, request_id: str, start_time_utc: datetime | None) -> tuple[str, ...]:
        file_name: Final = adls_safe_file_name(request_id)
        if not self.azure_storage_account_key:
            return (file_name,)
        if start_time_utc is None:
            return ()
        local_start: Final = start_time_utc.astimezone()
        return tuple(
            f"{(local_start + timedelta(days=offset)).strftime('%Y-%m-%d')}/{file_name}"
            for offset in _LOG_FOLDER_DAY_OFFSETS
        )

    async def _first_log_file(self, file_paths: tuple[str, ...]) -> bytes | None:
        """The bytes of the first of `file_paths` that exists in the file system, or None"""
        if not self.azure_storage_account_key:
            return await _first_found(self._download_bytes_with_azure_ad, file_paths)

        # a read gets its own client: the uploader closes and replaces the shared one when it gets old, and
        # sharing it would let an upload close it under a read, or a read under an upload
        service_client: Final = self._new_service_client()
        file_system_client: Final = service_client.get_file_system_client(file_system=self.azure_storage_file_system)

        async def download(file_path: str) -> bytes | None:
            try:
                stored: Final = await file_system_client.get_file_client(file_path).download_file()
            except Exception as e:
                if isinstance(e, _HasStatusCode) and e.status_code == _FILE_NOT_FOUND:
                    return None
                raise
            return await stored.readall()

        try:
            return await _first_found(download, file_paths)
        finally:
            # closed in its own task: a slow or failing close must not cost the caller a log it already has,
            # and the read's time limit must not cut the close short
            closing: Final = asyncio.create_task(_close_quietly(service_client))
            _READ_CLIENT_CLOSES.add(closing)
            closing.add_done_callback(_READ_CLIENT_CLOSES.discard)

    async def _download_bytes_with_azure_ad(self, file_path: str) -> bytes | None:
        """The file's bytes, or None when the file system has no file at `file_path`

        A `#` or `?` in the path is percent-encoded, so an id that carries one names its own file and never the
        file of the id in front of it"""
        await self.set_valid_azure_ad_token()
        async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        response: Final = await async_client.get(
            f"{self.azure_storage_dfs_endpoint}/{self.azure_storage_file_system}/{quote(file_path, safe=_URL_PATH_SAFE)}",
            headers={
                "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
                "Authorization": f"Bearer {self.azure_auth_token}",
            },
        )
        if response.status_code == _FILE_NOT_FOUND:
            return None
        response.raise_for_status()
        return response.content

    ####### Helper methods to managing Authentication to Azure Storage #######
    ##########################################################################

    async def set_valid_azure_ad_token(self):
        """
        Wrapper to set self.azure_auth_token to a valid Azure AD token, refreshing if necessary

        Without a service principal configured, the credential chain provider is read every
        time; it caches internally and refreshes against the token's real expiry. The read runs
        in a worker thread because the chain walk (IMDS probe, CLI subprocess) is blocking, and
        so does the service principal's token request
        """
        if self.tenant_id is None and self.client_id is None and self.client_secret is None:
            token_provider: Final = self._build_credential_chain_token_provider()
            self.azure_auth_token = await _token_from_shared_threads(
                token_provider, token_provider, threads=_CHAIN_TOKEN_THREADS, waiters_share_a_failure=False
            )
            return

        # Check if token needs refresh
        if self._azure_ad_token_is_expired() or self.azure_auth_token is None:
            verbose_logger.debug("Azure AD token needs refresh")
            self.azure_auth_token = await _token_from_shared_threads(
                self,
                lambda: self.get_azure_ad_token_from_azure_storage(
                    tenant_id=self.tenant_id,
                    client_id=self.client_id,
                    client_secret=self.client_secret,
                ),
                threads=1,
                waiters_share_a_failure=True,
            )
            # Token typically expires in 1 hour
            self.token_expiry = datetime.now() + timedelta(hours=1)
            verbose_logger.debug("New token will expire at %s", self.token_expiry)

    def get_azure_ad_token_from_azure_storage(
        self,
        tenant_id: str | None,
        client_id: str | None,
        client_secret: str | None,
    ) -> str:
        """
        Gets Azure AD token to use for Azure Storage API requests
        """
        verbose_logger.debug(
            "Getting Azure AD Token from Azure Storage, tenant_id=%s, client_id=%s, client_secret=[set=%s]",
            tenant_id,
            client_id,
            client_secret is not None,
        )
        if tenant_id is None:
            raise ValueError("Missing required environment variable: AZURE_STORAGE_TENANT_ID")
        if client_id is None:
            raise ValueError("Missing required environment variable: AZURE_STORAGE_CLIENT_ID")
        if client_secret is None:
            raise ValueError("Missing required environment variable: AZURE_STORAGE_CLIENT_SECRET")

        token_provider: Final = get_azure_ad_token_from_entra_id(
            tenant_id=tenant_id,
            client_id=client_id,
            client_secret=client_secret,
            scope=AZURE_STORAGE_TOKEN_SCOPE,
        )
        return token_provider()

    def _azure_ad_token_is_expired(self):
        """
        Returns True if Azure AD token is expired, False otherwise
        """
        if self.azure_auth_token and self.token_expiry:
            if datetime.now() + timedelta(minutes=5) >= self.token_expiry:
                verbose_logger.debug("Azure AD token is expired. Requesting new token")
                return True
        return False

    def _premium_user_check(self):
        """
        Checks if the user is a premium user, raises an error if not
        """
        from litellm.proxy.proxy_server import CommonProxyErrors, premium_user

        if premium_user is not True:
            raise ValueError(
                f"AzureBlobStorageLogger is only available for premium users. {CommonProxyErrors.not_premium_user}"
            )

    def _new_service_client(self) -> _DataLakeServiceClient:
        from azure.storage.filedatalake.aio import DataLakeServiceClient

        return DataLakeServiceClient(
            account_url=self.azure_storage_dfs_endpoint,
            credential=self.azure_storage_account_key,
        )

    async def get_service_client(self) -> _DataLakeServiceClient:
        # expire old clients to recover from connection issues
        if self._service_client_timeout and self._service_client and self._service_client_timeout <= self._clock():
            await self._service_client.close()
            self._service_client = None
        if not self._service_client:
            service_client: Final = self._new_service_client()
            self._service_client = service_client
            self._service_client_timeout = self._clock() + _DEFAULT_TTL_FOR_HTTPX_CLIENTS
            return service_client
        return self._service_client

    async def upload_to_azure_data_lake_with_azure_account_key(
        self, payload: StandardLoggingPayload, file_name: str | None = None
    ):
        """
        Uploads the payload to Azure Data Lake using the Azure SDK

        This is used when Azure Storage Account Key is set - Azure Storage Account Key does not work directly with Azure Rest API
        """

        try:
            today: Final = datetime.now().strftime("%Y-%m-%d")
            resolved_file_name: Final = file_name or adls_safe_file_name(payload.get("id"))
            await self._upload_bytes_with_account_key(
                file_path=f"{today}/{resolved_file_name}", content=safe_dumps(payload).encode("utf-8")
            )
            verbose_logger.debug("Successfully uploaded and wrote to %s/%s", today, resolved_file_name)

        except Exception as e:
            verbose_logger.exception("Error occurred: %s", e)

    async def _upload_bytes_with_account_key(self, file_path: str, content: bytes) -> None:
        service_client: Final = await self.get_service_client()
        file_client: Final = service_client.get_file_system_client(
            file_system=self.azure_storage_file_system
        ).get_file_client(file_path)
        await file_client.create_file()
        await file_client.append_data(data=content, offset=0, length=len(content))
        await file_client.flush_data(position=len(content), offset=0)
