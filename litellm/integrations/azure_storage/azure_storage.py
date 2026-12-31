import asyncio
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import cache
from itertools import chain, count, islice
from types import MethodType
from typing import Final, Protocol
from urllib.parse import quote, unquote

import httpx
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import (
    _DEFAULT_TTL_FOR_HTTPX_CLIENTS,
    AZURE_STORAGE_DEFAULT_ENDPOINT_SUFFIX,
    AZURE_STORAGE_MSFT_VERSION,
)
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.internal_call_metadata import logged_event_key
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
from litellm.secret_managers.main import str_to_bool
from litellm.types.secret_managers.get_azure_ad_token_provider import (
    AzureCredentialType,
)
from litellm.types.utils import StandardAuditLogPayload, StandardLoggingPayload

AZURE_STORAGE_TOKEN_SCOPE: Final = "https://storage.azure.com/.default"
_ADLS_SAFE_NAME: Final = str.maketrans("/", "_", "=")
_DOT_OR_EMPTY_SEGMENTS: Final = frozenset(("", ".", ".."))
_FOLDER_NAME: Final = str.maketrans(
    {"=": None, "/": "_", "\\": "_", **{chr(code): "_" for code in (*range(32), *range(127, 160))}}
)
_MAX_FOLDER_NAME_BYTES: Final = 255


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


_COLD_STORAGE_CALLBACK_NAME: Final = "azure_storage"
_COLD_STORAGE_READ_TIMEOUT_SECONDS: Final = 5.0
_COLD_STORAGE_SIGN_IN_WAIT_SECONDS: Final = 30.0
_MAX_LOGS_HELD_FOR_RETRY: Final = 1_000
_MAX_RETRY_AGE_SECONDS: Final = 3600.0
_MAX_FAILED_UPLOADS_IN_A_ROW: Final = 3
_MAX_RETRY_WAIT_SECONDS: Final = 300.0
_cold_storage_sign_in_wait_left: Final[ContextVar[float | None]] = ContextVar(
    "azure_storage_cold_storage_sign_in_wait_left"
)


def _alias_folder(alias: object) -> str | None:
    """An alias as one folder name the Data Lake service keeps as given: `=` is dropped, `/`, `\\` and C0 and C1
    control characters become `_`, a lone surrogate becomes `?`, the name is cut to 255 bytes, and trailing dots, which
    the service drops, are dropped. An unset alias, or one left empty or only whitespace, names no folder"""
    if not isinstance(alias, str):
        return None
    folder: Final = (
        alias.translate(_FOLDER_NAME)
        .encode("utf-8", errors="replace")[:_MAX_FOLDER_NAME_BYTES]
        .decode("utf-8", errors="ignore")
        .rstrip(".")
    )
    return folder if folder.strip() else None


def cold_storage_file_path(object_key: str) -> str:
    """The file a spend log row's `cold_storage_object_key` names. The Data Lake service rejects `=` in a name"""
    return object_key.replace("=", "")


def _cold_storage_path_of(payload: StandardLoggingPayload) -> str | None:
    """With `cold_storage_custom_logger: azure_storage` a request's spend log row records where its log file is,
    and the file is written there, so the Logs page reads the row's own file back"""
    if litellm.cold_storage_custom_logger != _COLD_STORAGE_CALLBACK_NAME:
        return None
    metadata: Final = as_str_mapping(payload.get("metadata"))
    object_key: Final = metadata.get("cold_storage_object_key") if metadata else None
    return cold_storage_file_path(object_key) if isinstance(object_key, str) and object_key else None


class _DataLakeFileDownload(Protocol):
    async def readall(self) -> bytes: ...


class _DataLakeFileClient(Protocol):
    async def create_file(self, *, etag: str | None = None, match_condition: object = None) -> object: ...

    async def download_file(self) -> _DataLakeFileDownload: ...

    async def delete_file(self) -> object: ...

    async def append_data(self, *, data: bytes, offset: int, length: int) -> object: ...

    async def flush_data(
        self, *, position: int, offset: int, etag: str | None = None, match_condition: object = None
    ) -> object: ...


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
    cold_storage_path: str | None = None
    date_folder: str | None = None
    created_etag: str | None = None
    first_failed_at: float | None = None
    retry_at: float = 0.0
    queued: int = field(default_factory=count().__next__, compare=False)


_date_folder_of_the_log_being_uploaded: Final[ContextVar[str | None]] = ContextVar(
    "azure_storage_date_folder_of_the_log_being_uploaded", default=None
)


def _date_folder() -> str:
    return _date_folder_of_the_log_being_uploaded.get() or datetime.now().strftime("%Y-%m-%d")


_ANY_FILE: Final = "*"
_file_a_retry_may_replace: Final[ContextVar[str | None]] = ContextVar(
    "azure_storage_file_a_retry_may_replace", default=None
)


@dataclass(slots=True)
class _UploadReport:
    """What one upload tells the code that started it: the ETags of the file it created and stored, and for a failure the
    account key upload method logged without raising, whether storage refused it because the file had changed"""

    created_etag: str | None = None
    stored_etag: str | None = None
    account_key_refusal: bool | None = None


_report_of_the_upload: Final[ContextVar[_UploadReport | None]] = ContextVar(
    "azure_storage_report_of_the_upload", default=None
)


@contextmanager
def _writing_to(
    date_folder: str | None, may_replace: str | None = None, report: _UploadReport | None = None
) -> Generator[None, None, None]:
    """A retried log keeps the date folder of its first try. It creates its file only if storage still holds what
    that try left (no file, or the empty file that try created, with the ETag `may_replace`) and flushes only if the file is still
    the one it created. None of this is an argument or a result of the upload methods, so a subclass that overrides
    one with its earlier signature still works"""
    folder: Final = _date_folder_of_the_log_being_uploaded.set(date_folder)
    condition: Final = _file_a_retry_may_replace.set(may_replace)
    reported: Final = _report_of_the_upload.set(report)
    try:
        yield
    finally:
        _date_folder_of_the_log_being_uploaded.reset(folder)
        _file_a_retry_may_replace.reset(condition)
        _report_of_the_upload.reset(reported)


def _report_the_file_created(etag: object) -> str | None:
    report: Final = _report_of_the_upload.get()
    created_etag: Final = etag if isinstance(etag, str) else None
    if report is not None:
        report.created_etag = created_etag
    return created_etag


def _another_log_was_written_since(error: Exception) -> bool:
    """Storage refused a retry because the file is no longer what the failed try left"""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in (409, 412)
    try:
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError
    except ImportError:
        return False
    return isinstance(error, (ResourceExistsError, ResourceModifiedError))


def _storage_is_failing(results: Sequence[AzureStorageLogQueueItem | None]) -> bool:
    last: Final = results[-_MAX_FAILED_UPLOADS_IN_A_ROW:]
    return len(last) == _MAX_FAILED_UPLOADS_IN_A_ROW and None not in last


def _queued_log(kwargs: Mapping[str, object], payload: StandardLoggingPayload) -> AzureStorageLogQueueItem:
    payload_id: Final = payload.get("id")
    event_key: Final = payload_id and logged_event_key(kwargs, payload_id)
    return AzureStorageLogQueueItem(
        payload=payload,
        file_name=adls_safe_file_name(event_key),
        # a background cost event carries the id of the response it settles, and keeps its own file
        cold_storage_path=_cold_storage_path_of(payload) if event_key == payload_id else None,
    )


@cache
def _cached_credential_chain_token_provider() -> Callable[[], str]:
    return get_azure_ad_token_provider(
        azure_scope=AZURE_STORAGE_TOKEN_SCOPE,
        azure_credential=AzureCredentialType.DeploymentIdentityCredential,
    )


def _read_refresh_failure(refresh: asyncio.Task[None]) -> None:
    """Every caller may have stopped waiting by the time a refresh fails, and a failure nobody reads is reported by
    asyncio as `Task exception was never retrieved`"""
    if not refresh.cancelled():
        _ = refresh.exception()


class AzureBlobStorageLogger(CustomBatchLogger):
    preserve_events_added_during_flush = True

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
            self.use_team_prefix: Final = str_to_bool(os.getenv("AZURE_STORAGE_USE_TEAM_PREFIX")) is True
            self.use_key_prefix: Final = str_to_bool(os.getenv("AZURE_STORAGE_USE_KEY_PREFIX")) is True
            self._clock: Callable[[], float] = clock
            self._service_client: _DataLakeServiceClient | None = None
            self._read_service_client: _DataLakeServiceClient | None = None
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
            self._token_refresh: asyncio.Task[None] | None = None
            self.log_queue: list[AzureStorageLogQueueItem] = []
            self._held: Final[list[AzureStorageLogQueueItem]] = []  # mutable-ok: logs waiting for a retry
            self._dropped_over_the_limit: int = 0
            self._retries: asyncio.Task[None] | None = None
            self._retry_lock: Final = asyncio.Lock()
            self._files_being_written: Final[set[str]] = set()  # mutable-ok: paths with an upload in flight
            self._retry_in_flight: tuple[str, asyncio.Future[AzureStorageLogQueueItem | None]] | None = None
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

    def log_folder_prefix(self, team_alias: object, key_alias: object) -> str:
        """The team folder, then the key folder, that the settings turn on, each ending in `/`, as S3 logging names
        them. A folder whose alias is unset is left out"""
        folders: Final = (
            _alias_folder(team_alias) if self.use_team_prefix else None,
            _alias_folder(key_alias) if self.use_key_prefix else None,
        )
        return "".join(f"{folder}/" for folder in folders if folder is not None)

    def _log_file_path(self, payload: StandardLoggingPayload, file_name: str) -> str:
        """Where a log with no cold storage file goes. With the team or key folder setting on, both auth modes write
        `<team>/<key>/<YYYY-MM-DD>/<file>`. Otherwise account key logs go in a date folder and Entra ID logs at the top
        of the file system"""
        today: Final = _date_folder()
        if not (self.use_team_prefix or self.use_key_prefix):
            return f"{today}/{file_name}" if self.azure_storage_account_key else file_name
        metadata: Final = as_str_mapping(payload.get("metadata")) or {}
        folders: Final = self.log_folder_prefix(
            team_alias=metadata.get("user_api_key_team_alias"), key_alias=metadata.get("user_api_key_alias")
        )
        return f"{folders}{today}/{file_name}"

    def _file_url(self, file_path: str) -> str:
        """A `#` or `?` in a request id is percent-encoded, so it stays part of the file's name"""
        return f"{self.azure_storage_dfs_endpoint}/{self.azure_storage_file_system}/{quote(file_path)}"

    async def get_proxy_server_request_from_cold_storage_with_object_key(
        self, object_key: str
    ) -> dict[str, object] | None:  # mutable-ok: return type set by CustomLogger
        """The log this logger wrote for the spend log row that records `object_key`, or None when signing in
        fails or the file cannot be read in time"""
        try:
            if not self.azure_storage_account_key:
                await self._wait_for_sign_in_once_per_request()
            content: Final = await asyncio.wait_for(
                self._download_file(cold_storage_file_path(object_key)), timeout=_COLD_STORAGE_READ_TIMEOUT_SECONDS
            )
            logged: Final = as_str_mapping(json.loads(content))
        except Exception as e:  # noqa: BLE001  # no storage, auth or SDK error may fail the Logs page
            verbose_logger.warning("AzureBlobStorageLogger: could not read the log file %s: %r", object_key, e)
            return None
        return None if logged is None else dict(logged)

    async def _download_file(self, file_path: str) -> bytes:
        if self.azure_storage_account_key:
            file_client: Final = (
                self._read_client()
                .get_file_system_client(file_system=self.azure_storage_file_system)
                .get_file_client(file_path)
            )
            return await (await file_client.download_file()).readall()

        async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        response: Final = await async_client.get(
            self._file_url(file_path),
            headers={"x-ms-version": AZURE_STORAGE_MSFT_VERSION, "Authorization": f"Bearer {self.azure_auth_token}"},
        )
        response.raise_for_status()
        return response.content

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
        """Tries every queued log once, as before. A log whose upload failed leaves the queue for the held logs,
        which `retry_held_logs` uploads outside the flush, so a retry never holds back new logs. With Entra ID a
        flush used to end at its first failed upload. Now it goes on, stops trying after a few failed uploads in a
        row and holds the rest untried"""
        if not self.log_queue:
            verbose_logger.exception("Datadog: log_queue does not exist")
            return

        verbose_logger.debug(
            "AzureBlobStorageLogger - about to flush %s events",
            len(self.log_queue),
        )

        if not self._uploads_with_the_stock_methods():
            await self._send_batch_without_retries()
            return
        results: Final[list[AzureStorageLogQueueItem | None]] = []  # mutable-ok: uploads run one at a time
        queue: Final = tuple(self.log_queue)
        try:
            for position, item in enumerate(queue):
                if not self.azure_storage_account_key and _storage_is_failing(results):
                    self._hold_untried(queue[position:])
                    results.extend(queue[position:])
                    break
                if (result := await self._uploaded_or_held(item, results)) is not None or results:
                    results.append(result)
        except Exception as e:  # noqa: BLE001  # a flush that raises keeps its queue and uploads stored logs again
            verbose_logger.exception("AzureBlobStorageLogger Error sending batch API - %s", e)
        not_uploaded: Final = sum(result is not None for result in results)
        if not_uploaded:
            verbose_logger.error(
                "AzureBlobStorageLogger Error sending batch API - %s logs were not uploaded, %s are held for retry and the %s oldest are dropped",
                not_uploaded,
                len(self._held),
                self._dropped_over_the_limit,
            )
            self._dropped_over_the_limit = 0

    async def _send_batch_without_retries(self) -> None:
        """The flush as it was. A logger with an upload step of its own cannot be told to write conditionally, so
        it gets neither a retry nor an upload after a failed one, which could empty a file that is already stored"""
        try:
            for item in tuple(self.log_queue):
                await self.async_upload_payload_to_azure_blob_storage(
                    payload=item.payload, file_name=item.file_name, cold_storage_path=item.cold_storage_path
                )
        except Exception as e:
            verbose_logger.exception("AzureBlobStorageLogger Error sending batch API - %s", e)

    async def _uploaded_or_held(
        self, item: AzureStorageLogQueueItem, earlier: Sequence[AzureStorageLogQueueItem | None]
    ) -> AzureStorageLogQueueItem | None:
        """With Entra ID a flush used to send nothing after its first failed upload, so the logs after one are
        sent the way a retry is, and never write over a file that is already stored. Such a log may still replace
        the empty file that a failed try of an older log of its file left. A retry of an older log of the file that
        is in flight is stopped first, so this log is sent now, as it was before there were retries. A log that is
        sent the way a retry is waits for that retry instead, and then replaces only what the retry left"""
        after_a_failure: Final = not self.azure_storage_account_key and bool(earlier)
        file_path: Final = self._file_path_of(item)
        older_retry: Final = self._retry_in_flight if (self._retry_in_flight or ("",))[0] == file_path else None
        waits: Final = after_a_failure and older_retry is not None
        tried: Final = not waits
        if tried and older_retry is not None:
            _ = older_retry[1].cancel()
            _ = await asyncio.wait((older_retry[1],))
        log: Final = (
            replace(item, first_failed_at=self._clock(), created_etag=self._etag_an_older_try_left(item))
            if after_a_failure
            else item
        )
        kept: Final = await self._upload_or_keep(log) if tried else log
        if kept is not None:
            self._hold(kept, tried)
        return None if waits else kept

    def _hold(self, log: AzureStorageLogQueueItem, tried: bool) -> None:
        """A failed try may have reached storage, and an older log of the same file sent after it would write over
        it, so the worker goes on trying only the newer one. A retry is only safe as a conditional write, which a
        subclass's own upload method may not make, so its failed log is dropped as before"""
        if not self._uploads_with_the_stock_methods():
            return
        self._forget_older_logs_of(log)
        stamped: Final = log if tried else replace(log, first_failed_at=self._clock())
        self._held.append(replace(stamped, date_folder=stamped.date_folder or _date_folder()))
        self._hold_at_most_the_limit()

    def _etag_an_older_try_left(self, item: AzureStorageLogQueueItem) -> str | None:
        older_tries: Final = (
            held.created_etag
            for held in self._held
            if held.file_name == item.file_name and self._file_path_of(held) == self._file_path_of(item)
        )
        return next(older_tries, None)

    def _hold_untried(self, logs: Sequence[AzureStorageLogQueueItem]) -> None:
        """Holds the rest of a flush once storage is failing. Only the logs of the newest file names fit under the
        limit, and only a log that shares its file name with another one needs the search for an older log of its
        file, so the event loop is not kept from the requests for longer the more logs are queued and held"""
        names_newest_first: Final = dict.fromkeys(item.file_name for item in reversed(logs))
        newest_names: Final = frozenset(islice(names_newest_first, _MAX_LOGS_HELD_FOR_RETRY))
        newest: Final = tuple(item for item in logs if item.file_name in newest_names)
        self._dropped_over_the_limit += len(logs) - len(newest)
        logs_per_name: Final = Counter(item.file_name for item in chain(self._held, newest))
        now: Final = self._clock()
        for item in newest:
            if logs_per_name[item.file_name] > 1:
                self._hold(replace(item, created_etag=self._etag_an_older_try_left(item)), tried=False)
            else:
                self._held.append(replace(item, first_failed_at=now, date_folder=item.date_folder or _date_folder()))
        self._hold_at_most_the_limit()

    def _hold_at_most_the_limit(self) -> None:
        self._dropped_over_the_limit += len(self._held[:-_MAX_LOGS_HELD_FOR_RETRY])
        del self._held[:-_MAX_LOGS_HELD_FOR_RETRY]
        if self._retries is None or self._retries.done():
            self._retries = asyncio.create_task(self._retry_until_no_log_is_held())

    async def _retry_until_no_log_is_held(self) -> None:
        while self._held:
            await asyncio.sleep(self.flush_interval)
            await self.retry_held_logs()

    async def retry_held_logs(self) -> None:
        """One pass over the held logs that are due, never two passes at once. A failed log waits twice as long
        before each retry, up to five minutes, and a pass stops after a few failed uploads in a row, so an outage
        costs a few requests per pass. A log that still fails an hour after its first failure is given up on"""
        async with self._retry_lock:
            now: Final = self._clock()
            results: Final[list[AzureStorageLogQueueItem | None]] = []  # mutable-ok: uploads run one at a time
            for item in tuple(held for held in self._held if held.retry_at <= now):
                if _storage_is_failing(results):
                    break
                if any(held is item for held in self._held):
                    results.append(await self._retried(item, now))
            given_up: Final = sum(result is not None and result.retry_at < now for result in results)
            if given_up:
                verbose_logger.warning(
                    "AzureBlobStorageLogger - gave up on %s logs after an hour of failed uploads", given_up
                )

    async def _retried(self, item: AzureStorageLogQueueItem, now: float) -> AzureStorageLogQueueItem | None:
        """The retry runs as its own task so that a flush with a newer log of the file can stop it"""
        retry: Final = asyncio.ensure_future(self._retry(item, now))
        self._retry_in_flight = (self._file_path_of(item), retry)
        try:
            _ = await asyncio.wait((retry,))
        finally:
            _ = retry.cancel()
            self._retry_in_flight = None
        return None if retry.cancelled() else retry.result()

    async def _retry(self, item: AzureStorageLogQueueItem, now: float) -> AzureStorageLogQueueItem | None:
        """Ends in one step with the held logs brought up to date, so a flush never sees a finished retry whose
        log still holds what it knew before the retry"""
        try:
            kept: Final = await self._upload_or_keep(item, now)
            still_held: Final = () if kept is None or kept.retry_at < now else (kept,)
            self._held[:] = chain.from_iterable(still_held if held is item else (held,) for held in self._held)
            return kept
        finally:
            self._retry_in_flight = None

    def _file_path_of(self, item: AzureStorageLogQueueItem) -> str:
        with _writing_to(item.date_folder):
            return item.cold_storage_path or self._log_file_path(item.payload, item.file_name)

    async def _upload_or_keep(
        self, log: AzureStorageLogQueueItem, retried_at: float = 0.0
    ) -> AzureStorageLogQueueItem | None:
        """None once the log is uploaded, or once storage refuses a retry because its file is no longer what the
        failed try left, since a file another upload wrote is never written over. A log whose upload failed
        comes back holding the date folder it was sent to, so a retry on a later day writes the same file again,
        and the time of its next retry, which is in the past once the log has failed for an hour. A flush and a
        retry run side by side, and a log whose file the other one is writing right now comes back untried"""
        attempt: Final = replace(log, date_folder=log.date_folder or _date_folder())
        file_path: Final = self._file_path_of(attempt)
        if file_path in self._files_being_written:
            return replace(log, retry_at=max(self._clock(), retried_at))
        self._files_being_written.add(file_path)
        try:
            return await self._uploaded_or_kept(attempt, retried_at)
        finally:
            self._files_being_written.discard(file_path)

    def _uploads_with_the_stock_methods(self) -> bool:
        stock: Final = AzureBlobStorageLogger
        uploads: Final = (
            (self.async_upload_payload_to_azure_blob_storage, stock.async_upload_payload_to_azure_blob_storage),
            (
                self.upload_to_azure_data_lake_with_azure_account_key,
                stock.upload_to_azure_data_lake_with_azure_account_key,
            ),
            (self._upload_bytes_with_account_key, stock._upload_bytes_with_account_key),
            (self._create_file, stock._create_file),
            (self._flush_data, stock._flush_data),
            (self._log_file_path, stock._log_file_path),
            (self.log_folder_prefix, stock.log_folder_prefix),
        )
        return all(isinstance(mine, MethodType) and mine.__func__ is theirs for mine, theirs in uploads)

    def _forget_older_logs_of(self, newer: AzureStorageLogQueueItem) -> None:
        file_path: Final = self._file_path_of(newer)
        self._held[:] = (
            held
            for held in self._held
            if held.queued >= newer.queued or held.file_name != newer.file_name or self._file_path_of(held) != file_path
        )

    async def _uploaded_or_kept(
        self, attempt: AzureStorageLogQueueItem, retried_at: float
    ) -> AzureStorageLogQueueItem | None:
        may_replace: Final = None if attempt.first_failed_at is None else attempt.created_etag or _ANY_FILE
        report: Final = _UploadReport()
        refusal: Final = await self._refusal_of_the_upload(attempt, may_replace, report)
        if refusal is None:
            self._forget_older_logs_of(attempt)
            self._leave_the_file_to_newer_logs(attempt, report.stored_etag)
            return None
        if may_replace is not None and refusal:
            return None
        self._leave_the_file_to_newer_logs(attempt, report.created_etag or attempt.created_etag)
        now: Final = max(self._clock(), retried_at)  # a clock set back mid-retry must not read as an hour gone
        first_failed_at: Final = now if attempt.first_failed_at is None else attempt.first_failed_at
        return replace(
            attempt,
            first_failed_at=first_failed_at,
            retry_at=min(
                now + min(max(now - first_failed_at, 0.0), _MAX_RETRY_WAIT_SECONDS),
                first_failed_at + _MAX_RETRY_AGE_SECONDS,
            ),
            created_etag=report.created_etag or attempt.created_etag,
        )

    def _leave_the_file_to_newer_logs(self, log: AzureStorageLogQueueItem, etag: str | None) -> None:
        """A flush may hold a newer log of the file untried while this upload runs. That log is sent later than
        its flush, so it may only replace the file exactly as this upload left it"""
        file_path: Final = self._file_path_of(log)
        self._held[:] = (
            replace(held, created_etag=etag)
            if held.queued > log.queued and held.file_name == log.file_name and self._file_path_of(held) == file_path
            else held
            for held in self._held
        )

    async def _refusal_of_the_upload(
        self, attempt: AzureStorageLogQueueItem, may_replace: str | None, report: _UploadReport
    ) -> bool | None:
        """None when the log was stored, else whether storage refused it because the file had changed. The error
        is not kept, since its traceback holds the frames of the upload, and with them the log, until the garbage
        collector runs"""
        try:
            with _writing_to(attempt.date_folder, may_replace, report):
                await self.async_upload_payload_to_azure_blob_storage(
                    payload=attempt.payload, file_name=attempt.file_name, cold_storage_path=attempt.cold_storage_path
                )
        except Exception as error:  # noqa: BLE001  # whatever failed the upload, the log is held for a retry
            return _another_log_was_written_since(error)
        return report.account_key_refusal

    async def async_upload_payload_to_azure_blob_storage(
        self, payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ):
        """
        Uploads the payload to Azure Blob Storage using a 3-step process:
        1. Create file resource
        2. Append data
        3. Flush the data
        """
        try:
            if self.azure_storage_account_key:
                await self.upload_to_azure_data_lake_with_azure_account_key(
                    payload=payload, file_name=file_name, cold_storage_path=cold_storage_path
                )
            else:
                # Get a valid token instead of always requesting a new one
                await self.set_valid_azure_ad_token()
                async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
                json_payload: Final = safe_dumps(payload) + "\n"  # Add newline for each log entry
                payload_bytes: Final = json_payload.encode("utf-8")
                filename: Final = cold_storage_path or self._log_file_path(
                    payload, file_name or adls_safe_file_name(payload.get("id"))
                )
                base_url = (
                    self._file_url(filename)
                    if cold_storage_path or self.use_team_prefix or self.use_key_prefix
                    else f"{self.azure_storage_dfs_endpoint}/{self.azure_storage_file_system}/{filename}"
                )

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
            may_replace: Final = _file_a_retry_may_replace.get()
            headers: Final = {
                "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
                "Content-Length": "0",
                "Authorization": f"Bearer {self.azure_auth_token}",
                **({"If-None-Match": "*"} if may_replace == _ANY_FILE else {}),
                **({"If-Match": may_replace} if may_replace not in (None, _ANY_FILE) else {}),
            }
            response: Final[httpx.Response] = await client.put(f"{base_url}?resource=file", headers=headers)
            _ = response.raise_for_status()
            _ = _report_the_file_created(dict(response.headers).get("etag"))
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
            report: Final = _report_of_the_upload.get()
            created_etag: Final = report.created_etag if report else None
            headers: Final = {
                "x-ms-version": AZURE_STORAGE_MSFT_VERSION,
                "Content-Length": "0",
                "Authorization": f"Bearer {self.azure_auth_token}",
                **({"If-Match": created_etag} if created_etag and _file_a_retry_may_replace.get() else {}),
            }
            response: Final[httpx.Response] = await client.patch(
                f"{base_url}?action=flush&position={position}", headers=headers
            )
            _ = response.raise_for_status()
            if report is not None:
                report.stored_etag = dict(response.headers).get("etag")
            verbose_logger.debug("Successfully flushed data")
        except Exception as e:
            verbose_logger.exception("Error flushing data: %s", e)
            raise

    ####### Helper methods to managing Authentication to Azure Storage #######
    ##########################################################################

    async def set_valid_azure_ad_token(self) -> None:
        """Callers share the refresh in flight, and one that gives up leaves it running for the next caller instead
        of tying up another worker thread on an identity that has not answered"""
        await asyncio.shield(self._token_refresh_in_flight())

    async def _wait_for_sign_in_once_per_request(self) -> None:
        """Once a sign-in fails, a request's reads share what is left of one sign-in wait, so a follow-up reading many
        earlier turns one by one during an Entra ID outage waits about that long in total. A read waiting on a sign-in
        that has not answered yet gets the whole wait, so a sign-in slower than the wait costs only the reads that
        gave up before it answered. A new request gets the whole wait, and so does every read once a sign-in succeeds
        again"""
        left_after_a_failure: Final = (
            None if self._last_sign_in_succeeded() else _cold_storage_sign_in_wait_left.get(None)
        )
        left: Final = _COLD_STORAGE_SIGN_IN_WAIT_SECONDS if left_after_a_failure is None else left_after_a_failure
        sign_in: Final = asyncio.shield(self._token_refresh_in_flight())
        loop: Final = asyncio.get_running_loop()
        started: Final = loop.time()
        try:
            await asyncio.wait_for(sign_in, timeout=left)
        except asyncio.TimeoutError:
            if left_after_a_failure is not None:
                _ = _cold_storage_sign_in_wait_left.set(0.0)
            raise
        except BaseException:
            _ = _cold_storage_sign_in_wait_left.set(max(left - (loop.time() - started), 0.0))
            raise
        _ = _cold_storage_sign_in_wait_left.set(None)

    def _last_sign_in_succeeded(self) -> bool:
        last: Final = self._token_refresh
        return last is not None and last.done() and not last.cancelled() and last.exception() is None

    def _token_refresh_in_flight(self) -> asyncio.Task[None]:
        running: Final = self._token_refresh
        if running is not None and not running.done():
            return running
        started: Final = asyncio.create_task(self._refresh_azure_ad_token())
        started.add_done_callback(_read_refresh_failure)
        self._token_refresh = started
        return started

    async def _refresh_azure_ad_token(self) -> None:
        """
        Sets self.azure_auth_token to a valid Azure AD token, refreshing if necessary

        Without a service principal configured, the credential chain provider is read every
        time; it caches internally and refreshes against the token's real expiry. The read runs
        in a worker thread because the chain walk (IMDS probe, CLI subprocess) is blocking
        """
        if self.tenant_id is None and self.client_id is None and self.client_secret is None:
            token_provider: Final = self._build_credential_chain_token_provider()
            self.azure_auth_token = await asyncio.to_thread(token_provider)
            return

        # Check if token needs refresh
        if self._azure_ad_token_is_expired() or self.azure_auth_token is None:
            verbose_logger.debug("Azure AD token needs refresh")
            self.azure_auth_token = await asyncio.to_thread(
                self.get_azure_ad_token_from_azure_storage,
                tenant_id=self.tenant_id,
                client_id=self.client_id,
                client_secret=self.client_secret,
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
            account_url=self.azure_storage_dfs_endpoint, credential=self.azure_storage_account_key
        )

    def _read_client(self) -> _DataLakeServiceClient:
        """The client Logs page reads share, apart from the one uploads replace every hour"""
        if self._read_service_client is None:
            self._read_service_client = self._new_service_client()
        return self._read_service_client

    async def get_service_client(self) -> _DataLakeServiceClient:
        """The client uploads share, replaced once it is an hour old"""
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
        self, payload: StandardLoggingPayload, file_name: str | None = None, cold_storage_path: str | None = None
    ):
        """
        Uploads the payload to Azure Data Lake using the Azure SDK

        This is used when Azure Storage Account Key is set - Azure Storage Account Key does not work directly with Azure Rest API
        """

        try:
            file_path: Final = cold_storage_path or self._log_file_path(
                payload, file_name or adls_safe_file_name(payload.get("id"))
            )
            await self._upload_bytes_with_account_key(file_path=file_path, content=safe_dumps(payload).encode("utf-8"))
            verbose_logger.debug("Successfully uploaded and wrote to %s", file_path)

        except Exception as e:
            verbose_logger.exception("Error occurred: %s", e)
            report: Final = _report_of_the_upload.get()
            if report is not None:
                report.account_key_refusal = _another_log_was_written_since(e)

    async def _upload_bytes_with_account_key(self, file_path: str, content: bytes) -> None:
        service_client: Final = await self.get_service_client()
        file_client: Final = service_client.get_file_system_client(
            file_system=self.azure_storage_file_system
        ).get_file_client(file_path)
        from azure.core import MatchConditions

        may_replace: Final = _file_a_retry_may_replace.get()
        created: Final = await (
            file_client.create_file()
            if may_replace is None
            else file_client.create_file(match_condition=MatchConditions.IfMissing)
            if may_replace == _ANY_FILE
            else file_client.create_file(etag=may_replace, match_condition=MatchConditions.IfNotModified)
        )
        etag: Final = _report_the_file_created((as_str_mapping(created) or {}).get("etag"))
        await file_client.append_data(data=content, offset=0, length=len(content))
        flushed: Final = await (
            file_client.flush_data(position=len(content), offset=0)
            if may_replace is None or etag is None
            else file_client.flush_data(
                position=len(content), offset=0, etag=etag, match_condition=MatchConditions.IfNotModified
            )
        )
        report: Final = _report_of_the_upload.get()
        stored_etag: Final = (as_str_mapping(flushed) or {}).get("etag")
        if report is not None and isinstance(stored_etag, str):
            report.stored_etag = stored_etag
