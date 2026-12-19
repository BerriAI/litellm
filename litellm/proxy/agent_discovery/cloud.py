import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from importlib import import_module
from typing import Final, Protocol, runtime_checkable
from urllib.parse import urlencode

import httpx
from pydantic import TypeAdapter, ValidationError

from .contracts import (
    AgentCoreRuntime,
    DiscoverySource,
    FoundryObjects,
    Page,
    ScopeMismatch,
    check_vertex_project,
    parse,
    unique_fields,
)

# A full page of 100 agents fits while their definitions average 80 KB.
LIMIT: Final = 8 * 1024 * 1024
# Twelve decimal seconds digits cover every representable UTC deadline.
MAX_WAIT_SECONDS: Final = 999_999_999_999


class Retryable(OSError):
    def __init__(self, delay: str) -> None:
        self.retry_after = _retry_seconds(delay)


class Throttled(Retryable):
    pass


def _retry_seconds(raw_delay: str) -> int:
    delay: Final = raw_delay.strip()
    if delay.isascii() and delay.isdigit():
        digits: Final = delay.lstrip("0") or "0"
        return int(digits) if len(digits) <= 12 else MAX_WAIT_SECONDS
    try:
        parsed: Final = parsedate_to_datetime(delay)
        deadline: Final = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        return max(0, math.ceil(deadline.timestamp() - time.time()))
    except (ValueError, TypeError, OverflowError, OSError):
        return 60


class _TooLarge(ValueError):
    pass


def response_payload(response: httpx.Response) -> bytes:
    if response.status_code in (401, 403):
        raise PermissionError
    if response.status_code == 429:
        raise Throttled(response.headers.get("Retry-After") or "60")
    if response.status_code == 408 or response.status_code >= 500:
        raise Retryable(response.headers.get("Retry-After") or "0")
    if response.status_code != 200:
        raise ValueError("unexpected listing response")
    payload: Final = bytearray()
    for chunk in response.iter_bytes(65536):
        if len(payload) + len(chunk) > LIMIT:
            raise _TooLarge("discovery response too large")
        payload.extend(chunk)
    return bytes(payload)


def _get(url: str, params: Mapping[str, str], token: str) -> Mapping[str, object]:
    try:
        with httpx.stream(
            "GET",
            url,
            params=params,
            headers={"Authorization": "Bearer " + token},
            timeout=httpx.Timeout(4, connect=2),
            follow_redirects=False,
        ) as response:
            return _RECORD.validate_python(
                json.loads(response_payload(response), object_pairs_hook=unique_fields), strict=True
            )
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
        raise Retryable("0") from None
    except httpx.TimeoutException:
        raise TimeoutError from None
    except httpx.HTTPError:
        raise OSError from None


def _foundry(source: DiscoverySource, cursor: str | None, authorize: Callable[[], None]) -> object:
    tenant: Final = os.environ["AZURE_TENANT_ID"]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", tenant):
        raise PermissionError
    form: Final = urlencode(
        {
            "grant_type": "client_credentials",
            "client_id": os.environ["AZURE_CLIENT_ID"],
            "client_secret": os.environ["AZURE_CLIENT_SECRET"],
            "scope": "https://ai.azure.com/.default",
        }
    ).encode()
    authorize()
    reply: Final = _post_token(
        f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
        {"Content-Type": "application/x-www-form-urlencoded"},
        form,
    )
    token: Final = _RECORD.validate_json(reply.data).get("access_token")
    if not isinstance(token, str) or not token.strip():
        raise PermissionError
    url: Final = f"https://{source.account}.services.ai.azure.com/api/projects/{source.project}/agents"
    params: Final = {"api-version": "v1", **({"after": cursor} if cursor else {})}
    authorize()
    try:
        return _get(url, {**params, "limit": "100"}, token)
    except _TooLarge:
        authorize()
        return _get(url, {**params, "limit": "1"}, token)


@dataclass(frozen=True)
class _RefreshResponse:
    data: bytes
    status: int


def refresh_vertex_token(url: str, method: str, headers: Mapping[str, str], body: bytes) -> _RefreshResponse:
    if url != "https://oauth2.googleapis.com/token" or method != "POST":
        raise PermissionError
    return _post_token(url, headers, body)


def _post_token(url: str, headers: Mapping[str, str], body: bytes) -> _RefreshResponse:
    try:
        with httpx.stream("POST", url, headers=headers, content=body, timeout=4, follow_redirects=False) as response:
            if response.status_code == 400:
                raise PermissionError
            return _RefreshResponse(response_payload(response), response.status_code)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
        raise Retryable("0") from None
    except httpx.TimeoutException:
        raise TimeoutError from None
    except httpx.HTTPError:
        raise OSError from None


@runtime_checkable
class _Credentials(Protocol):
    token: object

    def refresh(self, request: object) -> None: ...


@runtime_checkable
class _ServiceAccounts(Protocol):
    def from_service_account_file(self, filename: str, *, scopes: tuple[str, ...]) -> object: ...


def _vertex(source: DiscoverySource, cursor: str | None, authorize: Callable[[], None]) -> object:
    from google.auth.exceptions import DefaultCredentialsError, RefreshError

    factory: Final[object] = getattr(import_module("google.oauth2.service_account"), "Credentials", None)
    if not isinstance(factory, _ServiceAccounts):
        raise TypeError("Missing Google credentials")
    try:
        credentials: Final = factory.from_service_account_file(
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"],
            scopes=("https://www.googleapis.com/auth/cloud-platform",),
        )
        if not isinstance(credentials, _Credentials):
            raise PermissionError
        authorize()
        credentials.refresh(refresh_vertex_token)
    except (DefaultCredentialsError, RefreshError):
        raise PermissionError("identity provider denied refresh") from None
    token: Final = credentials.token
    if not isinstance(token, str) or not token.strip():
        raise PermissionError("missing token")
    authorize()
    project: Final = _get(f"https://cloudresourcemanager.googleapis.com/v3/projects/{source.project}", {}, token)
    check_vertex_project(source, project)
    url: Final = (
        f"https://{source.region}-aiplatform.googleapis.com/v1/projects/{source.project}"
        f"/locations/{source.region}/reasoningEngines"
    )
    params: Final = {"pageSize": "100", **({"pageToken": cursor} if cursor else {})}
    authorize()
    try:
        return _get(url, params, token)
    except _TooLarge:
        authorize()
        return _get(url, {**params, "pageSize": "1"}, token)


@runtime_checkable
class _STS(Protocol):
    def get_caller_identity(self) -> object: ...
    def close(self) -> None: ...


@runtime_checkable
class _Session(Protocol):
    def client(self, service_name: str, *, region_name: str | None, config: object) -> object: ...


def _aws_delay(headers: Mapping[str, object], default: str) -> str:
    milliseconds: Final = str(headers.get("x-amz-retry-after", "")).strip()
    if not milliseconds.isascii() or not milliseconds.isdigit():
        return str(headers.get("retry-after", default))
    digits: Final = milliseconds.lstrip("0") or "0"
    seconds: Final = (int(digits) + 999) // 1000 if len(digits) <= 15 else MAX_WAIT_SECONDS
    return str(max(seconds, _retry_seconds(str(headers.get("retry-after", "0")))))


def _agentcore(
    source: DiscoverySource, cursor: str | None, authorize: Callable[[], None]
) -> tuple[Page, frozenset[str]]:
    boto3: Final = import_module("boto3")
    from botocore.config import Config
    from botocore.exceptions import ClientError, ConnectTimeoutError, HTTPClientError, ReadTimeoutError
    from botocore.exceptions import ConnectionError as AWSConnectionError
    from botocore.retries.standard import RetryContext, ThrottledRetryableChecker

    if not isinstance(boto3, _Session):
        raise TypeError("Missing AWS client")
    config: Final = Config(connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 1})
    try:
        identity: Final = boto3.client("sts", region_name=source.region, config=config)
        if not isinstance(identity, _STS):
            raise TypeError("Missing STS")
        with closing(identity) as sts:
            authorize()
            if _aws_response(sts.get_caller_identity()).get("Account") != source.account:
                raise ScopeMismatch
        runtime: Final = boto3.client("bedrock-agentcore-control", region_name=source.region, config=config)
        if not isinstance(runtime, _AgentCore):
            raise TypeError("Missing AgentCore")
        with closing(runtime) as client:
            authorize()
            return list_runtimes(client, cursor, source, authorize)
    except ReadTimeoutError:
        raise TimeoutError from None
    except (AWSConnectionError, ConnectTimeoutError):
        raise Retryable("0") from None
    except HTTPClientError:
        raise OSError from None
    except ClientError as error:
        metadata: Final = _RECORD.validate_python(error.response.get("ResponseMetadata", {}))
        status: Final = metadata.get("HTTPStatusCode")
        code: Final = _RECORD.validate_python(error.response.get("Error", {})).get("Code")
        headers: Final = _RECORD.validate_python(metadata.get("HTTPHeaders", {}))
        if status in (401, 403) or code == "AccessDeniedException":
            raise PermissionError from None
        context: Final = RetryContext(attempt_number=1, parsed_response=error.response)
        if status == 429 or ThrottledRetryableChecker().is_retryable(context):
            raise Throttled(_aws_delay(headers, "60")) from None
        if isinstance(status, int) and 400 <= status < 500 and status != 408:
            raise ValueError("invalid AgentCore request") from None
        raise Retryable(_aws_delay(headers, "0")) from None


@runtime_checkable
class _AgentCore(Protocol):
    def close(self) -> None: ...
    def list_agent_runtimes(self, *, maxResults: int, nextToken: str = ...) -> object: ...
    def get_agent_runtime(self, *, agentRuntimeId: str, agentRuntimeVersion: str) -> object: ...


_RECORD: Final = TypeAdapter(Mapping[str, object])
_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _aws_response(response: object) -> Mapping[str, object]:
    record: Final = _RECORD.validate_python(response)
    metadata: Final = _RECORD.validate_python(record.get("ResponseMetadata"))
    if metadata.get("HTTPStatusCode") != 200:
        raise ValueError("unexpected AWS status")
    return record


def _supported(client: _AgentCore, row: AgentCoreRuntime, authorize: Callable[[], None]) -> bool:
    identity: Final = row.agentRuntimeId
    version: Final = row.agentRuntimeVersion
    authorize()
    detail: Final = _aws_response(client.get_agent_runtime(agentRuntimeId=identity, agentRuntimeVersion=version))
    if (
        "error" in detail
        or (detail.get("agentRuntimeArn"), detail.get("agentRuntimeName"))
        != (row.agentRuntimeArn, row.agentRuntimeName)
        or (detail.get("agentRuntimeId"), detail.get("agentRuntimeVersion")) != (identity, version)
    ):
        raise ValueError("runtime changed during discovery")
    config: Final = detail.get("protocolConfiguration")
    protocol: Final = (
        _RECORD.validate_python(config).get("serverProtocol") if "protocolConfiguration" in detail else "HTTP"
    )
    if protocol == "MCP":
        return False
    if protocol not in ("HTTP", "A2A", "AGUI"):
        raise ValueError("unknown agent runtime protocol")
    return True


def list_runtimes(
    client: _AgentCore, cursor: str | None, source: DiscoverySource, authorize: Callable[[], None] = lambda: None
) -> tuple[Page, frozenset[str]]:
    params: Final = {"nextToken": cursor} if cursor else {}
    listing: Final = _aws_response(client.list_agent_runtimes(maxResults=4, **params))
    raw: Final = listing.get("agentRuntimes")
    if "error" in listing or not isinstance(raw, list):
        raise ValueError("invalid runtime listing")
    try:
        rows: Final = _ROWS.validate_python(raw)
        if len(rows) > 4 or any("error" in row for row in rows):
            raise ValueError("invalid runtime listing")
        entries: Final = tuple(AgentCoreRuntime.model_validate(row) for row in rows)
    except ValidationError as exc:
        raise ValueError("invalid runtime row") from exc
    for entry in entries:
        entry.check_scope(source)
    ids: Final = frozenset(row.agentRuntimeId for row in entries)
    if len(ids) != len(entries):
        raise ValueError("duplicate runtime")
    agents: Final = [row.model_dump() for row in entries if _supported(client, row, authorize)]
    page: Final = parse(source, cursor, {"agentRuntimes": agents, "nextToken": listing.get("nextToken")})
    return page, ids


class Reader:
    def __init__(self, source: DiscoverySource, authorize: Callable[[], None] = lambda: None) -> None:
        self.source = source
        self.authorize = authorize
        self._runtime_ids = frozenset[str]()
        self._foundry_objects = FoundryObjects()

    def read_page(self, cursor: str | None) -> Page:
        if self.source.provider == "aws_agentcore":
            page, ids = _agentcore(self.source, cursor, self.authorize)
            if not self._runtime_ids.isdisjoint(ids):
                raise ValueError("duplicate runtime")
            self._runtime_ids |= ids
            return page
        if self.source.provider == "azure_foundry":
            return parse(self.source, cursor, _foundry(self.source, cursor, self.authorize), self._foundry_objects)
        return parse(self.source, cursor, _vertex(self.source, cursor, self.authorize))
