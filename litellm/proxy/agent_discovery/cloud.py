import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from importlib import import_module
from typing import Final, Protocol, runtime_checkable
from urllib.parse import urlencode

import httpx
from pydantic import TypeAdapter

from .contracts import (
    DiscoverySource,
    FoundryObjects,
    Page,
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


_RECORD: Final = TypeAdapter(Mapping[str, object])


class Reader:
    def __init__(self, source: DiscoverySource, authorize: Callable[[], None] = lambda: None) -> None:
        self.source = source
        self.authorize = authorize
        self._foundry_objects = FoundryObjects()

    def read_page(self, cursor: str | None) -> Page:
        if self.source.provider == "azure_foundry":
            return parse(self.source, cursor, _foundry(self.source, cursor, self.authorize), self._foundry_objects)
        return parse(self.source, cursor, _vertex(self.source, cursor, self.authorize))
