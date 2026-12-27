import json
import os
import re
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Final, Protocol, runtime_checkable
from urllib.parse import urlencode

import httpx2 as httpx

from .agentcore import read_agentcore
from .contracts import DiscoverySource, Page, ScopeMismatch
from .pages import FoundryObjects, check_vertex_project, parse, unique_fields
from .replies import RECORD, Retryable, TooLarge, response_payload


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
            return RECORD.validate_python(
                json.loads(response_payload(response), object_pairs_hook=unique_fields), strict=True
            )
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as error:
        raise Retryable(0) from error
    except httpx.TimeoutException:
        raise TimeoutError from None
    except httpx.HTTPError:
        raise OSError from None


def _no_such_host(error: BaseException | None) -> bool:
    while error is not None and not isinstance(error, socket.gaierror):
        error = error.__cause__ or error.__context__  # rebind-ok: walks the chain of causes
    return isinstance(error, socket.gaierror) and error.errno == socket.EAI_NONAME


def _foundry(source: DiscoverySource, cursor: str | None) -> object:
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
    reply: Final = _post_token(
        f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
        {"Content-Type": "application/x-www-form-urlencoded"},
        form,
    )
    token: Final = RECORD.validate_json(reply.data).get("access_token")
    if not isinstance(token, str) or not token.strip():
        raise PermissionError
    url: Final = f"https://{source.account}.services.ai.azure.com/api/projects/{source.project}/agents"
    params: Final = {"api-version": "v1", **({"after": cursor} if cursor else {})}
    try:
        return _get(url, {**params, "limit": "100"}, token)
    except TooLarge:
        return _get(url, {**params, "limit": "1"}, token)
    except Retryable as error:
        # The account names the host. A wrong scope is retried on schedule, so a private DNS fault still heals.
        if _no_such_host(error.__cause__):
            raise ScopeMismatch from None
        raise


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
        raise Retryable(0) from None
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
    def from_service_account_info(self, info: object, *, scopes: tuple[str, ...]) -> object: ...


def _vertex(source: DiscoverySource, cursor: str | None) -> object:
    from google.auth.exceptions import DefaultCredentialsError, RefreshError

    factory: Final[object] = getattr(import_module("google.oauth2.service_account"), "Credentials", None)
    if not isinstance(factory, _ServiceAccounts):
        raise TypeError("Missing Google credentials")
    try:
        credentials: Final = factory.from_service_account_info(
            json.loads(os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"]),
            scopes=("https://www.googleapis.com/auth/cloud-platform",),
        )
        if not isinstance(credentials, _Credentials):
            raise PermissionError
        credentials.refresh(refresh_vertex_token)
    except (DefaultCredentialsError, RefreshError):
        raise PermissionError("identity provider denied refresh") from None
    token: Final = credentials.token
    if not isinstance(token, str) or not token.strip():
        raise PermissionError("missing token")
    project: Final = _get(f"https://cloudresourcemanager.googleapis.com/v3/projects/{source.project}", {}, token)
    check_vertex_project(source, project)
    url: Final = (
        f"https://{source.region}-aiplatform.googleapis.com/v1/projects/{source.project}"
        f"/locations/{source.region}/reasoningEngines"
    )
    params: Final = {"pageSize": "100", **({"pageToken": cursor} if cursor else {})}
    try:
        return _get(url, params, token)
    except TooLarge:
        return _get(url, {**params, "pageSize": "1"}, token)


class Reader:
    def __init__(self, source: DiscoverySource) -> None:
        self.source = source
        self._runtime_ids = frozenset[str]()
        self._foundry_objects = FoundryObjects()

    def read_page(self, cursor: str | None) -> Page:
        if self.source.provider == "aws_agentcore":
            page, ids = read_agentcore(self.source, cursor)
            if not self._runtime_ids.isdisjoint(ids):
                raise ValueError("duplicate runtime")
            self._runtime_ids |= ids
            return page
        if self.source.provider == "azure_foundry":
            return parse(self.source, cursor, _foundry(self.source, cursor), self._foundry_objects)
        return parse(self.source, cursor, _vertex(self.source, cursor))
