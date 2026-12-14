import json
import math
import time
from collections.abc import Mapping
from contextlib import closing
from email.utils import parsedate_to_datetime
from importlib import import_module
from typing import Final, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .contracts import Page, Source, parse, unique_fields

LIMIT: Final = 2 * 1024 * 1024


class Retryable(OSError):
    def __init__(self, delay: str) -> None:
        self.retry_after = _retry_seconds(delay.strip())


class Throttled(Retryable):
    pass


def _retry_seconds(delay: str) -> int:
    if delay.isascii() and delay.isdigit():
        digits: Final = delay.lstrip("0") or "0"
        return min(int(digits), 2**31 - 1) if len(digits) <= 10 else 2**31 - 1
    try:
        return max(0, math.ceil(parsedate_to_datetime(delay).timestamp() - time.time()))
    except (ValueError, TypeError, OverflowError, OSError):
        return 60


class _TooLarge(ValueError):
    pass


def _get(url: str, params: Mapping[str, str], token: str) -> object:
    try:
        with httpx.stream(
            "GET",
            url,
            params=params,
            headers={"Authorization": "Bearer " + token},
            timeout=httpx.Timeout(4, connect=2),
            follow_redirects=False,
        ) as response:
            if response.status_code in (401, 403):
                raise PermissionError
            if response.status_code == 429:
                raise Throttled(response.headers.get("Retry-After", "60"))
            if response.status_code == 408 or response.status_code >= 500:
                raise Retryable(response.headers.get("Retry-After", "0"))
            if response.status_code != 200:
                raise ValueError("unexpected listing response")
            payload: Final = bytearray()
            for chunk in response.iter_bytes(65536):
                if len(payload) + len(chunk) > LIMIT:
                    raise _TooLarge("discovery response too large")
                payload.extend(chunk)
            return json.loads(payload, object_pairs_hook=unique_fields)
    except httpx.HTTPError:
        raise OSError from None


def _foundry(source: Source, cursor: str | None) -> object:
    from azure.core.exceptions import ClientAuthenticationError
    from azure.identity import DefaultAzureCredential

    url: Final = f"https://{source.account}.services.ai.azure.com/api/projects/{source.project}/agents"
    params: Final = {"api-version": "v1", **({"after": cursor} if cursor else {})}
    with DefaultAzureCredential(exclude_interactive_browser_credential=True) as identity:
        try:
            token: Final = identity.get_token("https://ai.azure.com/.default")
        except ClientAuthenticationError:
            raise PermissionError("identity provider denied access") from None
        try:
            return _get(url, {**params, "limit": "100"}, token.token)
        except _TooLarge:
            return _get(url, {**params, "limit": "1"}, token.token)


def _vertex(source: Source, cursor: str | None) -> object:
    google_auth: Final = import_module("google.auth")
    from google.auth.transport.requests import Request

    try:
        credentials, _ = google_auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        credentials.refresh(Request())
    except google_auth.exceptions.DefaultCredentialsError:
        raise PermissionError("no default identity") from None
    except google_auth.exceptions.RefreshError as error:
        if error.retryable:
            raise OSError("identity provider unavailable") from None
        raise PermissionError("identity provider denied refresh") from None
    url: Final = (
        f"https://{source.region}-aiplatform.googleapis.com/v1/projects/{source.project}"
        f"/locations/{source.region}/reasoningEngines"
    )
    params: Final = {"pageSize": "100", **({"pageToken": cursor} if cursor else {})}
    try:
        return _get(url, params, credentials.token)
    except _TooLarge:
        return _get(url, {**params, "pageSize": "1"}, credentials.token)


def _credentials(source: Source, config: object) -> Mapping[str, str]:
    boto3: Final = import_module("boto3")

    if not source.role_arn:
        return {}
    with closing(boto3.client("sts", region_name=source.region, config=config)) as sts:
        role: Final = sts.assume_role(RoleArn=source.role_arn, RoleSessionName="litellm-discovery")["Credentials"]
        return {
            "aws_access_key_id": role["AccessKeyId"],
            "aws_secret_access_key": role["SecretAccessKey"],
            "aws_session_token": role["SessionToken"],
        }


def _agentcore(source: Source, cursor: str | None) -> object:
    boto3: Final = import_module("boto3")
    from botocore.config import Config
    from botocore.exceptions import ClientError

    config: Final = Config(connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 1})
    try:
        credentials: Final = _credentials(source, config)
        with closing(
            boto3.client("bedrock-agentcore-control", region_name=source.region, config=config, **credentials)
        ) as client:
            return _runtimes(client, cursor)
    except ClientError as error:
        metadata: Final = error.response.get("ResponseMetadata", {})
        status: Final = metadata.get("HTTPStatusCode")
        if status in (401, 403) or error.response.get("Error", {}).get("Code") == "AccessDeniedException":
            raise PermissionError from None
        if status == 429 or error.response.get("Error", {}).get("Code") == "ThrottlingException":
            raise Throttled(metadata.get("HTTPHeaders", {}).get("retry-after", "")) from None
        if status and 400 <= status < 500 and status != 408:
            raise ValueError("invalid AgentCore request") from None
        raise Retryable(metadata.get("HTTPHeaders", {}).get("retry-after", "0")) from None


class _AgentCore(Protocol):
    def list_agent_runtimes(self, *, maxResults: int, nextToken: str = ...) -> object: ...
    def get_agent_runtime(self, *, agentRuntimeId: str, agentRuntimeVersion: str) -> object: ...


class _Runtime(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    agentRuntimeId: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,99}-[a-zA-Z0-9]{10}$")
    agentRuntimeVersion: str = Field(pattern=r"^[1-9][0-9]{0,4}$")
    agentRuntimeName: str | None = None


_RECORD: Final = TypeAdapter(Mapping[str, object])
_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _supported(client: _AgentCore, row: _Runtime) -> bool:
    identity: Final = row.agentRuntimeId
    version: Final = row.agentRuntimeVersion
    detail: Final = _RECORD.validate_python(
        client.get_agent_runtime(agentRuntimeId=identity, agentRuntimeVersion=version)
    )
    if "error" in detail or (detail.get("agentRuntimeId"), detail.get("agentRuntimeVersion")) != (identity, version):
        raise ValueError("runtime changed during discovery")
    config: Final = detail.get("protocolConfiguration")
    protocol: Final = _RECORD.validate_python(config).get("serverProtocol") if config else None
    if protocol == "MCP":
        return False
    if protocol not in ("HTTP", "A2A", "AGUI"):
        raise ValueError("unknown agent runtime protocol")
    return True


def _runtimes(client: _AgentCore, cursor: str | None) -> object:
    params: Final = {"nextToken": cursor} if cursor else {}
    listing: Final = _RECORD.validate_python(client.list_agent_runtimes(maxResults=4, **params))
    raw: Final = listing.get("agentRuntimes")
    if "error" in listing or not isinstance(raw, list):
        raise ValueError("invalid runtime listing")
    try:
        rows: Final = _ROWS.validate_python(raw)
        if len(rows) > 4 or any("error" in row for row in rows):
            raise ValueError("invalid runtime listing")
        entries: Final = tuple(_Runtime.model_validate(row) for row in rows)
    except ValidationError as exc:
        raise ValueError("invalid runtime row") from exc
    agents: Final = [row.model_dump() for row in entries if _supported(client, row)]
    return {"agentRuntimes": agents, "nextToken": listing.get("nextToken")}


def read_page(source: Source, cursor: str | None) -> Page:
    reader: Final = {"vertex_ai": _vertex, "azure_foundry": _foundry, "aws_agentcore": _agentcore}[source.provider]
    return parse(source, cursor, reader(source, cursor))
