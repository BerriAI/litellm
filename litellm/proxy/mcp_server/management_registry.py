from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from litellm.litellm_core_utils.url_utils import SSRFError
from litellm.proxy._types import (
    MCPApprovalStatus,
    NewMCPServerRequest,
    SpecialMCPServerName,
    SpecialMCPServerNames,
    UpdateMCPServerRequest,
)
from litellm.proxy.mcp_server.management_egress import DELEGATED_EGRESS_KEY, resolve_management_destination
from litellm.proxy.mcp_server.utils import LITELLM_MCP_SERVER_NAME, normalize_server_name, validate_mcp_server_name

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPServerTable

_Name: TypeAlias = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_ -]+$")]
_Description: TypeAlias = Annotated[str, Field(max_length=2000)]
_Tool: TypeAlias = Annotated[str, Field(min_length=1, max_length=256)]
_Tools: TypeAlias = Annotated[tuple[_Tool, ...], Field(max_length=200)]
_Timeout: TypeAlias = Annotated[float, Field(gt=0, le=60)]
_Concurrency: TypeAlias = Annotated[int, Field(ge=1, le=100)]
_Rate: TypeAlias = Annotated[int, Field(ge=1, le=6000)]
_RESERVED: Final = frozenset(
    normalize_server_name(name).lower()
    for name in (
        LITELLM_MCP_SERVER_NAME,
        *(n.value for n in SpecialMCPServerName),
        *(n.value for n in SpecialMCPServerNames),
    )
)


class DelegatedServerFields(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    server_name: _Name | None = None
    alias: _Name | None = None
    description: _Description | None = None
    allowed_tools: _Tools | None = None
    timeout: _Timeout | None = None
    max_concurrent_requests: _Concurrency | None = None
    rpm: _Rate | None = None

    @field_validator("allowed_tools")
    @classmethod
    def _explicit_tools(cls, tools: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if tools and "*" in tools:
            raise ValueError("An explicit tool list cannot include a wildcard")
        return tools


class DelegatedServerCreate(DelegatedServerFields):
    server_name: _Name
    url: Annotated[str, Field(min_length=1, max_length=2048)]
    transport: Literal["http", "sse"] = "http"


class DelegatedServerUpdate(DelegatedServerFields):
    server_id: _Name


class _ImportedConnector(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: _Name | None = None
    type: Literal["http", "streamable-http", "sse", "url", "streamable_http"] | None = None
    description: _Description | None = None
    url: str


_IMPORT_MAPPING: Final = TypeAdapter(Mapping[str, object])
_IMPORT_ENTRIES: Final = TypeAdapter(tuple[object, ...])


def delegated_import_entries(data: object) -> tuple[tuple[str | None, object], ...]:
    try:
        body: Final = _IMPORT_MAPPING.validate_python(data)
        if len(body) != 1 or not ("mcp_servers" in body or "mcpServers" in body):
            raise ValueError("Expected one import collection")
        entries: Final = body.get("mcp_servers", body.get("mcpServers"))
        if isinstance(entries, Mapping):
            return tuple(_IMPORT_MAPPING.validate_python(entries).items())
        return tuple((None, entry) for entry in _IMPORT_ENTRIES.validate_python(entries))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid MCP connector import") from exc


async def delegated_import_entry(name: str | None, data: object, protected: frozenset[str]) -> NewMCPServerRequest:
    connector: Final = _ImportedConnector.model_validate(data)
    label: Final = name or connector.name
    return await delegated_create(
        {
            "server_name": normalize_server_name(label) if label else None,
            "description": connector.description,
            "transport": "sse" if connector.type == "sse" else "http",
            "url": connector.url,
        },
        protected,
    )


def _identifiers(names: tuple[str | None, ...], protected: frozenset[str]) -> None:
    for name in names:
        if not name:
            continue
        if normalize_server_name(name).lower() in protected | _RESERVED:
            raise HTTPException(status_code=403, detail="MCP server identifier is protected")
        validate_mcp_server_name(name, raise_http_exception=True)


async def require_management_destination(url: str | None) -> None:
    if url is None:
        raise HTTPException(status_code=403, detail="MCP destination is not approved")
    try:
        await resolve_management_destination(url)
    except (SSRFError, ValueError, TimeoutError) as exc:
        raise HTTPException(status_code=403, detail="MCP destination is not approved") from exc


async def delegated_create(data: object, protected: frozenset[str]) -> NewMCPServerRequest:
    try:
        payload: Final = DelegatedServerCreate.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="Invalid delegated MCP server fields") from exc
    _identifiers((payload.server_name, payload.alias), protected)
    await require_management_destination(payload.url)
    return NewMCPServerRequest.model_validate(
        {
            **payload.model_dump(exclude_none=True),
            "alias": normalize_server_name(payload.alias or payload.server_name),
            "approval_status": MCPApprovalStatus.active,
            "available_on_public_internet": False,
            "allow_all_keys": False,
            "mcp_info": {DELEGATED_EGRESS_KEY: True},
        }
    )


def delegated_update(data: object, protected: frozenset[str]) -> UpdateMCPServerRequest:
    try:
        payload: Final = DelegatedServerUpdate.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="Invalid delegated MCP server fields") from exc
    _identifiers((payload.server_name, payload.alias), protected)
    alias: Final = {"alias": normalize_server_name(payload.alias)} if payload.alias else {}
    return UpdateMCPServerRequest.model_validate(
        {**payload.model_dump(exclude_unset=True), **alias, "mcp_info": {DELEGATED_EGRESS_KEY: True}}
    )


def require_unprotected_server(row: "LiteLLM_MCPServerTable", protected: frozenset[str]) -> None:
    identifiers: Final = (row.server_id, row.server_name, row.alias)
    if any(name and normalize_server_name(name).lower() in protected | _RESERVED for name in identifiers):
        raise HTTPException(status_code=403, detail="MCP server identifier is protected")


def _populated(value: object) -> bool:
    return bool(value) and value not in ("{}", "[]", "null")


async def require_eligible_remote_server(
    row: "LiteLLM_MCPServerTable", protected: frozenset[str], *, status: MCPApprovalStatus
) -> None:
    require_unprotected_server(row, protected)
    if row.transport not in ("http", "sse") or row.auth_type not in (None, "none"):
        raise HTTPException(status_code=403, detail="MCP server is not eligible")
    if row.approval_status != status or row.available_on_public_internet or row.allow_all_keys:
        raise HTTPException(status_code=403, detail="MCP server is not eligible")
    privileged: Final = (
        row.credentials,
        row.static_headers,
        row.extra_headers,
        row.env_vars,
        row.command,
        row.args,
        row.env,
        row.is_byok,
        row.oauth_passthrough,
        row.delegate_auth_to_upstream,
        row.dcr_bridge,
        row.per_server_oauth_discovery,
        row.issuer,
        row.authorization_url,
        row.registration_url,
        row.token_url,
        row.oauth2_flow,
        row.token_exchange_endpoint,
        row.token_exchange_profile,
        row.audience,
        row.subject_token_type,
        row.events,
        row.spec_path,
        row.pinned_tools,
    )
    if any(map(_populated, privileged)):
        raise HTTPException(status_code=403, detail="MCP server is not eligible")
    if _populated(row.mcp_info):
        try:
            info: Final = (
                _IMPORT_MAPPING.validate_json(row.mcp_info)
                if isinstance(row.mcp_info, str)
                else _IMPORT_MAPPING.validate_python(row.mcp_info)
            )
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="MCP server is not eligible") from exc
        if info != {DELEGATED_EGRESS_KEY: True}:
            raise HTTPException(status_code=403, detail="MCP server is not eligible")
    await require_management_destination(row.url)


def require_narrower_tools(row: "LiteLLM_MCPServerTable", update: UpdateMCPServerRequest) -> None:
    if "allowed_tools" not in update.model_fields_set or not row.allowed_tools or "*" in row.allowed_tools:
        return
    proposed: Final = update.allowed_tools
    if not proposed or not frozenset(proposed).issubset(row.allowed_tools):
        raise HTTPException(status_code=403, detail="MCP tool access may only be narrowed")
