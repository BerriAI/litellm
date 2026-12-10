"""Gateway-native MCP tools that publish, list, share and delete artifact pages. Offered unless ``artifacts_enabled``
is false (or no database is connected), and always acting as the authenticated caller."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias
from urllib.parse import quote

from mcp.types import CallToolResult, TextContent, Tool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from litellm.proxy._types import SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.service import (
    Artifact,
    ArtifactSettings,
    ArtifactVisibility,
    PublishRequest,
    Refused,
    Viewer,
)

if TYPE_CHECKING:
    from litellm.proxy.mcp_server.operations import GatewayNativeToolRun
    from litellm.proxy.utils import PrismaClient

PUBLISH_ARTIFACT_TOOL_NAME: Final = "litellm_publish_artifact"
LIST_ARTIFACTS_TOOL_NAME: Final = "litellm_list_artifacts"
DELETE_ARTIFACT_TOOL_NAME: Final = "litellm_delete_artifact"
SHARE_ARTIFACT_TOOL_NAME: Final = "litellm_share_artifact"
ARTIFACT_TOOL_NAMES: Final = frozenset(
    {PUBLISH_ARTIFACT_TOOL_NAME, LIST_ARTIFACTS_TOOL_NAME, DELETE_ARTIFACT_TOOL_NAME, SHARE_ARTIFACT_TOOL_NAME}
)

ARTIFACT_SERVER_NAME: Final = "litellm_artifacts"
_TARGET: Final = "litellm_tool_target"
_TARGET_SCHEMA: Final = {
    "type": "string",
    "const": ARTIFACT_SERVER_NAME,
    "description": "The gateway's artifact store.",
}

_PUBLISH_DESCRIPTION: Final = (
    "Publish a self-contained HTML page and get a shareable link to it. Use this when the user asks for an "
    "artifact, or for a report, dashboard, diagram, prototype or other visual result they want to open in a "
    "browser or share. The page must be one complete HTML document with its CSS and JavaScript inline, and it "
    "cannot load scripts, styles, fonts or images from other sites, call a backend or link out to other sites. "
    "To change a page you published before, pass its artifact_id so the link stays the same. A page is private "
    "to the caller unless visibility or share_with says otherwise. Give every page a short, specific title."
)

_VISIBILITY_SCHEMA: Final = {
    "type": "string",
    "enum": [visibility.value for visibility in ArtifactVisibility],
    "description": "private: only you and the people invited. team: the team of the key the page was published "
    "with. everyone: every signed-in user of this gateway. public: anyone with the link, when the gateway admin "
    "allows public links.",
}

_SHARE_DESCRIPTION: Final = (
    "Change who can open an artifact page you published, without sending the page again. The link stays the "
    "same. Use this when the user asks to share a page with their team, with everyone, or with particular "
    "people, or to stop sharing it. add_users and remove_users change the invited people one at a time and "
    "leave everyone else as they are. Name each person by email address or user ID. Part of either works when "
    "it matches exactly one person. When a name matches several people nothing is changed and the matches are "
    "returned, so ask the user which one they meant."
)


def _people_schema(description: str) -> Mapping[str, object]:
    return {
        "type": "array",
        "items": {"type": "string"},
        "maxItems": service.MAX_SHARE_CHANGES,
        "description": description,
    }


_ARTIFACT_TOOLS: Final = (
    Tool(
        name=PUBLISH_ARTIFACT_TOOL_NAME,
        description=_PUBLISH_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                _TARGET: _TARGET_SCHEMA,
                "html": {"type": "string", "description": "The complete HTML document."},
                "title": {"type": "string", "description": "Short, specific title."},
                "artifact_id": {"type": "string", "description": "Update this existing artifact in place."},
                "visibility": _VISIBILITY_SCHEMA,
                "share_with": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Gateway user IDs of the people who may view the page. Replaces the current "
                    "list. To add or remove people by email address, call litellm_share_artifact.",
                },
            },
            "required": [_TARGET, "html", "title"],
        },
    ),
    Tool(
        name=LIST_ARTIFACTS_TOOL_NAME,
        description="List the artifact pages you published, newest first. Use it to find an earlier artifact or "
        "its artifact_id before updating or deleting it.",
        input_schema={
            "type": "object",
            "properties": {
                _TARGET: _TARGET_SCHEMA,
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Artifacts to skip. When a result has has_more true, call again with offset "
                    "raised by the number of artifacts already returned.",
                },
            },
            "required": [_TARGET],
        },
    ),
    Tool(
        name=DELETE_ARTIFACT_TOOL_NAME,
        description="Delete an artifact page you published. Its link stops working.",
        input_schema={
            "type": "object",
            "properties": {_TARGET: _TARGET_SCHEMA, "artifact_id": {"type": "string"}},
            "required": [_TARGET, "artifact_id"],
        },
    ),
    Tool(
        name=SHARE_ARTIFACT_TOOL_NAME,
        description=_SHARE_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                _TARGET: _TARGET_SCHEMA,
                "artifact_id": {"type": "string", "description": "The page to change, from when it was published."},
                "visibility": _VISIBILITY_SCHEMA,
                "add_users": _people_schema("People to invite, each by email address or user ID."),
                "remove_users": _people_schema("Invited people who should no longer open the page."),
            },
            "required": [_TARGET, "artifact_id"],
        },
    ),
)


class _ListArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    offset: int = Field(default=0, ge=0)


class _DeleteArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str


_PersonName: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=256)]


class _ShareArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    artifact_id: str
    visibility: ArtifactVisibility | None = None
    add_users: tuple[_PersonName, ...] = Field(default=(), max_length=service.MAX_SHARE_CHANGES)
    remove_users: tuple[_PersonName, ...] = Field(default=(), max_length=service.MAX_SHARE_CHANGES)

    @model_validator(mode="after")
    def _changes_something(self) -> "_ShareArguments":
        if self.visibility is None and not self.add_users and not self.remove_users:
            raise ValueError("pass visibility, add_users or remove_users")
        return self


_ToolCall: TypeAlias = PublishRequest | _ListArguments | _DeleteArguments | _ShareArguments


class _ListedArtifact(Artifact):
    url: str


class _ArtifactListing(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[_ListedArtifact, ...]
    has_more: bool


def artifact_settings() -> ArtifactSettings | None:
    from litellm.proxy import proxy_server

    if proxy_server.prisma_client is None:
        return None
    return service.load_artifact_settings(proxy_server.general_settings_view())


async def caller_may_use_artifacts(
    user_api_key_auth: UserAPIKeyAuth | None, scoped_to: Sequence[str] | None = None
) -> bool:
    """Artifact tools act as the key's user across the whole gateway, so they need a caller with a user, on a
    request and a credential that are not narrowed to named MCP servers or a toolset, whose key has not opted out
    of MCP servers. ``scoped_to`` is the servers a request names with a server path or ``x-mcp-servers``."""
    if artifact_settings() is None or user_api_key_auth is None or not user_api_key_auth.user_id:
        return False
    pinned: Final = bool(scoped_to) or user_api_key_auth.mcp_toolset_id is not None
    if pinned or user_api_key_auth.mcp_session_resource_server_ids is not None:
        return False
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    permission: Final = await MCPRequestHandler.key_object_permission_hydrated(user_api_key_auth)
    granted: Final = (permission.mcp_servers if permission is not None else None) or []
    return SpecialMCPServerNames.no_mcp_servers.value not in granted


async def artifact_tool_definitions(
    user_api_key_auth: UserAPIKeyAuth | None, scoped_to: Sequence[str] | None = None
) -> tuple[Tool, ...]:
    """The artifact tools to add to this caller's listing, empty unless artifacts are on and the caller may use them."""
    return _ARTIFACT_TOOLS if await caller_may_use_artifacts(user_api_key_auth, scoped_to) else ()


def artifact_url(artifact_id: str) -> str:
    """The dashboard page that shows the artifact: under ``PROXY_BASE_URL`` when set, else under the base URL of
    the MCP request being served."""
    from litellm.proxy.mcp_server.server import active_gateway_base_url

    return f"{active_gateway_base_url().rstrip('/')}/ui/artifact?id={quote(artifact_id, safe='')}"


def _result(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


def _listed(artifact: Artifact) -> _ListedArtifact:
    return _ListedArtifact.model_validate({**artifact.model_dump(), "url": artifact_url(artifact.artifact_id)})


def _parsed(name: str, arguments: Mapping[str, object]) -> _ToolCall:
    if name == PUBLISH_ARTIFACT_TOOL_NAME:
        return PublishRequest.model_validate(arguments)
    if name == LIST_ARTIFACTS_TOOL_NAME:
        return _ListArguments.model_validate(arguments)
    if name == SHARE_ARTIFACT_TOOL_NAME:
        return _ShareArguments.model_validate(arguments)
    return _DeleteArguments.model_validate(arguments)


def _invalid(name: str, error: ValidationError) -> CallToolResult:
    problems: Final = "; ".join(
        f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}" for problem in error.errors()
    )
    return _result(f"Invalid arguments for {name}: {problems}", is_error=True)


def _logged(arguments: Mapping[str, object]) -> Mapping[str, object]:
    """The page is stored as the artifact, so the log entry and every logging callback keep its size, not up to
    3 MB of HTML on each publish."""
    html: Final = arguments.get("html")
    return {**arguments, "html": f"<{len(html)} characters>"} if isinstance(html, str) else arguments


async def _run(
    call: _ToolCall, prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer
) -> "GatewayNativeToolRun":
    from litellm.proxy.mcp_server.operations import GatewayNativeToolRun

    match call:
        case PublishRequest():
            prepared: Final = await service.prepare_publish(prisma_client, settings, viewer, call)
            if isinstance(prepared, Refused):
                return GatewayNativeToolRun(_result(prepared.reason, is_error=True))

            async def commit() -> CallToolResult | None:
                saved: Final = await prepared.save()
                return _result(saved.reason, is_error=True) if isinstance(saved, Refused) else None

            return GatewayNativeToolRun(_result(_listed(prepared.artifact).model_dump_json()), commit)
        case _ListArguments():
            page: Final = await service.list_own(prisma_client, viewer, offset=call.offset)
            return GatewayNativeToolRun(
                _result(
                    _ArtifactListing(
                        artifacts=tuple(_listed(artifact) for artifact in page.artifacts), has_more=page.has_more
                    ).model_dump_json()
                )
            )
        case _DeleteArguments():

            async def delete() -> CallToolResult | None:
                refused: Final = await service.delete(prisma_client, settings, viewer, call.artifact_id)
                return _result(refused.reason, is_error=True) if refused is not None else None

            return GatewayNativeToolRun(_result(f"Deleted artifact {call.artifact_id}"), delete)
        case _ShareArguments():
            sharing: Final = await service.prepare_sharing(
                prisma_client,
                settings,
                viewer,
                call.artifact_id,
                visibility=call.visibility,
                add=call.add_users,
                remove=call.remove_users,
            )
            if isinstance(sharing, Refused):
                return GatewayNativeToolRun(_result(sharing.reason, is_error=True))

            async def share() -> CallToolResult | None:
                shared: Final = await sharing.save()
                return _result(shared.reason, is_error=True) if isinstance(shared, Refused) else None

            return GatewayNativeToolRun(_result(_listed(sharing.artifact).model_dump_json()), share)


async def dispatch_artifact_tool(
    name: str,
    arguments: Mapping[str, object] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
    *,
    scoped_to: Sequence[str] | None = None,
    raw_headers: Mapping[str, str] | None = None,
    client_ip: str | None = None,
) -> CallToolResult | None:
    """A native definition carries its destination even after the feature is disabled. An upstream tool can
    have the same display name, so the name alone cannot identify the intended destination."""
    if name not in ARTIFACT_TOOL_NAMES:
        return None
    given: Final = arguments or {}
    targeted: Final = given.get(_TARGET) == ARTIFACT_SERVER_NAME
    settings: Final = artifact_settings()
    if (
        settings is None
        or user_api_key_auth is None
        or not await caller_may_use_artifacts(user_api_key_auth, scoped_to)
    ):
        return _result("Gateway artifact tools are unavailable for this request", is_error=True) if targeted else None
    if not targeted:
        return _result(
            f"Use tools/list for the current {name} arguments. Expected {_TARGET}={ARTIFACT_SERVER_NAME}", is_error=True
        )
    from litellm.proxy.mcp_server.operations import GatewayNativeToolRun, call_gateway_native_tool
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return _result("Artifacts need a connected database", is_error=True)
    payload: Final = {key: value for key, value in given.items() if key != _TARGET}
    try:
        _ = _parsed(name, payload)
    except ValidationError as error:
        return _invalid(name, error)
    caller: Final = await service.viewer_for(prisma_client, user_api_key_auth)
    if caller is None or not caller.has_user_row:
        return _result(service.NO_USER, is_error=True)
    viewer: Final = replace(caller, is_admin=False)

    async def run(guarded_arguments: Mapping[str, object]) -> GatewayNativeToolRun:
        try:
            return await _run(_parsed(name, guarded_arguments), prisma_client, settings, viewer)
        except ValidationError as error:
            return GatewayNativeToolRun(_invalid(name, error))

    return await call_gateway_native_tool(
        name=name,
        arguments=payload,
        logged_arguments=_logged(payload),
        run=run,
        server_name=ARTIFACT_SERVER_NAME,
        user_api_key_auth=user_api_key_auth,
        raw_headers=raw_headers,
        client_ip=client_ip,
    )
