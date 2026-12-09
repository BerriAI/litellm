"""Gateway-native MCP tools that publish, list and delete artifact pages. Offered only when ``artifacts_enabled``
is true, and always acting as the authenticated caller."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Final, TypeAlias
from urllib.parse import quote

from mcp.types import CallToolResult, TextContent, Tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.service import (
    Artifact,
    ArtifactSettings,
    ArtifactVisibility,
    OpenedArtifact,
    PublishRequest,
    Refused,
    Viewer,
)

if TYPE_CHECKING:
    from litellm.proxy.mcp_server.operations import GatewayNativeToolRun
    from litellm.proxy.utils import PrismaClient

PUBLISH_ARTIFACT_TOOL_NAME: Final = "publish_artifact"
LIST_ARTIFACTS_TOOL_NAME: Final = "list_artifacts"
DELETE_ARTIFACT_TOOL_NAME: Final = "delete_artifact"
ARTIFACT_TOOL_NAMES: Final = frozenset(
    {PUBLISH_ARTIFACT_TOOL_NAME, LIST_ARTIFACTS_TOOL_NAME, DELETE_ARTIFACT_TOOL_NAME}
)

ARTIFACT_SERVER_NAME: Final = "litellm_artifacts"

_PUBLISH_DESCRIPTION: Final = (
    "Publish a self-contained HTML page and get a shareable link to it. Use this when the user asks for an "
    "artifact, or for a report, dashboard, diagram, prototype or other visual result they want to open in a "
    "browser or share. The page must be one complete HTML document with its CSS and JavaScript inline, and it "
    "cannot load scripts, styles, fonts or images from other sites, call a backend or link out to other sites. "
    "To change a page you published before, pass its artifact_id so the link stays the same. A page is private "
    "to the caller unless visibility or share_with says otherwise. Give every page a short, specific title."
)

_ARTIFACT_TOOLS: Final = (
    Tool(
        name=PUBLISH_ARTIFACT_TOOL_NAME,
        description=_PUBLISH_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                "html": {"type": "string", "description": "The complete HTML document."},
                "title": {"type": "string", "description": "Short, specific title."},
                "artifact_id": {"type": "string", "description": "Update this existing artifact in place."},
                "visibility": {
                    "type": "string",
                    "enum": [visibility.value for visibility in ArtifactVisibility],
                    "description": "private: only you and the people in share_with. team: the team of the key in "
                    "use. everyone: every signed-in user of this gateway. public: anyone with the link, when the "
                    "gateway admin allows public links.",
                },
                "share_with": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Gateway user IDs of the people who may view the page. Replaces the current "
                    "list. To pick people by name or email, use Share on the dashboard's Artifacts tab.",
                },
            },
            "required": ["html", "title"],
        },
    ),
    Tool(
        name=LIST_ARTIFACTS_TOOL_NAME,
        description="List the artifact pages you published, newest first. Use it to find an earlier artifact or "
        "its artifact_id before updating or deleting it.",
        input_schema={
            "type": "object",
            "properties": {
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Artifacts to skip. When a result has has_more true, call again with offset "
                    "raised by the number of artifacts already returned.",
                },
            },
        },
    ),
    Tool(
        name=DELETE_ARTIFACT_TOOL_NAME,
        description="Delete an artifact page you published. Its link stops working.",
        input_schema={
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}},
            "required": ["artifact_id"],
        },
    ),
)


class _ListArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    offset: int = Field(default=0, ge=0)


class _DeleteArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str


_ToolCall: TypeAlias = PublishRequest | _ListArguments | _DeleteArguments


class _ListedArtifact(Artifact):
    url: str


class _ArtifactListing(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[_ListedArtifact, ...]
    has_more: bool


def artifact_settings() -> ArtifactSettings | None:
    from litellm.proxy import proxy_server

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


async def _page_to_put_back(
    artifact_id: str, prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer
) -> OpenedArtifact | None:
    """None when the stored page cannot be read or is gone, so a publish can still repair an artifact whose page is lost."""
    try:
        stored: Final = await service.opened(prisma_client, settings, viewer, artifact_id)
        return stored if stored is not None and stored.html else None
    except Exception as error:  # noqa: BLE001  # any storage failure means there is no page to put back
        verbose_proxy_logger.warning("Artifact %s has no readable page to restore: %s", artifact_id, error)
        return None


async def _each_restore(
    attempts: Sequence[PublishRequest], prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer
) -> AsyncIterator[Refused]:
    """The refusal of each attempt in turn, stopping at the first one the gateway accepts."""
    for attempt in attempts:
        restored = await service.publish(prisma_client, settings, viewer, attempt)
        if not isinstance(restored, Refused):
            return
        yield restored


async def _published(
    call: PublishRequest, prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer
) -> "GatewayNativeToolRun":
    """Publish, with an undo that deletes the artifact when this call created it or when the page it replaced could
    not be read, and otherwise puts back the page, the title, and the sharing this call replaced. The artifact goes
    private when the gateway no longer allows the visibility it had, and loses its invites when one of the invited
    users can no longer be invited, keeping as much of the old sharing as the gateway still accepts."""
    from litellm.proxy.mcp_server.operations import GatewayNativeToolRun

    replaced: Final = (
        None if call.artifact_id is None else await _page_to_put_back(call.artifact_id, prisma_client, settings, viewer)
    )
    published: Final = await service.publish(prisma_client, settings, viewer, call)
    if isinstance(published, Refused):
        return GatewayNativeToolRun(_result(published.reason, is_error=True))

    async def undo() -> None:
        if replaced is None:
            _ = await service.delete(prisma_client, settings, viewer, published.artifact_id)
            return
        as_it_was: Final = PublishRequest(
            artifact_id=replaced.artifact_id,
            html=replaced.html,
            title=replaced.title,
            visibility=replaced.visibility,
            share_with=tuple(recipient.user_id for recipient in replaced.shared_with),
        )
        private: Final = as_it_was.model_copy(update={"visibility": ArtifactVisibility.PRIVATE})
        attempts: Final = (
            as_it_was,
            as_it_was.model_copy(update={"share_with": ()}),
            private,
            private.model_copy(update={"share_with": ()}),
        )
        refusals: Final = [
            restored.reason async for restored in _each_restore(attempts, prisma_client, settings, viewer)
        ]
        if len(refusals) == len(attempts):
            raise RuntimeError(f"Artifact {replaced.artifact_id} was not restored: {refusals[0]}")

    return GatewayNativeToolRun(_result(_listed(published).model_dump_json()), undo)


async def _run(
    call: _ToolCall, prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer
) -> "GatewayNativeToolRun":
    from litellm.proxy.mcp_server.operations import GatewayNativeToolRun

    match call:
        case PublishRequest():
            return await _published(call, prisma_client, settings, viewer)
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
            refused: Final = await service.delete(prisma_client, settings, viewer, call.artifact_id)
            return GatewayNativeToolRun(
                _result(f"Deleted artifact {call.artifact_id}")
                if refused is None
                else _result(refused.reason, is_error=True)
            )


async def dispatch_artifact_tool(
    name: str,
    arguments: Mapping[str, object] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
    *,
    scoped_to: Sequence[str] | None = None,
    raw_headers: Mapping[str, str] | None = None,
    client_ip: str | None = None,
) -> CallToolResult | None:
    """Run an artifact tool, or return None when ``name`` is not one so the caller keeps routing. The names are
    not reserved while artifacts are off or the caller may not use them, so an upstream server's tool of the same
    name still works.

    The tools act on the caller's own artifacts even for a proxy admin's key, which would otherwise let an agent
    replace or delete anyone's page. Arguments that do not validate, and callers with no gateway user to publish
    as, are turned away before any guardrail is given the page to scan."""
    if name not in ARTIFACT_TOOL_NAMES:
        return None
    settings: Final = artifact_settings()
    if (
        settings is None
        or user_api_key_auth is None
        or not await caller_may_use_artifacts(user_api_key_auth, scoped_to)
    ):
        return None
    from litellm.proxy.mcp_server.operations import GatewayNativeToolRun, call_gateway_native_tool
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return _result("Artifacts need a connected database", is_error=True)
    given: Final = arguments or {}
    try:
        _ = _parsed(name, given)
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
        arguments=given,
        logged_arguments=_logged(given),
        run=run,
        server_name=ARTIFACT_SERVER_NAME,
        user_api_key_auth=user_api_key_auth,
        raw_headers=raw_headers,
        client_ip=client_ip,
    )
