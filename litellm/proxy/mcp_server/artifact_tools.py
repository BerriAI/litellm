"""Gateway-native MCP tools that publish, list and delete artifact pages. Offered only when ``artifact_settings``
is configured, and always acting as the authenticated caller."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from mcp.types import CallToolResult, TextContent, Tool
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.proxy._types import SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import ArtifactVisibility
from litellm.proxy.artifacts.service import ArtifactError, ArtifactSettings, ArtifactSummary, PublishRequest

if TYPE_CHECKING:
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
    "cannot load scripts, styles, fonts or images from other sites or call a backend. To change a page you published before, pass its artifact_id so the link stays the "
    "same. Pages are private to the caller unless visibility or share_with says otherwise. Give every page a "
    "specific title, a one-sentence description and a few tags so it can be found later."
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
                "description": {"type": "string", "description": "One sentence on what the page shows."},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Keywords for finding it."},
                "artifact_id": {"type": "string", "description": "Update this existing artifact in place."},
                "visibility": {
                    "type": "string",
                    "enum": [visibility.value for visibility in ArtifactVisibility],
                    "description": "private: only you. team: your team. org: every signed-in gateway user. "
                    "public: anyone with the link, when the gateway admin allows public links.",
                },
                "share_with": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Email addresses of gateway users who may view the page. Replaces the current list.",
                },
            },
            "required": ["html", "title"],
        },
    ),
    Tool(
        name=LIST_ARTIFACTS_TOOL_NAME,
        description="List the artifact pages the caller can open, newest first. Use it to find an earlier "
        "artifact or its artifact_id before updating or deleting it.",
        input_schema={
            "type": "object",
            "properties": {
                "search": {"type": "string", "description": "Text to look for in titles and descriptions."},
                "tag": {"type": "string", "description": "Only artifacts with this tag."},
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
        description="Delete an artifact page the caller owns. Its link stops working.",
        input_schema={
            "type": "object",
            "properties": {"artifact_id": {"type": "string"}},
            "required": ["artifact_id"],
        },
    ),
)


class _ListArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    search: str | None = None
    tag: str | None = None
    offset: int = Field(default=0, ge=0)


class _DeleteArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str


class _ListedArtifact(ArtifactSummary):
    url: str


class _ArtifactListing(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[_ListedArtifact, ...]
    has_more: bool


def artifact_settings() -> ArtifactSettings | None:
    from litellm.proxy import proxy_server

    return service.load_artifact_settings(proxy_server.general_settings_view())


async def caller_may_use_artifacts(user_api_key_auth: UserAPIKeyAuth | None) -> bool:
    """Artifact tools act as the key's user across the whole gateway, so they need an authenticated caller whose
    credential is not narrowed to named MCP servers and whose key has not opted out of MCP servers."""
    if artifact_settings() is None or user_api_key_auth is None:
        return False
    if user_api_key_auth.mcp_session_resource_server_ids is not None:
        return False
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    permission: Final = await MCPRequestHandler.key_object_permission_hydrated(user_api_key_auth)
    granted: Final = (permission.mcp_servers if permission is not None else None) or []
    return SpecialMCPServerNames.no_mcp_servers.value not in granted


async def artifact_tool_definitions(user_api_key_auth: UserAPIKeyAuth | None) -> tuple[Tool, ...]:
    """The artifact tools to add to this caller's listing, empty unless artifacts are on and the caller may use them."""
    return _ARTIFACT_TOOLS if await caller_may_use_artifacts(user_api_key_auth) else ()


def artifact_url(artifact_id: str) -> str:
    """The link a browser opens: ``PROXY_BASE_URL`` when set, else the base URL of the MCP request being served."""
    from litellm.proxy.mcp_server.server import active_gateway_base_url

    return f"{active_gateway_base_url().rstrip('/')}/artifacts/{artifact_id}"


def _result(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


def _listed(summary: ArtifactSummary) -> _ListedArtifact:
    return _ListedArtifact.model_validate({**summary.model_dump(), "url": artifact_url(summary.artifact_id)})


async def _run(
    name: str,
    arguments: Mapping[str, object],
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    user_api_key_auth: UserAPIKeyAuth,
) -> CallToolResult:
    viewer: Final = await service.viewer_for_key(prisma_client, user_api_key_auth)
    if name == PUBLISH_ARTIFACT_TOOL_NAME:
        published: Final = await service.publish_artifact(
            prisma_client, settings, viewer, PublishRequest.model_validate(arguments)
        )
        return _result(_listed(published).model_dump_json())
    if name == LIST_ARTIFACTS_TOOL_NAME:
        filters: Final = _ListArguments.model_validate(arguments)
        listed: Final = await service.list_artifacts(
            prisma_client, settings, viewer, search=filters.search, tag=filters.tag, offset=filters.offset
        )
        return _result(
            _ArtifactListing(
                artifacts=tuple(_listed(item) for item in listed.artifacts), has_more=listed.has_more
            ).model_dump_json()
        )
    artifact_id: Final = _DeleteArguments.model_validate(arguments).artifact_id
    await service.delete_artifact(prisma_client, settings, viewer, artifact_id)
    return _result(f"Deleted artifact {artifact_id}")


async def _apply_pre_mcp_call_guardrails(
    name: str, arguments: Mapping[str, object], user_api_key_auth: UserAPIKeyAuth
) -> Mapping[str, object]:
    """Run the gateway's ``pre_mcp_call`` guardrails over an artifact tool call, as an upstream tool call gets, so
    a page is scanned before it is stored. A guardrail that blocks raises; one that rewrites returns new arguments."""
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.types.utils import CallTypes

    hook_kwargs: Final = {
        "name": name,
        "arguments": dict(arguments),
        "server_name": ARTIFACT_SERVER_NAME,
        "user_api_key_auth": user_api_key_auth,
        "user_api_key_user_id": user_api_key_auth.user_id,
        "user_api_key_team_id": user_api_key_auth.team_id,
        "user_api_key_end_user_id": user_api_key_auth.end_user_id,
        "user_api_key_hash": getattr(user_api_key_auth, "api_key_hash", None),
    }
    request: Final = proxy_logging_obj.create_mcp_request_object_from_kwargs(hook_kwargs)  # pyright: ignore[reportUnknownMemberType]  # ProxyLogging takes a bare dict
    modified: Final = await proxy_logging_obj.pre_call_hook(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # ProxyLogging returns a bare dict
        user_api_key_dict=user_api_key_auth,
        data=proxy_logging_obj.convert_mcp_to_llm_format(request, hook_kwargs),
        call_type=CallTypes.call_mcp_tool.value,
    )
    if not modified:
        return arguments
    return TypeAdapter(Mapping[str, object]).validate_python(
        proxy_logging_obj.convert_mcp_hook_response_to_kwargs(modified, hook_kwargs)["arguments"]  # pyright: ignore[reportUnknownMemberType]  # ProxyLogging returns a bare dict
    )


async def _apply_post_mcp_call_guardrails(
    name: str, arguments: Mapping[str, object], result: CallToolResult, user_api_key_auth: UserAPIKeyAuth
) -> CallToolResult:
    """Run the gateway's ``post_mcp_call`` guardrails over an artifact tool result, as an upstream tool result
    gets, so a rule can redact the titles, descriptions and invited addresses a listing returns."""
    from litellm.proxy.mcp_server.operations import (
        _run_post_mcp_call_guardrails,  # pyright: ignore[reportPrivateUsage]  # the one result path every MCP dispatch route shares
    )

    return await _run_post_mcp_call_guardrails(
        result=result,
        litellm_logging_obj=None,
        original_auth=user_api_key_auth,
        guardrail_auth=None,
        request_data={"name": name, "arguments": dict(arguments), "mcp_server_name": ARTIFACT_SERVER_NAME},
        server_guardrails=(),
    )


async def dispatch_artifact_tool(
    name: str, arguments: Mapping[str, object] | None, user_api_key_auth: UserAPIKeyAuth | None
) -> CallToolResult | None:
    """Run an artifact tool, or return None when ``name`` is not one so the caller keeps routing. The names are
    not reserved while artifacts are off or the caller may not use them, so an upstream server's tool of the same
    name still works."""
    if name not in ARTIFACT_TOOL_NAMES:
        return None
    settings: Final = artifact_settings()
    if settings is None or user_api_key_auth is None or not await caller_may_use_artifacts(user_api_key_auth):
        return None
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return _result("Artifacts need a connected database", is_error=True)
    guarded_arguments: Final = await _apply_pre_mcp_call_guardrails(name, arguments or {}, user_api_key_auth)
    try:
        result: Final = await _run(name, guarded_arguments, prisma_client, settings, user_api_key_auth)
    except ValidationError as error:
        problems: Final = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}" for problem in error.errors()
        )
        return _result(f"Invalid arguments for {name}: {problems}", is_error=True)
    except ArtifactError as error:
        return _result(str(error), is_error=True)
    return await _apply_post_mcp_call_guardrails(name, guarded_arguments, result, user_api_key_auth)
