"""Gateway-native MCP tools that publish, list and delete artifact pages. Offered only when ``artifact_settings``
is configured, and always acting as the authenticated caller."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from mcp.types import CallToolResult, TextContent, Tool
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.proxy._types import UserAPIKeyAuth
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

_PUBLISH_DESCRIPTION: Final = (
    "Publish a self-contained HTML page and get a shareable link to it. Use this when the user asks for an "
    "artifact, or for a report, dashboard, diagram, prototype or other visual result they want to open in a "
    "browser or share. The page must be one complete HTML document with its CSS and JavaScript inline, and it "
    "cannot call a backend. To change a page you published before, pass its artifact_id so the link stays the "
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


class _DeleteArguments(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str


class _ListedArtifact(ArtifactSummary):
    url: str


class _ArtifactListing(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[_ListedArtifact, ...]


def artifact_settings() -> ArtifactSettings | None:
    from litellm.proxy import proxy_server

    return service.load_artifact_settings(proxy_server.general_settings_view())


def artifact_tool_definitions() -> tuple[Tool, ...]:
    """The artifact tools to add to a listing, empty unless artifact storage is configured."""
    return _ARTIFACT_TOOLS if artifact_settings() is not None else ()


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
            prisma_client, settings, viewer, search=filters.search, tag=filters.tag
        )
        return _result(_ArtifactListing(artifacts=tuple(_listed(item) for item in listed)).model_dump_json())
    artifact_id: Final = _DeleteArguments.model_validate(arguments).artifact_id
    await service.delete_artifact(prisma_client, settings, viewer, artifact_id)
    return _result(f"Deleted artifact {artifact_id}")


async def dispatch_artifact_tool(
    name: str, arguments: Mapping[str, object] | None, user_api_key_auth: UserAPIKeyAuth | None
) -> CallToolResult | None:
    """Run an artifact tool, or return None when ``name`` is not one so the caller keeps routing. The names are
    not reserved while artifacts are off, so an upstream server's tool of the same name still works."""
    if name not in ARTIFACT_TOOL_NAMES:
        return None
    settings: Final = artifact_settings()
    if settings is None:
        return None
    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_auth is None or prisma_client is None:
        return _result("Artifacts need an authenticated caller and a connected database", is_error=True)
    try:
        return await _run(name, arguments or {}, prisma_client, settings, user_api_key_auth)
    except ValidationError as error:
        problems: Final = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}" for problem in error.errors()
        )
        return _result(f"Invalid arguments for {name}: {problems}", is_error=True)
    except ArtifactError as error:
        return _result(str(error), is_error=True)
