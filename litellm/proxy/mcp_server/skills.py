"""Forward SEP-2640 requests to one authorized upstream without rewriting manifest URIs."""

from typing import Final, Literal

import anyio
from mcp import ClientSession, MCPError
from mcp.types import METHOD_NOT_FOUND, PaginatedRequestParams, RequestParams
from mcp_types import CacheableResult, PaginatedResult, Request
from pydantic import JsonValue

from litellm.constants import MCP_TOOL_LISTING_TIMEOUT
from litellm.proxy.mcp_server import operations
from litellm.proxy.mcp_server.capabilities import SKILLS, disabled_capabilities
from litellm.proxy.mcp_server.contracts import OperationContext
from litellm.proxy.mcp_server.subscriptions import (
    _resource_targets,  # pyright: ignore[reportPrivateUsage]  # identical caller-bound upstream sessions
)


class GetSkillParams(RequestParams, frozen=True):
    uri: str


class SkillList(PaginatedResult, CacheableResult, frozen=True):
    skills: list[dict[str, JsonValue]]
    result_type: Literal["complete"] = "complete"


class SkillResult(CacheableResult, frozen=True):
    skill: dict[str, JsonValue]
    result_type: Literal["complete"] = "complete"


def single_server(context: OperationContext) -> bool:
    return (
        context.protocol_version == "2026-07-28"
        and not context.mcp_proxy_mode
        and "resources" not in disabled_capabilities()
        and len(context.mcp_servers or ()) == 1
    )


async def forward(
    context: OperationContext, params: PaginatedRequestParams | GetSkillParams
) -> SkillList | SkillResult:
    unavailable: Final = MCPError(code=METHOD_NOT_FOUND, message="Skills unavailable for this server")
    if not single_server(context):
        raise unavailable
    targets: Final = await _resource_targets(context)
    if len(targets) != 1 or targets[0].server.protocol_version != "2026-07-28":
        raise unavailable
    target: Final = targets[0]
    if await operations._mcp_server_rate_limit_rejection(target.server, context.user_api_key_auth) is not None:  # pyright: ignore[reportPrivateUsage]  # gateway admission
        raise MCPError(code=-32000, message="MCP server rate limit exceeded")

    async def send(session: ClientSession) -> SkillList | SkillResult:
        capabilities: Final = session.server_capabilities
        if capabilities is None or SKILLS not in (capabilities.extensions or {}):
            raise unavailable
        if isinstance(params, GetSkillParams):
            result: Final = await session.send_request(
                Request(method="skills/get", params=GetSkillParams(uri=params.uri)), SkillResult
            )
            if result.skill.get("uri") != params.uri:
                raise MCPError(code=-32603, message="Upstream returned a different skill")
            return result.model_copy(update={"meta": None, "cache_scope": "private"})
        listing: Final = await session.send_request(
            Request(method="skills/list", params=PaginatedRequestParams(cursor=params.cursor)), SkillList
        )
        return listing.model_copy(update={"meta": None, "cache_scope": "private"})

    with anyio.fail_after(MCP_TOOL_LISTING_TIMEOUT):
        return await target.client.run_with_session(send)
