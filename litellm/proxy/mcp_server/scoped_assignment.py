"""Bind a Moyai assertion to one admitted Streamable HTTP tools/call message."""

import os
import time
from dataclasses import dataclass
from typing import Final, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError
from starlette.requests import Request

from litellm.proxy.credential_endpoints.exchange import active_grant
from litellm.proxy.credential_endpoints.scoped import Principal, repository, resolve, verify
from litellm.proxy.credential_endpoints.targets import Target, registered_targets
from litellm.proxy.mcp_server.mcp_context import get_active_mcp_request_ctx
from litellm.proxy.mcp_server.utils import add_server_prefix_to_name, get_server_prefix
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

TOOL_GRANT_KEY: Final = "litellm.scoped_tool"


class ToolParams(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    name: str


class ToolMessage(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    method: Literal["tools/call"]
    params: ToolParams


@dataclass(frozen=True)
class ToolGrant:
    actor: Principal
    name: str


def connector(server: MCPServer) -> Target | None:
    if not os.getenv("LITELLM_CREDENTIAL_TARGETS"):
        return None
    target: Final = registered_targets().get(server.server_id)
    if target is None or target.use != "tool":
        return None
    if (
        server.auth_type != MCPAuth.bearer_token
        or server.transport != MCPTransport.http
        or server.url != f"https://{target.authority}{target.path}"
        or not server.pinned_tools
        or server.is_byok
        or server.authentication_token
        or server.static_headers
        or server.extra_headers
        or server.additional_auth
        or server.auth_profile_id
        or server.upstream_token_header
        or server.spec_path
    ):
        raise HTTPException(403, "Scoped connectors require one pinned HTTPS bearer source")
    names: Final = {add_server_prefix_to_name(name, get_server_prefix(server)) for name in server.pinned_tools}
    if names != set(target.tools):
        raise HTTPException(403, "Credential tool registration changed")
    return target


async def admit_assertion(header: str, body: bytes) -> ToolGrant:
    actor: Final = verify(
        header,
        body,
        "tool",
        os.getenv("LITELLM_CREDENTIAL_SIGNING_KEY", ""),
        os.getenv("LITELLM_CREDENTIAL_INSTALLATION", ""),
        int(time.time()),
    )
    try:
        name: Final = ToolMessage.model_validate_json(body).params.name
    except ValidationError:
        raise HTTPException(403, "Invalid credential operation") from None
    if not actor.credential or not actor.version or not actor.run or not actor.session:
        raise HTTPException(403, "Missing scoped credential context")
    if not any(name in target.tools for target in registered_targets().values()) or not await repository().consume(
        actor.nonce
    ):
        raise HTTPException(403, "Invalid credential assertion")
    return ToolGrant(actor, name)


async def take_assignment(server: MCPServer, name: str) -> SecretStr:
    context: Final = get_active_mcp_request_ctx()
    request: Final = context.request if context is not None else None
    grant: Final[object] = request.scope.pop(TOOL_GRANT_KEY, None) if isinstance(request, Request) else None
    target: Final = connector(server)
    if (
        not isinstance(grant, ToolGrant)
        or not target
        or grant.name not in target.tools
        or grant.name != add_server_prefix_to_name(name, get_server_prefix(server))
        or abs(time.time() - grant.actor.timestamp) > 30
    ):
        raise HTTPException(403, "Missing authorization for this tool")
    actor: Final = grant.actor
    if not actor.run or not actor.sandbox or not actor.credential:
        raise HTTPException(403, "Missing sandbox context")
    current, attachment = await active_grant(
        actor.sandbox,
        actor.run,
        f"tool-{actor.credential}",
        os.environ["LITELLM_CREDENTIAL_SIGNING_KEY"],
        actor.installation,
    )
    if (
        current.session != actor.session
        or current.user != actor.user
        or current.version != actor.version
        or current.credential != actor.credential
        or attachment.target != server.server_id
    ):
        raise HTTPException(403, "Credential attachment changed")
    return SecretStr(await resolve(current, "tool", server.server_id))
