"""Connector setup for signed-in hosted clients. Only the gateway chooses upstreams and grants."""

import hashlib
import re
from collections.abc import Sequence
from typing import Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none
from litellm.proxy._types import (
    AdminNewMCPServerRequest,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.dpop import DPOP_JKT_METADATA_KEY
from litellm.proxy.mcp_server.db import list_user_oauth_credentials, oauth_grant_state
from litellm.proxy.utils import PrismaClient, query_raw_rows
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

Provider: TypeAlias = Literal["pylon", "linear"]
Action: TypeAlias = Literal["configure", "request", "none"]
State: TypeAlias = Literal["connected", "connect", "external", "unavailable"]


class HostedConnectorTeam(BaseModel, frozen=True):
    id: str
    name: str
    in_organization: bool


class HostedConnector(BaseModel, frozen=True):
    id: str
    name: str
    description: str | None
    transport: str
    state: State


class HostedConnectorCatalog(BaseModel, frozen=True):
    action: Action
    teams: tuple[HostedConnectorTeam, ...]
    pending: tuple[str, ...]
    mcps: tuple[HostedConnector, ...]


class HostedConnectorSetup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    provider: Provider
    action: Literal["configure", "request"]
    region: Literal["us", "eu"] = "us"
    audience: Literal["personal", "teams", "organization"] = "personal"
    teams: tuple[str, ...] = Field(default=(), max_length=500)
    read_only: bool = True
    token: SecretStr | None = None


class HostedConnectorReceipt(BaseModel, frozen=True):
    status: Literal["created", "pending", "sharing_failed"]
    id: str


def hosted_user(auth: UserAPIKeyAuth) -> str:
    metadata: Final = as_str_mapping(attribute_or_none(auth, "metadata"))
    routes: Final = as_object_list(attribute_or_none(auth, "allowed_routes"))
    if not (
        auth.user_id
        and auth.is_session_token
        and metadata
        and metadata.get(DPOP_JKT_METADATA_KEY)
        and "hosted_connector_routes" in (routes or ())
    ):
        raise HTTPException(403, "Sign in through the connected application.")
    return auth.user_id


def action_for(auth: UserAPIKeyAuth) -> Action:
    if auth.user_role == LitellmUserRoles.PROXY_ADMIN:
        return "configure"
    if auth.user_role == LitellmUserRoles.INTERNAL_USER and auth.team_id:
        return "request"
    return "none"


async def available_teams(db: PrismaClient, auth: UserAPIKeyAuth) -> tuple[HostedConnectorTeam, ...]:
    if action_for(auth) != "configure":
        return ()
    rows: Final = await query_raw_rows(
        db.db,
        """
        SELECT t.team_id AS id, COALESCE(NULLIF(t.team_alias, ''), t.team_id) AS name,
               COALESCE(t.organization_id = current_team.organization_id, false) AS in_organization
        FROM "LiteLLM_TeamTable" t
        LEFT JOIN "LiteLLM_TeamTable" current_team ON current_team.team_id = $1
        WHERE NOT t.blocked AND (t.team_id = $1 OR t.organization_id = current_team.organization_id)
        ORDER BY name, id
        """,
        auth.team_id,
    )
    return tuple(HostedConnectorTeam.model_validate(row) for row in rows)


def connector(server: MCPServer, authorized: frozenset[str]) -> HostedConnector:
    def state() -> State:
        if server.is_client_forwarded_token or server.delegate_auth_to_upstream:
            return "external"
        if server.is_byok or server.oauth_passthrough:
            return "external"
        if server.needs_user_oauth_token and server.server_id not in authorized:
            return "connect"
        return "connected"

    return HostedConnector(
        id=server.server_id,
        name=server.alias or server.server_name or server.server_id,
        description=server.mcp_info.get("description") if server.mcp_info else None,
        transport=server.transport,
        state=state(),
    )


async def catalog(db: PrismaClient, auth: UserAPIKeyAuth, servers: Sequence[MCPServer]) -> HostedConnectorCatalog:
    user_id: Final = hosted_user(auth)
    authorized: Final = frozenset(
        grant.get("server_id", "")
        for grant in await list_user_oauth_credentials(db, user_id)
        if grant.get("server_id") and oauth_grant_state(grant) != "absent"
    )
    pending: Final = await query_raw_rows(
        db.db,
        """SELECT alias FROM "LiteLLM_MCPServerTable" WHERE submitted_by = $1 AND approval_status = 'pending_review'""",
        user_id,
    )
    return HostedConnectorCatalog(
        action=action_for(auth),
        teams=await available_teams(db, auth),
        pending=tuple(str(row["alias"]) for row in pending if row.get("alias")),
        mcps=tuple(connector(server, authorized) for server in servers),
    )


def audience(setup: HostedConnectorSetup, teams: Sequence[HostedConnectorTeam]) -> tuple[str, ...]:
    if setup.audience != "teams" and setup.teams:
        raise HTTPException(422, "Unexpected teams.")
    if setup.audience == "personal":
        return ()
    if setup.audience == "organization":
        selected: Final = tuple(team.id for team in teams if team.in_organization)
        if not selected:
            raise HTTPException(403, "Select a team with an organization first.")
        return selected
    if not setup.teams or not set(setup.teams).issubset(team.id for team in teams):
        raise HTTPException(403, "Select an available team.")
    return tuple(dict.fromkeys(setup.teams))


def server_request(setup: HostedConnectorSetup, auth: UserAPIKeyAuth) -> AdminNewMCPServerRequest:
    user_id: Final = hosted_user(auth)
    if setup.action != action_for(auth):
        raise HTTPException(403, "Connector action is not available.")
    if setup.provider == "linear" and setup.region != "us":
        raise HTTPException(422, "Unexpected region.")
    if setup.action == "request" and any(
        (setup.token is not None, setup.audience != "personal", setup.teams, not setup.read_only)
    ):
        raise HTTPException(403, "Requests cannot include credentials or grants.")

    pylon: Final = setup.provider == "pylon"
    url: Final = (
        ("https://mcp.eu.usepylon.com" if setup.region == "eu" else "https://mcp.usepylon.com")
        if pylon
        else "https://mcp.linear.app/mcp"
    )
    reads: Final = (
        ["get_me", "search_issues", "get_issue", "get_issue_messages", "get_issue_threads", "get_account"]
        if pylon
        else ["get_team", "list_issues", "get_issue"]
    )
    writes: Final = ["create_issue_thread", "send_issue_note", "link_product_issue"] if pylon else ["save_issue"]
    token: Final = setup.token.get_secret_value() if setup.token is not None else None
    if token is not None and not re.fullmatch(r"[!-~]{1,4096}", token):
        raise HTTPException(422, "Invalid API token.")
    if token is not None and setup.audience == "personal":
        raise HTTPException(422, "Personal connections use OAuth.")
    if setup.audience != "personal" and not token:
        raise HTTPException(422, "Shared connections require an API token.")
    # Identifiers are gateway-wide. Keep personal registrations distinct and retries idempotent.
    owner: Final = hashlib.sha256(f"{setup.provider}:{user_id}".encode()).hexdigest()[:12]
    label: Final = f"{setup.provider}_shared" if token else f"{setup.provider}_personal_{owner}"
    return AdminNewMCPServerRequest(
        alias=label,
        server_name=label,
        transport=MCPTransport.http,
        url=url,
        auth_type=MCPAuth.bearer_token if token else MCPAuth.oauth2,
        oauth2_flow=None if token else "authorization_code",
        credentials={"auth_value": token} if token else None,
        allowed_tools=reads if setup.read_only else [*reads, *writes],
        allow_all_keys=False,
    )
