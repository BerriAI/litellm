"""The proxy-API side of the native-client sign-in: turning a consented OAuth grant into
the same per-user credential ``lite login`` stores, so the bearer a CLI obtains through
the browser flow is accepted on every proxy route with user and team attribution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

from fastapi import HTTPException, Request

from litellm.constants import CLI_JWT_EXPIRATION_HOURS
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy._types import LiteLLM_UserTable, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken, effective_user_role
from litellm.proxy.auth.auth_utils import get_request_route
from litellm.proxy.auth.hosted_grant import HostedGrant, require_hosted_model_request
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.management_endpoints.ui_sso import (
    CliSsoTeamDetail,
    fetch_cli_sso_team_details,
    selected_cli_sso_team_detail,
)
from litellm.proxy.mcp_server.bridge_token_flow import load_active_user_by_id
from litellm.proxy.mcp_server.gateway_dcr_flow import (
    ConsentTeam,
    MintedProxyCredential,
    ProxyCredentialMintFailure,
    ReloadUserFailure,
)
from litellm.proxy.mcp_server.hosted_deployment import (
    HOSTED_DEPLOYMENT_ID,
    connected_moyai_url,
    is_connected_deployment,
)
from litellm.types.proxy.agent_identity import AgentStamp


async def lookup_consent_teams(user_id: str) -> tuple[ConsentTeam, ...] | ReloadUserFailure:
    return await _consent_teams(await load_active_user_by_id(user_id))


async def lookup_consent_teams_from_database(user_id: str) -> tuple[ConsentTeam, ...] | ReloadUserFailure:
    """The same teams read from the database row, for a grant that is consumed once it is settled: the
    membership the minter will re-check must be the membership the team was picked from."""
    return await _consent_teams(await load_active_user_by_id(user_id, source="database"))


async def _consent_teams(user: LiteLLM_UserTable | ReloadUserFailure) -> tuple[ConsentTeam, ...] | ReloadUserFailure:
    if isinstance(user, str):
        return user
    details: Final = await _team_details(user.teams)
    if details is None:
        return "unavailable"
    return tuple(
        ConsentTeam(team_id=detail.team_id, team_alias=detail.team_alias)
        for detail in details
        if detail.team_id is not None
    )


async def mint_proxy_credential(
    user_id: str,
    team_id: str | None,
    *,
    allowed_routes: Sequence[str] | None = None,
    expires_in: int | None = None,
    dpop_jkt: str | None = None,
    hosted_deployment_id: str | None = None,
    agent: AgentStamp | None = None,
) -> MintedProxyCredential | ProxyCredentialMintFailure:
    """Mint the ``lite login`` credential for a consented grant. Membership is checked
    live against the database row, so a team the user left between consent and redemption (or between refreshes)
    refuses the grant instead of minting a credential attributed to a team they are no
    longer on. The team is exactly the one the consent page sealed into the grant; nothing
    is picked on the user's behalf here, so a refresh can never move the credential, and a
    grant that names no team is refused for a user with a live team to pick from (the same
    rule ``lite login`` applies), so a user cannot step outside their teams' attribution by
    posting the consent form without one. Memberships whose team rows are gone count as no
    team at all, the way ``lite login`` treats them, so they can never lock a user out. The
    user row handed to the minter carries no team list, exactly like ``lite login``'s, so
    the minter's own first-team fallback stays inert. The credential carries the role the
    proxy already enforces for the user on every request, so a row with no role (JWT auth's
    upsert writes none) mints as an internal user instead of being refused. ``allowed_routes``
    narrows the credential to those route groups, the way a virtual key's ``allowed_routes`` does,
    for a grant whose scope asked for less than the full credential. ``expires_in`` shortens the
    credential's lifetime and ``dpop_jkt`` binds it to a client key every request must prove, for one
    that will live on a server instead of the user's machine."""
    user: Final = await _active_grant_user(user_id, team_id)
    if isinstance(user, str):
        return user
    details: Final = await _team_details((team_id,)) if team_id is not None else ()
    if details is None:
        return "unavailable"
    selected: Final = selected_cli_sso_team_detail(details, team_id)
    if selected is None:
        return "not_a_member"
    role: Final = effective_user_role(user.user_role).value
    key: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=LiteLLM_UserTable(user_id=user.user_id, user_role=role, models=user.models),
        team_id=team_id,
        team_alias=selected.team_alias,
        team_models=selected.team_models,
        team_model_aliases=selected.team_model_aliases,
        allowed_routes=allowed_routes,
        expires_in_seconds=expires_in,
        dpop_jkt=dpop_jkt,
        hosted_deployment_id=hosted_deployment_id,
        agent=agent,
    )
    return MintedProxyCredential(
        key=key,
        expires_in=expires_in or CLI_JWT_EXPIRATION_HOURS * 3600,
        user_id=user.user_id,
        team_id=team_id,
        user_role=role,
    )


async def _active_grant_user(user_id: str, team_id: str | None) -> LiteLLM_UserTable | ProxyCredentialMintFailure:
    user: Final = await load_active_user_by_id(user_id, source="database")
    if isinstance(user, str):
        return user
    if team_id is not None and team_id not in user.teams:
        return "not_a_member"
    if team_id is None and user.teams:
        details: Final = await _team_details(user.teams)
        if details is None:
            return "unavailable"
        if any(team.team_id is not None for team in details):
            return "team_required"
    return user


async def authorize_hosted_request(
    caller: UserAPIKeyAuth, request: Request, body: Mapping[str, object]
) -> UserAPIKeyAuth:
    grant: Final = HostedGrant.from_credential(caller)
    if grant is None:
        return caller
    if RouteChecks.require_hosted_operation(grant, get_request_route(request), caller, request) == "model":
        require_hosted_model_request(
            body,
            request.path_params.get("model")
            or request.path_params.get("model_name")
            or request.query_params.get("model"),
        )
        return caller
    metadata: Final = as_str_mapping(attribute_or_none(caller, "metadata")) or {}
    if not is_connected_deployment(metadata.get(HOSTED_DEPLOYMENT_ID), await connected_moyai_url()):
        raise HTTPException(403, "This Moyai deployment is no longer connected")
    return await _current_resource_caller(caller)


async def _current_resource_caller(caller: UserAPIKeyAuth) -> UserAPIKeyAuth:
    from litellm.proxy.auth.auth_checks import get_object_permission, get_team_object
    from litellm.proxy.management.teams.authz import is_team_member
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if not caller.user_id or prisma_client is None:
        raise HTTPException(503, "Gateway identity is unavailable")
    user: Final = await _active_grant_user(caller.user_id, caller.team_id)
    if isinstance(user, str):
        if user in {"not_a_member", "team_required"}:
            raise HTTPException(403, "Sign in again to select a current team")
        raise HTTPException(401 if user == "no_active_key" else 503, "Gateway identity is unavailable")
    team: Final = (
        await get_team_object(
            team_id=caller.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
            for_auth=True,
            auth_user_id=caller.user_id,
        )
        if caller.team_id
        else None
    )
    if team is not None and (team.blocked or not is_team_member(caller, team)):
        raise HTTPException(403, "The selected team is unavailable")
    if team is not None and team.object_permission_id and team.object_permission is None:
        raise HTTPException(503, "Team permissions are unavailable")
    own: Final = (
        await get_object_permission(
            object_permission_id=user.object_permission_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
        )
        if user.object_permission_id
        else user.object_permission
    )
    if user.object_permission_id and own is None:
        raise HTTPException(403, "User permissions are unavailable")
    current: Final = caller.model_copy(
        update=MappingProxyType(
            {
                "user_role": effective_user_role(user.user_role),
                "object_permission_id": user.object_permission_id,
                "object_permission": own,
                "team_object_permission": team.object_permission if team else None,
                "team_object_permission_id": team.object_permission_id if team else None,
                "org_id": team.organization_id if team else user.organization_id,
            }
        )
    )
    current.bind_delegated_user()
    return current


async def _team_details(teams: Sequence[str]) -> tuple[CliSsoTeamDetail, ...] | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # rebound after startup, so read it per call

    if prisma_client is None:
        return None
    return await fetch_cli_sso_team_details(prisma_client, teams)
