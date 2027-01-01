"""Regression tests for raw-JWT DB-team-fallback MCP access (#50598)."""

from __future__ import annotations

import base64
import time
from types import SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jwt import encode as jwt_encode
from pydantic import TypeAdapter
from starlette.requests import Request

from litellm.models.access_group import LiteLLM_AccessGroupTable
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.organization import LiteLLM_OrganizationTable
from litellm.models.team import LiteLLM_TeamTable
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import (
    JWTAuthBuilderResult,
    LiteLLM_JWTAuth,
    LitellmUserRoles,
    RoleMapping,
    UserAPIKeyAuth,
)
from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.host import identity as auth_identity
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.mcp_server.ui_session_utils import granted_toolset_ids
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _make_jwt_result(
    *,
    teams: list[str],
    selected_team_id: str | None,
    jwt_claims: dict[str, object] | None = None,
    is_proxy_admin: bool = False,
    org_id: str | None = None,
    end_user_id: str | None = None,
    agent_id: str | None = None,
    selected_team: LiteLLM_TeamTable | None = None,
) -> JWTAuthBuilderResult:
    user: Final = LiteLLM_UserTable(user_id="user-1", teams=teams)
    team_obj: Final = (
        selected_team
        if selected_team is not None
        else (
            LiteLLM_TeamTable(team_id=selected_team_id, models=["no-default-models"])
            if selected_team_id is not None
            else None
        )
    )
    return JWTAuthBuilderResult(
        is_proxy_admin=is_proxy_admin,
        team_object=team_obj,
        user_object=user,
        end_user_object=None,
        org_object=None,
        token="raw-jwt-token",
        team_id=selected_team_id,
        user_id="user-1",
        user_email="user-1@example.com",
        end_user_id=end_user_id,
        org_id=org_id,
        team_membership=None,
        jwt_claims=jwt_claims if jwt_claims is not None else {"oid": "user-1"},
        agent_id=agent_id,
    )


def _never_load_db_object(_value: object) -> bool:
    return False


_TOOL_LIST_ADAPTER: Final = TypeAdapter(list[dict[str, object]])
_JSON_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, object])


def _setup_mcp_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    teams: dict[str, LiteLLM_TeamTable],
    access_groups: dict[str, LiteLLM_AccessGroupTable] | None = None,
    orgs: dict[str, LiteLLM_OrganizationTable] | None = None,
    servers: dict[str, MCPServer],
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    groups: Final = access_groups or {}
    org_map: Final = orgs or {}

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id not in teams:
            raise auth_checks.TeamNotFoundError(team_id=team_id)
        return teams[team_id]

    async def _get_access_object(access_group_id: str, **_: object) -> LiteLLM_AccessGroupTable:
        if access_group_id not in groups:
            raise KeyError(access_group_id)
        return groups[access_group_id]

    async def _get_org_object(org_id: str, **_: object) -> LiteLLM_OrganizationTable | None:
        return org_map.get(org_id)

    obj_perms: Final[dict[str, LiteLLM_ObjectPermissionTable]] = {}
    for team_row in teams.values():
        if team_row.object_permission is not None and team_row.object_permission_id:
            obj_perms[team_row.object_permission_id] = team_row.object_permission
    for org_row in org_map.values():
        if org_row.object_permission is not None and org_row.object_permission_id:
            obj_perms[org_row.object_permission_id] = org_row.object_permission

    async def _get_object_permission(object_permission_id: str, **_: object) -> LiteLLM_ObjectPermissionTable | None:
        return obj_perms.get(object_permission_id)

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "should_load_db_object", _never_load_db_object)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock())
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_access_object", _get_access_object)
    monkeypatch.setattr(auth_checks, "get_org_object", _get_org_object)
    monkeypatch.setattr(auth_checks, "get_object_permission", _get_object_permission)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "_check_team_member_budget", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(return_value=None))
    monkeypatch.setattr(global_mcp_server_manager, "registry", dict(servers))
    monkeypatch.setattr(global_mcp_server_manager, "resolve_toolset_tool_permissions", AsyncMock(return_value={}))


def _mcp_server(server_id: str, *, allow_all_keys: bool = False) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=server_id,
        server_name=server_id,
        url=f"https://{server_id}.example.com",
        transport=MCPTransport.http,
        allow_all_keys=allow_all_keys,
    )


def _auth_for_db_fallback(
    *,
    teams: list[str],
    selected_team_id: str,
    jwt_config: LiteLLM_JWTAuth | None = None,
    team_header_value: str | None = None,
    requested_model: str | None = None,
    jwt_claims: dict[str, object] | None = None,
    org_id: str | None = None,
    end_user_id: str | None = None,
    agent_id: str | None = None,
    selected_team: LiteLLM_TeamTable | None = None,
) -> UserAPIKeyAuth:
    config: Final = jwt_config or LiteLLM_JWTAuth(
        user_id_jwt_field="oid",
        fallback_to_db_teams=True,
        enforce_team_based_model_access=True,
    )
    claims_dict: Final[dict[str, object]] = jwt_claims if jwt_claims is not None else {"oid": "user-1"}
    base: Final = _make_jwt_result(
        teams=teams,
        selected_team_id=selected_team_id,
        jwt_claims=claims_dict,
        org_id=org_id,
        end_user_id=end_user_id,
        agent_id=agent_id,
        selected_team=selected_team,
    )
    fallback_ids: Final = proxy_jwt.db_fallback_team_ids(
        base,
        config,
        verified_claims=claims_dict,
        team_header_value=team_header_value,
        requested_model=requested_model,
    )
    enriched: Final = JWTAuthBuilderResult(
        is_proxy_admin=base["is_proxy_admin"],
        team_object=base["team_object"],
        user_object=base["user_object"],
        end_user_object=base["end_user_object"],
        org_object=base["org_object"],
        token=base["token"],
        team_id=base["team_id"],
        user_id=base["user_id"],
        user_email=base["user_email"],
        end_user_id=base["end_user_id"],
        org_id=base["org_id"],
        team_membership=base["team_membership"],
        jwt_claims=base["jwt_claims"],
        jwt_db_fallback_team_ids=fallback_ids,
        agent_id=base["agent_id"],
    )
    return proxy_jwt.auth_from_result(enriched)


def test_user_api_key_auth_strips_caller_supplied_jwt_db_fallback_team_ids() -> None:
    direct: Final = UserAPIKeyAuth(
        user_id="user-1",
        team_id="department",
        jwt_db_fallback_team_ids=("department", "mcp-entitlement"),
    )
    validated: Final = UserAPIKeyAuth.model_validate(
        {
            "user_id": "user-1",
            "team_id": "department",
            "jwt_db_fallback_team_ids": ("department", "mcp-entitlement"),
        }
    )
    assert direct.jwt_db_fallback_team_ids is None
    assert validated.jwt_db_fallback_team_ids is None


def test_db_fallback_team_ids_respects_explicit_team_and_model_boundaries() -> None:
    base_config: Final = LiteLLM_JWTAuth(
        user_id_jwt_field="oid",
        team_id_jwt_field="team_id",
        team_ids_jwt_field="team_ids",
        team_alias_jwt_field="team_alias",
        fallback_to_db_teams=True,
        enforce_team_based_model_access=True,
    )
    default_claims: Final[dict[str, object]] = {"oid": "user-1"}
    base_result: Final = _make_jwt_result(
        teams=["department", "mcp-entitlement"],
        selected_team_id="department",
        jwt_claims=default_claims,
    )

    assert proxy_jwt.db_fallback_team_ids(base_result, base_config, verified_claims=default_claims) == (
        "department",
        "mcp-entitlement",
    )
    assert (
        proxy_jwt.db_fallback_team_ids(
            base_result, base_config, verified_claims=default_claims, team_header_value="department"
        )
        is None
    )
    assert (
        proxy_jwt.db_fallback_team_ids(
            base_result, base_config, verified_claims=default_claims, requested_model="gpt-4o"
        )
        is None
    )
    assert (
        proxy_jwt.db_fallback_team_ids(
            base_result,
            LiteLLM_JWTAuth(user_id_jwt_field="oid", fallback_to_db_teams=False),
            verified_claims=default_claims,
        )
        is None
    )
    assert (
        proxy_jwt.db_fallback_team_ids(
            _make_jwt_result(
                teams=["department", "mcp-entitlement"], selected_team_id="department", is_proxy_admin=True
            ),
            base_config,
            verified_claims=default_claims,
        )
        is None
    )
    assert (
        proxy_jwt.db_fallback_team_ids(
            _make_jwt_result(teams=["department", "mcp-entitlement"], selected_team_id=None),
            base_config,
            verified_claims=default_claims,
        )
        is None
    )
    assert (
        proxy_jwt.db_fallback_team_ids(
            _make_jwt_result(teams=["department"], selected_team_id="department"),
            base_config,
            verified_claims=default_claims,
        )
        is None
    )
    team_id_claims: Final[dict[str, object]] = {"oid": "user-1", "team_id": "department"}
    assert (
        proxy_jwt.db_fallback_team_ids(
            _make_jwt_result(
                teams=["department", "mcp-entitlement"],
                selected_team_id="department",
                jwt_claims=team_id_claims,
            ),
            base_config,
            verified_claims=team_id_claims,
        )
        is None
    )
    team_ids_claims: Final[dict[str, object]] = {"oid": "user-1", "team_ids": ["department"]}
    assert (
        proxy_jwt.db_fallback_team_ids(
            _make_jwt_result(
                teams=["department", "mcp-entitlement"],
                selected_team_id="department",
                jwt_claims=team_ids_claims,
            ),
            base_config,
            verified_claims=team_ids_claims,
        )
        is None
    )
    team_alias_claims: Final[dict[str, object]] = {"oid": "user-1", "team_alias": "dept-alias"}
    assert (
        proxy_jwt.db_fallback_team_ids(
            _make_jwt_result(
                teams=["department", "mcp-entitlement"],
                selected_team_id="department",
                jwt_claims=team_alias_claims,
            ),
            base_config,
            verified_claims=team_alias_claims,
        )
        is None
    )
    rbac_config: Final = LiteLLM_JWTAuth(
        object_id_jwt_field="sub",
        roles_jwt_field="roles",
        role_mappings=[RoleMapping(role="team-token", internal_role=LitellmUserRoles.TEAM)],
        fallback_to_db_teams=True,
    )
    rbac_claims: Final[dict[str, object]] = {"sub": "department", "roles": ["team-token"]}
    assert (
        proxy_jwt.db_fallback_team_ids(
            _make_jwt_result(
                teams=["department", "mcp-entitlement"],
                selected_team_id="department",
                jwt_claims=rbac_claims,
            ),
            rbac_config,
            verified_claims=rbac_claims,
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_order",
    [
        pytest.param(["department", "mcp-entitlement"], id="department-first"),
        pytest.param(["mcp-entitlement", "department"], id="entitlement-first"),
    ],
)
async def test_raw_jwt_mcp_access_is_independent_of_db_team_order(
    monkeypatch: pytest.MonkeyPatch,
    team_order: list[str],
) -> None:
    """Reproduces #50598: department before entitlement team must yield the same MCP access as the reverse."""
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    _setup_mcp_world(
        monkeypatch,
        teams={
            "department": LiteLLM_TeamTable(team_id="department", models=["no-default-models"]),
            "mcp-entitlement": LiteLLM_TeamTable(
                team_id="mcp-entitlement",
                models=["no-default-models"],
                access_group_ids=["ag-mock-mcp"],
            ),
        },
        access_groups={
            "ag-mock-mcp": LiteLLM_AccessGroupTable(
                access_group_id="ag-mock-mcp",
                access_group_name="mock-mcp-access",
                access_mcp_server_ids=["mock-mcp-id"],
            ),
        },
        servers={"mock-mcp-id": _mcp_server("mock-mcp-id")},
    )

    auth: Final = _auth_for_db_fallback(teams=team_order, selected_team_id=team_order[0])
    assert await MCPRequestHandler.get_allowed_mcp_servers(auth) == ["mock-mcp-id"]
    assert "mock-mcp-id" in await global_mcp_server_manager.get_allowed_mcp_servers(auth)
    assert await MCPRequestHandler.get_allowed_tools_for_server("mock-mcp-id", auth) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "teams_list",
    [
        pytest.param(["department"], id="single-department"),
        pytest.param(["department-a", "department-b"], id="two-departments-without-mcp"),
    ],
)
async def test_raw_jwt_users_without_mcp_entitlement_remain_denied(
    monkeypatch: pytest.MonkeyPatch,
    teams_list: list[str],
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    _setup_mcp_world(
        monkeypatch,
        teams={team_id: LiteLLM_TeamTable(team_id=team_id, models=["no-default-models"]) for team_id in teams_list},
        servers={"mock-mcp-id": _mcp_server("mock-mcp-id")},
    )

    auth: Final = _auth_for_db_fallback(teams=teams_list, selected_team_id=teams_list[0])
    assert await MCPRequestHandler.get_allowed_mcp_servers(auth) == []
    assert "mock-mcp-id" not in await global_mcp_server_manager.get_allowed_mcp_servers(auth)
    if len(teams_list) > 1:
        assert await MCPRequestHandler.get_allowed_tools_for_server("mock-mcp-id", auth) == []


@pytest.mark.asyncio
async def test_raw_jwt_explicit_team_header_stays_pinned_to_selected_team(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_mcp_world(
        monkeypatch,
        teams={
            "department": LiteLLM_TeamTable(team_id="department", models=["no-default-models"]),
            "mcp-entitlement": LiteLLM_TeamTable(
                team_id="mcp-entitlement",
                models=["no-default-models"],
                object_permission_id="perm-mcp",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-mcp",
                    mcp_servers=["mock-mcp-id"],
                ),
            ),
        },
        servers={"mock-mcp-id": _mcp_server("mock-mcp-id")},
    )

    pinned_dept: Final = _auth_for_db_fallback(
        teams=["department", "mcp-entitlement"],
        selected_team_id="department",
        team_header_value="department",
    )
    assert pinned_dept.jwt_db_fallback_team_ids is None
    assert await MCPRequestHandler.get_allowed_mcp_servers(pinned_dept) == []

    pinned_entitlement: Final = _auth_for_db_fallback(
        teams=["department", "mcp-entitlement"],
        selected_team_id="mcp-entitlement",
        team_header_value="mcp-entitlement",
    )
    assert pinned_entitlement.jwt_db_fallback_team_ids is None
    assert await MCPRequestHandler.get_allowed_mcp_servers(pinned_entitlement) == ["mock-mcp-id"]


@pytest.mark.asyncio
async def test_raw_jwt_unions_multiple_granting_teams_tools_toolsets_billing_and_guardrails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    _setup_mcp_world(
        monkeypatch,
        teams={
            "department": LiteLLM_TeamTable(team_id="department", models=["gpt-4"]),
            "team-a": LiteLLM_TeamTable(
                team_id="team-a",
                team_alias="alpha",
                metadata={"guardrails": ["team-a-guard"], "mcp_rpm_limit": {"srv-a": 5}},
                object_permission_id="perm-a",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-a",
                    mcp_servers=["srv-a"],
                    mcp_tool_permissions={"srv-a": ["read"]},
                    mcp_toolsets=["toolset-a"],
                ),
            ),
            "team-b": LiteLLM_TeamTable(
                team_id="team-b",
                team_alias="beta",
                metadata={"guardrails": ["team-b-guard"], "mcp_rpm_limit": {"srv-b": 3}},
                object_permission_id="perm-b",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-b",
                    mcp_servers=["srv-b"],
                    mcp_toolsets=["toolset-b"],
                ),
            ),
        },
        servers={
            "srv-a": _mcp_server("srv-a"),
            "srv-b": _mcp_server("srv-b"),
            "srv-c": _mcp_server("srv-c"),
            "srv-open": _mcp_server("srv-open", allow_all_keys=True),
        },
    )

    async def _resolve_toolsets(toolset_ids: list[str], **_: object) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        if "toolset-a" in toolset_ids:
            result["srv-a"] = ["read"]
        if "toolset-b" in toolset_ids:
            result["srv-b"] = ["echo"]
        return result

    monkeypatch.setattr(global_mcp_server_manager, "resolve_toolset_tool_permissions", _resolve_toolsets)

    auth: Final = _auth_for_db_fallback(
        teams=["department", "team-a", "team-b"],
        selected_team_id="department",
    )

    assert set(await MCPRequestHandler.get_allowed_mcp_servers(auth)) == {"srv-a", "srv-b"}
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-a", auth) == ["read"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-b", auth) == ["echo"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-c", auth) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-open", auth) is None
    assert await granted_toolset_ids(auth) == frozenset({"toolset-a", "toolset-b"})

    server_b: Final = global_mcp_server_manager.registry["srv-b"]
    billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        auth,
        "srv-b-echo",
        scoped_server=server_b,
        native_tool_name="echo",
        allowed_mcp_servers=[server_b],
    )
    assert billed.team_id == "team-b"
    assert billed.team_alias == "beta"

    guardrail_call_auth: Final = await MCPRequestHandler.guardrail_auth_for_call(
        None,
        auth,
        server_b,
        "echo",
        allowed_mcp_servers=[server_b],
    )
    assert guardrail_call_auth is not None
    assert guardrail_call_auth.team_id == "team-b"

    listing_guardrail_auths: Final = await MCPRequestHandler.guardrail_auths_for_listing(auth, server_b)
    assert tuple(item.team_id for item in listing_guardrail_auths) == ("team-b",)

    rpm_limits: Final = await MCPRequestHandler.personal_key_team_rpm_limits(auth, server_b, "echo")
    assert rpm_limits == {"team-b": {"srv-b": 3}}


@pytest.mark.asyncio
async def test_raw_jwt_blocked_over_budget_and_org_ceilings_are_enforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    async def _spend_from_fallback(*, fallback_spend: float, **_: object) -> float:
        return fallback_spend

    _setup_mcp_world(
        monkeypatch,
        teams={
            "department": LiteLLM_TeamTable(team_id="department", organization_id="org-1"),
            "blocked-team": LiteLLM_TeamTable(
                team_id="blocked-team",
                blocked=True,
                object_permission_id="perm-blocked",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-blocked",
                    mcp_servers=["srv-blocked"],
                ),
            ),
            "over-budget-team": LiteLLM_TeamTable(
                team_id="over-budget-team",
                max_budget=1.0,
                spend=5.0,
                object_permission_id="perm-budget",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-budget",
                    mcp_servers=["srv-budget"],
                ),
            ),
            "org1-entitlement": LiteLLM_TeamTable(
                team_id="org1-entitlement",
                organization_id="org-1",
                object_permission_id="perm-org1",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-org1",
                    mcp_servers=["srv-allowed", "srv-capped"],
                ),
            ),
            "org2-entitlement": LiteLLM_TeamTable(
                team_id="org2-entitlement",
                organization_id="org-2",
                object_permission_id="perm-org2",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-org2",
                    mcp_servers=["srv-org2"],
                ),
            ),
        },
        orgs={
            "org-1": LiteLLM_OrganizationTable(
                organization_id="org-1",
                organization_alias="Org 1",
                budget_id="b-1",
                created_by="admin",
                updated_by="admin",
                object_permission_id="perm-org-ceiling",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-org-ceiling",
                    mcp_servers=["srv-allowed"],
                ),
            ),
        },
        servers={
            "srv-blocked": _mcp_server("srv-blocked"),
            "srv-budget": _mcp_server("srv-budget"),
            "srv-allowed": _mcp_server("srv-allowed"),
            "srv-capped": _mcp_server("srv-capped"),
            "srv-org2": _mcp_server("srv-org2"),
        },
    )
    monkeypatch.setattr(proxy_server, "get_current_spend", _spend_from_fallback)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "budget_alerts", AsyncMock())

    # 1. No org_id in JWT: blocked/over-budget teams grant nothing; org-1 ceiling caps org1-entitlement
    #    without turning department (no MCP grants) into a grant.
    dept_only_in_org1: Final = _auth_for_db_fallback(
        teams=["department", "blocked-team"],
        selected_team_id="department",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(dept_only_in_org1) == []

    no_org_jwt: Final = _auth_for_db_fallback(
        teams=["department", "blocked-team", "over-budget-team", "org1-entitlement"],
        selected_team_id="department",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(no_org_jwt) == ["srv-allowed"]

    # 2. Explicit org_id="org-1" in JWT: team in org-2 must grant nothing.
    org1_jwt: Final = _auth_for_db_fallback(
        teams=["department", "org1-entitlement", "org2-entitlement"],
        selected_team_id="department",
        org_id="org-1",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(org1_jwt) == ["srv-allowed"]


@pytest.mark.asyncio
async def test_identity_project_stamps_db_fallback_teams_only_for_modelless_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises auth_identity.project directly for RustIdentity.Jwt projection."""
    jwt_config: Final = LiteLLM_JWTAuth(
        user_id_jwt_field="oid",
        fallback_to_db_teams=True,
        enforce_team_based_model_access=True,
    )
    user_obj: Final = LiteLLM_UserTable(user_id="user-a", teams=["department", "mcp-entitlement"])
    dept: Final = LiteLLM_TeamTable(team_id="department", models=["no-default-models"])

    class _FakeJwtIdentity:
        is_proxy_admin = False
        team_id = "department"
        team = dept
        user_id = "user-a"
        user_email = "user-a@example.com"
        user = user_obj
        org_id = None
        org = None
        end_user_id = None
        end_user = None
        membership = None
        claims: Final[dict[str, object]] = {"oid": "user-a"}
        agent_id = None
        managed_agent = None

    monkeypatch.setattr(auth_identity.RustIdentity, "Jwt", _FakeJwtIdentity)

    from litellm.proxy.auth.host.python import PythonAuthHost
    from litellm.rust_bridge._rust import RustAuthOutcome

    def _host_with_headers(headers: list[tuple[bytes, bytes]]) -> PythonAuthHost:
        scope: Final = {"type": "http", "method": "GET", "path": "/v1/mcp/tools", "headers": headers}
        return cast(
            "PythonAuthHost",
            SimpleNamespace(
                api_key="raw-jwt",
                parent_otel_span=None,
                litellm_jwtauth=jwt_config,
                http=SimpleNamespace(request=Request(scope)),
            ),
        )

    outcome: Final = cast("RustAuthOutcome", SimpleNamespace(identity=_FakeJwtIdentity()))

    modelless_auth: Final = await auth_identity.project(
        outcome,
        _host_with_headers([]),
        requested_model=None,
    )
    assert modelless_auth.team_id == "department"
    assert modelless_auth.jwt_db_fallback_team_ids == ("department", "mcp-entitlement")

    header_auth: Final = await auth_identity.project(
        outcome,
        _host_with_headers([(b"x-litellm-team-id", b"department")]),
        requested_model=None,
    )
    assert header_auth.jwt_db_fallback_team_ids is None

    model_auth: Final = await auth_identity.project(
        outcome,
        _host_with_headers([]),
        requested_model="gpt-4o",
    )
    assert model_auth.jwt_db_fallback_team_ids is None


def test_e2e_raw_jwt_http_v1_mcp_tools_and_native_mcp_server_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end FastAPI test driving real RustAuth RS256 JWT verification through
    GET /v1/mcp/tools and native /mcp server authorization for User A, User B, User C,
    and explicit x-litellm-team-id."""
    from mcp.types import Tool as MCPTool

    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.host.python import PythonAuthHost
    from litellm.proxy.common_utils.state_cache import StateCache
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.mcp_management_endpoints import router as mcp_mgmt_router
    from litellm.proxy.mcp_server import operations as mcp_operations
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_numbers: Final = private_key.public_key().public_numbers()

    def _b64u(num: int) -> str:
        length: Final = (num.bit_length() + 7) // 8
        return base64.urlsafe_b64encode(num.to_bytes(length, "big")).rstrip(b"=").decode("ascii")

    jwks_doc: Final[dict[str, object]] = {
        "keys": [
            {
                "kty": "RSA",
                "kid": "test-kid-1",
                "alg": "RS256",
                "use": "sig",
                "n": _b64u(pub_numbers.n),
                "e": _b64u(pub_numbers.e),
            }
        ]
    }

    def _mint_jwt(oid: str) -> str:
        now: Final = int(time.time())
        return jwt_encode(
            {
                "iss": "https://issuer.local",
                "aud": "litellm-test",
                "oid": oid,
                "upn": f"{oid}@example.com",
                "iat": now,
                "exp": now + 3600,
            },
            private_key,
            algorithm="RS256",
            headers={"kid": "test-kid-1"},
        )

    jwt_config: Final = LiteLLM_JWTAuth(
        user_id_jwt_field="oid",
        user_email_jwt_field="upn",
        user_id_upsert=False,
        fallback_to_db_teams=True,
        enforce_team_based_model_access=True,
        team_allowed_routes=["/v1/mcp/tools", "/mcp", "/mcp/"],
        issuers=[
            {
                "issuer": "https://issuer.local",
                "audience": ["litellm-test"],
                "jwks_url": "https://issuer.local/.well-known/jwks.json",
            }
        ],
    )

    users: Final[dict[str, LiteLLM_UserTable]] = {
        "user-a": LiteLLM_UserTable(
            user_id="user-a",
            user_email="user-a@example.com",
            user_role=LitellmUserRoles.INTERNAL_USER.value,
            teams=["department", "mcp-entitlement"],
            models=["no-default-models"],
        ),
        "user-b": LiteLLM_UserTable(
            user_id="user-b",
            user_email="user-b@example.com",
            user_role=LitellmUserRoles.INTERNAL_USER.value,
            teams=["mcp-entitlement", "department"],
            models=["no-default-models"],
        ),
        "user-c": LiteLLM_UserTable(
            user_id="user-c",
            user_email="user-c@example.com",
            user_role=LitellmUserRoles.INTERNAL_USER.value,
            teams=["department"],
            models=["no-default-models"],
        ),
    }
    from litellm.proxy._types import Member

    teams: Final[dict[str, LiteLLM_TeamTable]] = {
        "department": LiteLLM_TeamTable(
            team_id="department",
            models=["no-default-models"],
            members_with_roles=[
                Member(user_id="user-a", role="user"),
                Member(user_id="user-b", role="user"),
                Member(user_id="user-c", role="user"),
            ],
        ),
        "mcp-entitlement": LiteLLM_TeamTable(
            team_id="mcp-entitlement",
            models=["no-default-models"],
            access_group_ids=["ag-mock-mcp"],
            members_with_roles=[
                Member(user_id="user-a", role="user"),
                Member(user_id="user-b", role="user"),
            ],
        ),
    }
    access_groups: Final[dict[str, LiteLLM_AccessGroupTable]] = {
        "ag-mock-mcp": LiteLLM_AccessGroupTable(
            access_group_id="ag-mock-mcp",
            access_group_name="mock-mcp-access",
            access_mcp_server_ids=["mock-mcp-id"],
        ),
    }
    mock_server: Final = _mcp_server("mock-mcp-id")

    from litellm.proxy.auth.host import facts as host_facts
    from litellm.proxy.auth.host import python as host_python
    from litellm.proxy.auth.resolvers import grants as auth_grants

    async def _get_user_object(user_id: str | None = None, **_: object) -> LiteLLM_UserTable | None:
        return users.get(user_id or "")

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        if team_id not in teams:
            raise auth_checks.TeamNotFoundError(team_id=team_id)
        return teams[team_id]

    async def _get_access_object(access_group_id: str, **_: object) -> LiteLLM_AccessGroupTable:
        return access_groups[access_group_id]

    async def _fetch_json(self: PythonAuthHost, url: str) -> object:
        return jwks_doc

    async def _host_team(
        self: PythonAuthHost, team_id: str, upsert: bool
    ) -> host_facts.FoundTeam | host_facts.TeamMissing:
        team_row: Final = teams.get(team_id)
        if team_row is None:
            return host_facts.TeamMissing.ABSENT
        return host_facts.team_facts(team_row)

    async def _host_resolve_user_identity(
        self: PythonAuthHost,
        user_id: str | None,
        user_email: str | None,
        sso_user_id: str | None,
        upsert: bool,
        team_id: str | None,
        email_verified: bool | None,
    ) -> tuple[LiteLLM_UserTable, None] | None:
        user_row: Final = users.get(user_id or "")
        return None if user_row is None else (user_row, None)

    async def _list_tools_for_server(
        server: MCPServer,
        *args: object,
        **kwargs: object,
    ) -> list[MCPTool]:
        if server.server_id == "mock-mcp-id":
            return [
                MCPTool.model_validate(
                    {"name": "mock-mcp-id-echo", "description": "Echo test tool", "inputSchema": {"type": "object"}}
                )
            ]
        return []

    async def _host_bind_team_member(
        self: PythonAuthHost, team: LiteLLM_TeamTable, roster: object, user_id: str | None
    ) -> host_facts.FoundTeam:
        return host_facts.team_facts(team)

    fake_prisma: Final = MagicMock(db=MagicMock(litellm_config=MagicMock(find_unique=AsyncMock(return_value=None))))
    monkeypatch.setattr(proxy_server, "master_key", "sk-master-test")
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_jwt_auth": True})
    monkeypatch.setattr(proxy_server, "litellm_jwtauth", jwt_config)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "jwks_cache", StateCache())
    monkeypatch.setattr(proxy_server, "should_load_db_object", _never_load_db_object)
    monkeypatch.setattr(PythonAuthHost, "fetch_json", _fetch_json)
    monkeypatch.setattr(PythonAuthHost, "team", _host_team)
    monkeypatch.setattr(PythonAuthHost, "bind_team_member", _host_bind_team_member)
    monkeypatch.setattr(PythonAuthHost, "resolve_user_identity", _host_resolve_user_identity)
    monkeypatch.setattr(PythonAuthHost, "load_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(host_python, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_grants, "get_user_object", _get_user_object)
    monkeypatch.setattr(auth_checks, "get_user_object", _get_user_object)
    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_access_object", _get_access_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "_check_team_member_budget", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(global_mcp_server_manager, "registry", {"mock-mcp-id": mock_server})

    app: Final = FastAPI()
    app.include_router(mcp_mgmt_router)

    def _tool_names(content: bytes) -> list[str]:
        body: Final = _JSON_OBJECT_ADAPTER.validate_json(content)
        raw_tools: Final = _TOOL_LIST_ADAPTER.validate_python(body["tools"])
        return [str(tool["name"]) for tool in raw_tools]

    with patch.object(global_mcp_server_manager, "get_tools_from_server", side_effect=_list_tools_for_server):
        client: Final = TestClient(app)

        resp_a: Final = client.get("/v1/mcp/tools", headers={"Authorization": f"Bearer {_mint_jwt('user-a')}"})
        assert resp_a.status_code == 200, resp_a.text
        tools_a: Final = _tool_names(resp_a.content)

        resp_b: Final = client.get("/v1/mcp/tools", headers={"Authorization": f"Bearer {_mint_jwt('user-b')}"})
        assert resp_b.status_code == 200, resp_b.text
        tools_b: Final = _tool_names(resp_b.content)

        resp_c: Final = client.get("/v1/mcp/tools", headers={"Authorization": f"Bearer {_mint_jwt('user-c')}"})
        assert resp_c.status_code == 200, resp_c.text
        tools_c: Final = _tool_names(resp_c.content)

        resp_a_pinned_dept: Final = client.get(
            "/v1/mcp/tools",
            headers={
                "Authorization": f"Bearer {_mint_jwt('user-a')}",
                "x-litellm-team-id": "department",
            },
        )
        assert resp_a_pinned_dept.status_code == 200, resp_a_pinned_dept.text
        tools_a_pinned_dept: Final = _tool_names(resp_a_pinned_dept.content)

    assert tools_a == tools_b == ["mock-mcp-id-echo"]
    assert tools_c == []
    assert tools_a_pinned_dept == []

    # Also verify the native /mcp admission + server check path for User A vs User C
    import asyncio

    from litellm.proxy.auth import user_api_key_auth as user_api_key_auth_mod

    monkeypatch.setattr(user_api_key_auth_mod, "get_team_membership", AsyncMock(return_value=None))

    async def _check_native_mcp(oid: str, extra_headers: list[tuple[bytes, bytes]] | None = None) -> list[str]:
        headers_list: Final = [
            (b"authorization", f"Bearer {_mint_jwt(oid)}".encode("ascii")),
            *(extra_headers or []),
        ]
        scope: Final = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/",
            "headers": headers_list,
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
        }

        async def _empty_receive() -> dict[str, object]:
            return {"type": "http.request", "body": b"", "more_body": False}

        req: Final = Request(scope, receive=_empty_receive)
        auth_ctx: Final = await user_api_key_auth_mod.user_api_key_auth(request=req, api_key=f"Bearer {_mint_jwt(oid)}")
        allowed_servers: Final = await mcp_operations._get_allowed_mcp_servers(auth_ctx, None, None)
        return [srv.server_id for srv in allowed_servers if srv.server_id == "mock-mcp-id"]

    assert asyncio.run(_check_native_mcp("user-a")) == ["mock-mcp-id"]
    assert asyncio.run(_check_native_mcp("user-b")) == ["mock-mcp-id"]
    assert asyncio.run(_check_native_mcp("user-c")) == []
    assert asyncio.run(_check_native_mcp("user-a", [(b"x-litellm-team-id", b"department")])) == []


@pytest.mark.asyncio
async def test_apply_toolset_scope_preserves_org_ceiling_and_team_attribution_for_raw_jwt_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for BLOCK-1: /toolset/{name}/mcp must narrow per source instead of rewriting
    acting.object_permission onto an empty department team."""
    from fastapi import HTTPException

    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.mcp_server.server import apply_toolset_scope

    dept_team: Final = LiteLLM_TeamTable(
        team_id="department",
        team_alias="dept",
        metadata={"guardrails": ["dept-guard"]},
    )
    team_b: Final = LiteLLM_TeamTable(
        team_id="team-b",
        team_alias="beta",
        organization_id="org-b",
        metadata={"guardrails": ["team-b-guard"]},
        object_permission_id="perm-team-b",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-team-b",
            mcp_servers=["srv-allowed"],
            mcp_tool_permissions={"srv-allowed": ["echo", "extra"]},
            mcp_toolsets=["ts-b"],
        ),
    )
    _setup_mcp_world(
        monkeypatch,
        teams={"department": dept_team, "team-b": team_b},
        orgs={
            "org-b": LiteLLM_OrganizationTable(
                organization_id="org-b",
                organization_alias="Org B",
                budget_id="b-org-b",
                created_by="admin",
                updated_by="admin",
                object_permission_id="perm-org-b",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-org-b",
                    mcp_servers=["srv-allowed"],
                ),
            )
        },
        servers={
            "srv-allowed": _mcp_server("srv-allowed"),
            "srv-forbidden-by-org": _mcp_server("srv-forbidden-by-org"),
        },
    )

    async def _resolve_toolsets(toolset_ids: list[str], **_: object) -> dict[str, list[str]]:
        if "ts-b" in toolset_ids:
            return {
                "srv-allowed": ["echo"],
                "srv-forbidden-by-org": ["secret"],
            }
        return {}

    monkeypatch.setattr(global_mcp_server_manager, "resolve_toolset_tool_permissions", _resolve_toolsets)

    auth: Final = _auth_for_db_fallback(
        teams=["department", "team-b"],
        selected_team_id="department",
        selected_team=dept_team,
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(auth) == ["srv-allowed"]

    scoped: Final = await apply_toolset_scope(auth, "ts-b")
    assert scoped.mcp_toolset_id == "ts-b"
    assert scoped.object_permission is None
    assert await MCPRequestHandler.get_allowed_mcp_servers(scoped) == ["srv-allowed"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-allowed", scoped) == ["echo"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-forbidden-by-org", scoped) == []

    srv_allowed: Final = global_mcp_server_manager.registry["srv-allowed"]
    billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        scoped,
        "srv-allowed-echo",
        scoped_server=srv_allowed,
        native_tool_name="echo",
        allowed_mcp_servers=[srv_allowed],
    )
    assert billed.team_id == "team-b"
    assert billed.org_id == "org-b"
    assert billed.jwt_db_fallback_team_ids is None

    listing_guardrails: Final = await MCPRequestHandler.guardrail_auths_for_listing(scoped, srv_allowed)
    assert tuple(item.team_id for item in listing_guardrails) == ("team-b",)
    assert all(item.jwt_db_fallback_team_ids is None for item in listing_guardrails)

    assert await MCPRequestHandler.personal_key_attributing_source(scoped, "srv-allowed", "extra") is None

    with pytest.raises(HTTPException) as exc_info:
        await apply_toolset_scope(auth, "ts-ungranted")
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_raw_jwt_with_explicit_org_id_never_turns_org_ceiling_into_grant_on_empty_teams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for BLOCK-2: JWT org_id must cap granting teams without fabricating org-ceiling grants
    on empty teams."""
    _setup_mcp_world(
        monkeypatch,
        teams={
            "department": LiteLLM_TeamTable(team_id="department", models=["no-default-models"]),
            "department-2": LiteLLM_TeamTable(team_id="department-2", models=["no-default-models"]),
            "team-a": LiteLLM_TeamTable(
                team_id="team-a",
                organization_id="org-1",
                object_permission_id="perm-team-a",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-team-a",
                    mcp_servers=["srv-allowed"],
                ),
            ),
        },
        orgs={
            "org-1": LiteLLM_OrganizationTable(
                organization_id="org-1",
                organization_alias="Org 1",
                budget_id="b-org-1",
                created_by="admin",
                updated_by="admin",
                object_permission_id="perm-org-1",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-org-1",
                    mcp_servers=["srv-allowed", "srv-org-only"],
                    mcp_tool_permissions={"srv-allowed": ["read"]},
                ),
            )
        },
        servers={
            "srv-allowed": _mcp_server("srv-allowed"),
            "srv-org-only": _mcp_server("srv-org-only"),
        },
    )

    restricted_auth: Final = _auth_for_db_fallback(
        teams=["department", "team-a"],
        selected_team_id="department",
        org_id="org-1",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(restricted_auth) == ["srv-allowed"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-allowed", restricted_auth) == ["read"]

    empty_teams_auth: Final = _auth_for_db_fallback(
        teams=["department", "department-2"],
        selected_team_id="department",
        org_id="org-1",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(empty_teams_auth) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-org-only", empty_teams_auth) == []


@pytest.mark.asyncio
async def test_raw_jwt_org_lookup_fault_fails_closed_for_servers_and_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for BLOCK-3: transient org lookup errors must fail closed ([]) on both servers and tools."""
    from litellm.proxy.auth import auth_checks

    _setup_mcp_world(
        monkeypatch,
        teams={
            "department": LiteLLM_TeamTable(team_id="department", models=["no-default-models"]),
            "team-org": LiteLLM_TeamTable(
                team_id="team-org",
                organization_id="org-1",
                object_permission_id="perm-team-org",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="perm-team-org",
                    mcp_servers=["srv-allowed"],
                ),
            ),
        },
        servers={
            "srv-allowed": _mcp_server("srv-allowed"),
            "srv-open": _mcp_server("srv-open", allow_all_keys=True),
        },
    )

    async def _failing_org_lookup(org_id: str, **_: object) -> LiteLLM_OrganizationTable | None:
        raise RuntimeError(f"DB timeout loading {org_id}")

    monkeypatch.setattr(auth_checks, "get_org_object", _failing_org_lookup)

    team_org_auth: Final = _auth_for_db_fallback(
        teams=["department", "team-org"],
        selected_team_id="department",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(team_org_auth) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-allowed", team_org_auth) == []

    # Open-channel server with JWT org_id must also fail closed on tool checks when org lookup faults.
    jwt_org_auth: Final = _auth_for_db_fallback(
        teams=["department", "team-org"],
        selected_team_id="department",
        org_id="org-1",
    )
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-open", jwt_org_auth) == []

    # Tool-level org lookup fault when server grant already passed must still fail closed.
    calls: list[int] = []  # mutable-ok: test call counter

    async def _fail_on_second_org_lookup(org_id: str, **_: object) -> LiteLLM_OrganizationTable | None:
        calls.append(1)
        if len(calls) == 1:
            return LiteLLM_OrganizationTable(
                organization_id=org_id,
                organization_alias="Org 1",
                budget_id="b-1",
                created_by="admin",
                updated_by="admin",
                object_permission_id="perm-org-1",
                object_permission=None,
            )
        raise RuntimeError("DB timeout during tool ceiling check")

    monkeypatch.setattr(auth_checks, "get_org_object", _fail_on_second_org_lookup)
    monkeypatch.setattr(
        auth_checks,
        "get_object_permission",
        AsyncMock(
            return_value=LiteLLM_ObjectPermissionTable(
                object_permission_id="perm-org-1",
                mcp_servers=["srv-allowed"],
            )
        ),
    )
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-allowed", team_org_auth) == []


@pytest.mark.asyncio
async def test_raw_jwt_additive_mode_personal_grants_strip_fallback_team_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for BLOCK-4: under mcp_user_permissions_mode='additive', user-granted servers must
    never inherit the arbitrary first DB-fallback team for billing, listing guardrails, or RPM limits."""
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    dept_team: Final = LiteLLM_TeamTable(
        team_id="department",
        team_alias="dept",
        metadata={"guardrails": ["dept-guard"], "mcp_rpm_limit": {"srv-user": 2}},
    )
    team_a: Final = LiteLLM_TeamTable(
        team_id="team-a",
        team_alias="alpha",
        metadata={"guardrails": ["team-a-guard"], "mcp_rpm_limit": {"srv-team": 7}},
        object_permission_id="perm-team-a",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-team-a",
            mcp_servers=["srv-team"],
            mcp_toolsets=["ts-team"],
        ),
    )
    user_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm-user-1",
        mcp_servers=["srv-user"],
        mcp_tool_permissions={"srv-user": ["read"]},
        mcp_toolsets=["ts-user"],
    )
    _setup_mcp_world(
        monkeypatch,
        teams={"department": dept_team, "team-a": team_a},
        servers={
            "srv-team": _mcp_server("srv-team"),
            "srv-user": _mcp_server("srv-user"),
        },
    )
    monkeypatch.setattr(proxy_server, "general_settings", {"mcp_user_permissions_mode": "additive"})
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(
            return_value=LiteLLM_UserTable(
                user_id="user-1",
                teams=["department", "team-a"],
                object_permission_id="perm-user-1",
            )
        ),
    )

    async def _get_object_permission(object_permission_id: str, **_: object) -> LiteLLM_ObjectPermissionTable | None:
        if object_permission_id == "perm-user-1":
            return user_perm
        if object_permission_id == "perm-team-a":
            return team_a.object_permission
        return None

    async def _resolve_toolsets(toolset_ids: list[str], **_: object) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        if "ts-team" in toolset_ids:
            out["srv-team"] = ["run"]
        if "ts-user" in toolset_ids:
            out["srv-user"] = ["read"]
        return out

    monkeypatch.setattr(auth_checks, "get_object_permission", _get_object_permission)
    monkeypatch.setattr(global_mcp_server_manager, "resolve_toolset_tool_permissions", _resolve_toolsets)

    auth: Final = _auth_for_db_fallback(
        teams=["department", "team-a"],
        selected_team_id="department",
        selected_team=dept_team,
    )

    assert set(await MCPRequestHandler.get_allowed_mcp_servers(auth)) == {"srv-team", "srv-user"}
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-user", auth) == ["read"]
    assert await granted_toolset_ids(auth) == frozenset({"ts-team", "ts-user"})

    srv_user: Final = global_mcp_server_manager.registry["srv-user"]
    billed_user: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        auth,
        "srv-user-read",
        scoped_server=srv_user,
        native_tool_name="read",
        allowed_mcp_servers=[srv_user],
    )
    assert billed_user.team_id is None
    assert billed_user.team_alias is None
    assert billed_user.team_metadata is None
    assert billed_user.jwt_db_fallback_team_ids is None

    listing_user_guardrails: Final = await MCPRequestHandler.guardrail_auths_for_listing(auth, srv_user)
    assert len(listing_user_guardrails) == 1
    assert listing_user_guardrails[0].team_id is None
    assert listing_user_guardrails[0].team_metadata is None
    assert listing_user_guardrails[0].jwt_db_fallback_team_ids is None

    assert await MCPRequestHandler.personal_key_team_rpm_limits(auth, srv_user, "read") is None

    srv_team: Final = global_mcp_server_manager.registry["srv-team"]
    billed_team: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        auth,
        "srv-team-run",
        scoped_server=srv_team,
        native_tool_name="run",
        allowed_mcp_servers=[srv_team],
    )
    assert billed_team.team_id == "team-a"
    assert billed_team.jwt_db_fallback_team_ids is None

    listing_team_guardrails: Final = await MCPRequestHandler.guardrail_auths_for_listing(auth, srv_team)
    assert tuple(item.team_id for item in listing_team_guardrails) == ("team-a",)
    assert all(item.jwt_db_fallback_team_ids is None for item in listing_team_guardrails)


@pytest.mark.asyncio
async def test_raw_jwt_enforces_personal_user_end_user_and_agent_ceilings_and_unreadable_user_perm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boundary tests for personal user, end-user, legacy-agent ceilings and unreadable personal permission."""
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    team_a: Final = LiteLLM_TeamTable(
        team_id="team-a",
        object_permission_id="perm-team-a",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="perm-team-a",
            mcp_servers=["srv-1", "srv-2"],
            mcp_tool_permissions={"srv-1": ["read", "write"]},
        ),
    )
    _setup_mcp_world(
        monkeypatch,
        teams={
            "department": LiteLLM_TeamTable(team_id="department"),
            "team-a": team_a,
        },
        servers={
            "srv-1": _mcp_server("srv-1"),
            "srv-2": _mcp_server("srv-2"),
        },
    )
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())

    # 1. Personal user ceiling in default restrict mode narrows both servers and tools.
    user_ceiling: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm-user-ceil",
        mcp_servers=["srv-1"],
        mcp_tool_permissions={"srv-1": ["read"]},
    )
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(
            return_value=LiteLLM_UserTable(
                user_id="user-1",
                teams=["department", "team-a"],
                object_permission_id="perm-user-ceil",
            )
        ),
    )

    async def _get_perm(object_permission_id: str, **_: object) -> LiteLLM_ObjectPermissionTable | None:
        if object_permission_id == "perm-team-a":
            return team_a.object_permission
        if object_permission_id == "perm-user-ceil":
            return user_ceiling
        return None

    monkeypatch.setattr(auth_checks, "get_object_permission", _get_perm)

    auth_base: Final = _auth_for_db_fallback(teams=["department", "team-a"], selected_team_id="department")
    assert await MCPRequestHandler.get_allowed_mcp_servers(auth_base) == ["srv-1"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth_base) == ["read"]

    # 2. Unreadable named personal object_permission fails closed ([]).
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(
            return_value=LiteLLM_UserTable(
                user_id="user-1",
                teams=["department", "team-a"],
                object_permission_id="perm-missing",
            )
        ),
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(auth_base) == []
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth_base) == []

    # 3. End-user ceiling narrows servers and tools.
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(return_value=None))
    end_user_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm-eu",
        mcp_servers=["srv-1"],
        mcp_tool_permissions={"srv-1": ["read"]},
    )
    monkeypatch.setattr(
        auth_checks,
        "get_end_user_object",
        AsyncMock(return_value=SimpleNamespace(object_permission=end_user_perm, object_permission_id="perm-eu")),
    )
    auth_eu: Final = _auth_for_db_fallback(
        teams=["department", "team-a"],
        selected_team_id="department",
        end_user_id="eu-1",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(auth_eu) == ["srv-1"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth_eu) == ["read"]

    # 4. Legacy agent ceiling narrows servers and tools.
    agent_perm: Final = LiteLLM_ObjectPermissionTable(
        object_permission_id="perm-agent",
        mcp_servers=["srv-1"],
        mcp_tool_permissions={"srv-1": ["write"]},
    )
    monkeypatch.setattr(
        MCPRequestHandler,
        "_get_agent_object_permission",
        AsyncMock(return_value=agent_perm),
    )
    monkeypatch.setattr(
        MCPRequestHandler,
        "_get_agent_access_group_server_ceiling",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        MCPRequestHandler,
        "_get_agent_access_group_tool_ceiling",
        AsyncMock(return_value=None),
    )
    auth_agent: Final = _auth_for_db_fallback(
        teams=["department", "team-a"],
        selected_team_id="department",
        agent_id="agent-1",
    )
    assert await MCPRequestHandler.get_allowed_mcp_servers(auth_agent) == ["srv-1"]
    assert await MCPRequestHandler.get_allowed_tools_for_server("srv-1", auth_agent) == ["write"]
