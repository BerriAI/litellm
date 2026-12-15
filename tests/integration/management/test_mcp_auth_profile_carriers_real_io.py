import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from typing import Final, TypeAlias

import psycopg
import pytest
import pytest_asyncio
from fastapi import HTTPException, Request
from litellm_enterprise.proxy.management_endpoints.project_endpoints import new_project, update_project
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from pydantic import TypeAdapter

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    GenerateKeyRequest,
    LitellmUserRoles,
    NewCustomerRequest,
    NewOrganizationRequest,
    NewProjectRequest,
    NewTeamRequest,
    NewUserRequest,
    OrganizationUpdateRequestV2,
    PatchTeamRequest,
    ProxyException,
    RegenerateKeyRequest,
    UpdateCustomerRequest,
    UpdateKeyRequest,
    UpdateProjectRequest,
    UpdateTeamRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.endpoints import create_agent, patch_agent, update_agent
from litellm.proxy.auth.litellm_license import LicenseCheck
from litellm.proxy.management_endpoints.customer_endpoints import new_end_user, update_end_user
from litellm.proxy.management_endpoints.internal_user_endpoints import bulk_user_update, new_user, user_update
from litellm.proxy.management_endpoints.key_management_endpoints import (
    bulk_update_keys,
    generate_key_fn,
    generate_service_account_key_fn,
    regenerate_key_fn,
    update_key_fn,
)
from litellm.proxy.management_endpoints.organization_endpoints import (
    new_organization,
    update_organization,
    update_organization_v2,
)
from litellm.proxy.management_endpoints.team_endpoints import new_team, patch_team, update_team
from litellm.proxy.management_endpoints.ui_sso import SSOAuthenticationHandler
from litellm.proxy.management_helpers.bulk_user_creation import bulk_create_users
from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import UNWRITTEN_GRANTS
from litellm.proxy.management_helpers.team_roster_sync import new_team_request_with_defaults
from litellm.repositories.user_repository import UserRepository
from litellm.router import Router
from litellm.types.agents import AgentConfig, PatchAgentRequest
from litellm.types.proxy.management_endpoints.internal_user_endpoints import BulkNewUserRequest, BulkUpdateUserRequest
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequest
from litellm.types.proxy.management_endpoints.user_requests import UpdateUserRequest
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_SENT: Final[Mapping[str, object]] = {"grant": {"tickets": "Reader"}, "empty": {}, "string": "x", "list": []}
_TABLES: Final = (
    '"LiteLLM_BudgetTable"',
    '"LiteLLM_ObjectPermissionTable"',
    '"LiteLLM_EndUserTable"',
    '"LiteLLM_UserTable"',
    '"LiteLLM_OrganizationTable"',
    '"LiteLLM_VerificationToken"',
    '"LiteLLM_TeamTable"',
    '"LiteLLM_AgentsTable"',
)


@pytest.fixture(scope="module")
def carrier_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url) as db:
            db.execute('INSERT INTO "LiteLLM_MCPServerTable" (server_id) VALUES (%s)', ("tickets",))
            db.execute(
                'INSERT INTO "LiteLLM_EndUserTable" (user_id, blocked) VALUES (%s, false)', ("existing-customer",)
            )
            db.execute(
                'INSERT INTO "LiteLLM_UserTable" (user_id, user_role) VALUES (%s, %s)',
                ("existing-user", "internal_user"),
            )
            db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', ("existing-team",))
            db.execute(
                'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, litellm_params, agent_card_params, '
                "created_by, updated_by) VALUES (%s, %s, '{}'::jsonb, '{}'::jsonb, %s, %s)",
                ("existing-agent", "existing-agent", "admin", "admin"),
            )
        yield url


@pytest_asyncio.fixture(loop_scope="module")
async def proxy(carrier_database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    monkeypatch.setenv("DATABASE_URL", carrier_database)
    async with connected_proxy_prisma(carrier_database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
        yield carrier_database


def _counts(url: str) -> tuple[int, ...]:
    with psycopg.connect(url) as db:
        return tuple(
            int(row[0])
            for table in _TABLES
            if (row := db.execute(f"SELECT count(*) FROM {table}").fetchone()) is not None
        )


def _request(path: str) -> Request:
    return Request({"type": "http", "method": "POST", "path": path, "headers": [], "server": ("test", 80)})


def _json_request(path: str, body: Mapping[str, object]) -> Request:
    payload: Final = json.dumps(body).encode()

    async def receive() -> Mapping[str, object]:
        return {"type": "http.request", "body": payload, "more_body": False}

    return Request({"type": "http", "method": "PATCH", "path": path, "headers": []}, receive)


Sent: TypeAlias = Mapping[str, object]


def _sent(value: str) -> Sent:
    return {"mcp_auth_profiles": _SENT[value]}


async def _new_customer(sent: Sent) -> object:
    return await new_end_user(NewCustomerRequest.model_validate({"user_id": "c1", "object_permission": sent}), _ADMIN)


async def _update_customer(sent: Sent) -> object:
    return await update_end_user(
        UpdateCustomerRequest.model_validate({"user_id": "existing-customer", "object_permission": sent}), _ADMIN
    )


async def _new_user(sent: Sent) -> object:
    return await new_user(
        NewUserRequest.model_validate({"user_id": "u1", "auto_create_key": False, "object_permission": sent}),
        _ADMIN,
    )


async def _update_user(sent: Sent) -> object:
    return await user_update(
        UpdateUserRequest.model_validate({"user_id": "existing-user", "object_permission": sent}), _ADMIN
    )


async def _new_organization(sent: Sent) -> object:
    return await new_organization(
        NewOrganizationRequest.model_validate({"organization_alias": "org", "object_permission": sent}), _ADMIN
    )


async def _bulk_update_users(sent: Sent) -> object:
    return await bulk_user_update(
        BulkUpdateUserRequest.model_validate({"all_users": True, "user_updates": {"object_permission": sent}}), _ADMIN
    )


async def _update_organization_v1(sent: Sent) -> object:
    return await update_organization(
        _json_request("/organization/update", {"organization_id": "any-org", "object_permission": sent}), _ADMIN
    )


async def _update_organization(sent: Sent) -> object:
    return await update_organization_v2(
        "any-org", OrganizationUpdateRequestV2.model_validate({"object_permission": sent}), _ADMIN
    )


async def _new_project(sent: Sent) -> object:
    return await new_project(
        NewProjectRequest.model_validate({"team_id": "t", "object_permission": sent}),
        _request("/project/new"),
        _ADMIN,
    )


async def _update_project(sent: Sent) -> object:
    return await update_project(
        UpdateProjectRequest.model_validate({"project_id": "p", "object_permission": sent}),
        _request("/project/update"),
        _ADMIN,
    )


_NON_CARRIERS: Final[Mapping[str, tuple[Callable[[Sent], Awaitable[object]], str]]] = {
    "customer-new": (_new_customer, "customer"),
    "customer-update": (_update_customer, "customer"),
    "user-new": (_new_user, "user"),
    "user-update": (_update_user, "user"),
    "user-bulk-update": (_bulk_update_users, "user"),
    "organization-new": (_new_organization, "organization"),
    "organization-update-v1": (_update_organization_v1, "organization"),
    "organization-update-v2": (_update_organization, "organization"),
    "project-new": (_new_project, "project"),
    "project-update": (_update_project, "project"),
}


def _status(error: BaseException) -> int:
    if isinstance(error, HTTPException):
        return error.status_code
    assert isinstance(error, ProxyException)
    return int(error.code)


def _message(error: BaseException) -> str:
    return str(error.detail if isinstance(error, HTTPException) else error.message)


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("sent", sorted(_SENT))
@pytest.mark.parametrize("route", sorted(_NON_CARRIERS))
async def test_a_route_that_is_not_a_grant_carrier_refuses_any_sent_value_and_writes_nothing(
    proxy: str, route: str, sent: str
) -> None:
    call, carrier = _NON_CARRIERS[route]
    before: Final = _counts(proxy)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await call(_sent(sent))
    assert _status(refused.value) == 400
    assert f"cannot be set on {'an' if carrier == 'organization' else 'a'} {carrier}." in _message(refused.value)
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("auto_create_key", [False, True])
@pytest.mark.parametrize("sent", ["grant", "empty"])
async def test_an_inherited_user_grant_rejects_creation_before_any_write(
    proxy: str, monkeypatch: pytest.MonkeyPatch, auto_create_key: bool, sent: str
) -> None:
    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {"object_permission": {"mcp_servers": ["tickets"], **_sent(sent)}},
    )
    before: Final = _counts(proxy)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await new_user(
            NewUserRequest(user_id=f"user-{sent}-{auto_create_key}", auto_create_key=auto_create_key), _ADMIN
        )
    assert _status(refused.value) == 500
    message: Final = _message(refused.value)
    assert "litellm_settings.default_internal_user_params.object_permission.mcp_auth_profiles" in message
    assert "tickets" not in message and "Reader" not in message
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("sent", ["grant", "empty"])
async def test_an_inherited_key_grant_rejects_creation_before_even_the_budget_write(
    proxy: str, monkeypatch: pytest.MonkeyPatch, sent: str
) -> None:
    monkeypatch.setattr(
        litellm, "default_key_generate_params", {"object_permission": {"mcp_servers": ["tickets"], **_sent(sent)}}
    )
    before: Final = _counts(proxy)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(GenerateKeyRequest(key_alias=f"key-{sent}", soft_budget=5), _ADMIN, None)
    assert _status(refused.value) == 500
    message: Final = _message(refused.value)
    assert "litellm_settings.default_key_generate_params.object_permission.mcp_auth_profiles" in message
    assert "tickets" not in message and "Reader" not in message
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
async def test_an_explicit_user_permission_replaces_an_unsupported_default(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "default_internal_user_params", {"object_permission": _sent("grant")})
    await new_user(
        NewUserRequest.model_validate(
            {"user_id": "override", "auto_create_key": False, "object_permission": {"mcp_servers": ["tickets"]}}
        ),
        _ADMIN,
    )
    with psycopg.connect(proxy) as db:
        stored: Final = db.execute(
            'SELECT p.mcp_servers, p.mcp_auth_profiles FROM "LiteLLM_UserTable" u '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE u.user_id = %s',
            ("override",),
        ).fetchone()
    assert stored == (["tickets"], None)


@pytest.mark.asyncio(loop_scope="module")
async def test_auto_created_keys_use_user_defaults_not_key_generate_defaults(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "default_key_generate_params", {"object_permission": _sent("grant")})
    monkeypatch.setattr(litellm, "default_internal_user_params", {"object_permission": {"mcp_servers": ["tickets"]}})
    await new_user(NewUserRequest(user_id="defaults"), _ADMIN)
    with psycopg.connect(proxy) as db:
        stored: Final = db.execute(
            'SELECT p.mcp_servers, p.mcp_auth_profiles FROM "LiteLLM_UserTable" u '
            'JOIN "LiteLLM_VerificationToken" k USING (user_id, object_permission_id) '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE u.user_id = %s',
            ("defaults",),
        ).fetchone()
    assert stored == (["tickets"], None)


@pytest.mark.asyncio(loop_scope="module")
async def test_a_null_key_grant_keeps_ordinary_defaults(proxy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "default_key_generate_params",
        {"object_permission": {"mcp_servers": ["tickets"], "mcp_auth_profiles": None}},
    )
    created: Final = await generate_key_fn(GenerateKeyRequest(key_alias="defaults"), _ADMIN, None)
    with psycopg.connect(proxy) as db:
        stored: Final = db.execute(
            'SELECT p.mcp_servers, p.mcp_auth_profiles FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (created.token_id,),
        ).fetchone()
    assert stored == (["tickets"], None)


def _team_permission(url: str, team_id: str) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT p.mcp_servers, p.mcp_auth_profiles FROM "LiteLLM_TeamTable" t '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE t.team_id = %s',
            (team_id,),
        ).fetchone()


@pytest.mark.asyncio(loop_scope="module")
async def test_a_roster_synced_team_is_created_without_the_grant_in_its_configured_defaults(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm, "default_team_params", {"object_permission": {"mcp_servers": ["tickets"], **_sent("grant")}}
    )

    await new_team(new_team_request_with_defaults("roster-team", "roster", ()), _request("/team/new"), _ADMIN)

    assert _team_permission(proxy, "roster-team") == (["tickets"], None)


@pytest.mark.asyncio(loop_scope="module")
async def test_an_sso_group_team_is_created_without_the_grant_in_its_configured_defaults(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm, "default_team_params", {"object_permission": {"mcp_servers": ["tickets"], **_sent("grant")}}
    )

    await SSOAuthenticationHandler.create_litellm_team_from_sso_group("sso-team", "sso")

    assert _team_permission(proxy, "sso-team") == (["tickets"], None)


_AGENT: Final = TypeAdapter(AgentConfig)
_AGENT_PATCH: Final = TypeAdapter(PatchAgentRequest)


def _seed_grant(url: str, object_permission_id: str) -> None:
    with psycopg.connect(url) as db:
        db.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb WHERE object_permission_id = %s',
            ('{"tickets": "Reader"}', object_permission_id),
        )


def _permission_row(url: str, object_permission_id: str) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT vector_stores, mcp_servers, mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" '
            "WHERE object_permission_id = %s",
            (object_permission_id,),
        ).fetchone()


@pytest.mark.asyncio(loop_scope="module")
async def test_an_agent_update_with_a_null_grant_writes_its_permissions_and_keeps_the_stored_grant(proxy: str) -> None:
    await create_agent(
        _AGENT.validate_python(
            {"agent_name": "null-grant-agent", "litellm_params": {}, "object_permission": {"mcp_servers": ["tickets"]}}
        ),
        _request("/v1/agents"),
        _ADMIN,
    )
    with psycopg.connect(proxy) as db:
        row: Final = db.execute(
            'SELECT agent_id, object_permission_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s',
            ("null-grant-agent",),
        ).fetchone()
    assert row is not None
    _seed_grant(proxy, row[1])

    patched: Final = await patch_agent(
        row[0],
        _AGENT_PATCH.validate_python({"object_permission": {"mcp_servers": [], "mcp_auth_profiles": None}}),
        _request("/v1/agents"),
        _ADMIN,
    )

    assert "mcp_auth_profiles" not in repr(patched)
    assert _permission_row(proxy, row[1]) == ([], [], {"tickets": "Reader"})


def _team_update(team_id: str, sent: Sent) -> Mapping[str, object]:
    return {"team_id": team_id, "object_permission": sent}


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize(
    ("sent", "reason"), [("grant", UNWRITTEN_GRANTS), ("string", "must map"), ("list", "must map")]
)
async def test_key_generation_refuses_named_or_malformed_grants_before_writing(
    proxy: str, sent: str, reason: str
) -> None:
    before: Final = _counts(proxy)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(GenerateKeyRequest.model_validate({"object_permission": _sent(sent)}), _ADMIN, None)
    assert _status(refused.value) == 400
    assert reason in _message(refused.value)
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
async def test_an_empty_grant_creates_an_ordinary_key_with_its_server_scope(proxy: str) -> None:
    request: Final = GenerateKeyRequest.model_validate(
        {"object_permission": {"mcp_servers": ["tickets"], **_sent("empty")}}
    )
    created: Final = await generate_key_fn(request, _ADMIN, None)
    with psycopg.connect(proxy) as db:
        stored: Final = db.execute(
            'SELECT mcp_servers, mcp_auth_profiles FROM "LiteLLM_VerificationToken" '
            'JOIN "LiteLLM_ObjectPermissionTable" USING (object_permission_id) WHERE token = %s',
            (created.token_id,),
        ).fetchone()
    assert stored == (["tickets"], None)


@pytest_asyncio.fixture(loop_scope="module")
async def granted_key(proxy: str) -> tuple[str, str]:
    request: Final = GenerateKeyRequest.model_validate(
        {"user_id": "existing-user", "object_permission": {"mcp_servers": ["tickets"]}}
    )
    created: Final = await generate_key_fn(request, _ADMIN, None)
    with psycopg.connect(proxy) as db:
        row: Final = db.execute(
            'SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (created.token_id,)
        ).fetchone()
    assert row is not None
    permission_id: Final = TypeAdapter(str).validate_python(row[0])
    _seed_grant(proxy, permission_id)
    return created.key, permission_id


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("route", ["update", "bulk_update", "regenerate"])
async def test_scope_edits_refuse_the_whole_change_on_a_granted_key(
    proxy: str, granted_key: tuple[str, str], route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, permission_id = granted_key
    edit: Final = {"key": key, "object_permission": {"mcp_servers": [], "vector_stores": ["docs"]}}
    if route == "bulk_update":
        result: Final = await bulk_update_keys(BulkUpdateKeyRequest.model_validate({"keys": [edit]}), _ADMIN)
        assert [failure.failed_reason for failure in result.failed_updates] == [
            "Cannot change MCP scope on a key with saved auth profiles: mcp_servers."
        ]
    else:
        monkeypatch.setattr(proxy_server, "premium_user", True)
        request: Final = (
            update_key_fn(_request("/key/update"), UpdateKeyRequest.model_validate(edit), _ADMIN, None)
            if route == "update"
            else regenerate_key_fn(data=RegenerateKeyRequest.model_validate(edit), user_api_key_dict=_ADMIN)
        )
        with pytest.raises((HTTPException, ProxyException)) as refused:
            await request
        assert _status(refused.value) == 400
        assert "Cannot change MCP scope" in _message(refused.value)
    assert _permission_row(proxy, permission_id) == ([], ["tickets"], {"tickets": "Reader"})


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("owner", [None, "admin"])
async def test_a_granted_key_cannot_be_reassigned_or_detached(
    proxy: str, granted_key: tuple[str, str], owner: str | None
) -> None:
    key, permission_id = granted_key
    edit: Final = UpdateKeyRequest.model_validate({"key": key, "user_id": owner})
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await update_key_fn(_request("/key/update"), edit, _ADMIN, None)
    assert _status(refused.value) == 400
    assert "saved auth profiles: user_id." in _message(refused.value)
    with psycopg.connect(proxy) as db:
        stored: Final = db.execute(
            'SELECT user_id FROM "LiteLLM_VerificationToken" WHERE object_permission_id = %s', (permission_id,)
        ).fetchone()
    assert stored == ("existing-user",)


@pytest.mark.asyncio(loop_scope="module")
async def test_resending_unchanged_owner_and_scope_preserves_grants_and_updates_other_fields(
    proxy: str, granted_key: tuple[str, str]
) -> None:
    key, permission_id = granted_key
    edit: Final = UpdateKeyRequest.model_validate(
        {
            "key": key,
            "user_id": "existing-user",
            "object_permission": {"mcp_servers": ["tickets"], "vector_stores": ["docs"]},
        }
    )
    await update_key_fn(_request("/key/update"), edit, _ADMIN, None)
    assert _permission_row(proxy, permission_id) == (["docs"], ["tickets"], {"tickets": "Reader"})


_UNWRITTEN: Final[Mapping[str, Callable[[Sent], Awaitable[object]]]] = {
    "key-service-account": lambda sent: generate_service_account_key_fn(
        GenerateKeyRequest.model_validate({"team_id": "existing-team", "object_permission": sent}), _ADMIN
    ),
    "key-update": lambda sent: update_key_fn(
        _request("/key/update"),
        UpdateKeyRequest.model_validate({"key": "missing-key", "object_permission": sent}),
        _ADMIN,
    ),
    "key-regenerate": lambda sent: regenerate_key_fn(
        key="missing-key",
        data=RegenerateKeyRequest.model_validate({"object_permission": sent}),
        user_api_key_dict=_ADMIN,
    ),
    "team-new": lambda sent: new_team(
        NewTeamRequest.model_validate({"object_permission": sent}), _request("/team/new"), _ADMIN
    ),
    "team-update": lambda sent: update_team(
        UpdateTeamRequest.model_validate(_team_update("existing-team", sent)), _request("/team/update"), _ADMIN
    ),
    "team-patch": lambda sent: patch_team(
        "existing-team", PatchTeamRequest.model_validate({"object_permission": sent}), _request("/team"), _ADMIN
    ),
    "agent-create": lambda sent: create_agent(
        _AGENT.validate_python({"agent_name": "new-agent", "litellm_params": {}, "object_permission": sent}),
        _request("/v1/agents"),
        _ADMIN,
    ),
    "agent-update": lambda sent: update_agent(
        "existing-agent",
        _AGENT.validate_python({"agent_name": "existing-agent", "litellm_params": {}, "object_permission": sent}),
        _request("/v1/agents"),
        _ADMIN,
    ),
    "agent-patch": lambda sent: patch_agent(
        "existing-agent",
        _AGENT_PATCH.validate_python({"object_permission": sent}),
        _request("/v1/agents"),
        _ADMIN,
    ),
}


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("sent", sorted(_SENT))
@pytest.mark.parametrize("route", sorted(_UNWRITTEN))
async def test_a_carrier_route_that_does_not_write_grants_yet_refuses_any_sent_value_and_writes_nothing(
    proxy: str, route: str, sent: str
) -> None:
    before: Final = _counts(proxy)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _UNWRITTEN[route](_sent(sent))
    assert _status(refused.value) == 400
    assert UNWRITTEN_GRANTS in _message(refused.value)
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("sent", sorted(_SENT))
async def test_a_bulk_key_update_refuses_any_sent_value_per_key_and_writes_nothing(proxy: str, sent: str) -> None:
    before: Final = _counts(proxy)

    result: Final = await bulk_update_keys(
        BulkUpdateKeyRequest.model_validate({"keys": [{"key": "missing-key", "object_permission": _sent(sent)}]}),
        _ADMIN,
    )

    assert [failed.failed_reason for failed in result.failed_updates] == [UNWRITTEN_GRANTS]
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("sent", sorted(_SENT))
async def test_a_per_user_bulk_update_refuses_any_sent_value_on_that_row(proxy: str, sent: str) -> None:
    before: Final = _counts(proxy)

    result: Final = await bulk_user_update(
        BulkUpdateUserRequest.model_validate(
            {"users": [{"user_id": "existing-user", "max_budget": 7, "object_permission": _sent(sent)}]}
        ),
        _ADMIN,
    )

    assert [(row.success, "cannot be set on a user." in str(row.error)) for row in result.results] == [(False, True)]
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
async def test_bulk_user_creation_charges_only_the_valid_row_against_the_last_seat(proxy: str) -> None:
    client: Final = proxy_server.prisma_client
    assert client is not None
    license_check: Final = LicenseCheck()
    license_check.airgapped_license_data = {"max_users": await UserRepository(client).count_billable_users() + 1}
    batch: Final = BulkNewUserRequest.model_validate(
        {
            "users": [
                {"user_id": "refused-at-seat-limit", "object_permission": _sent("string")},
                {"user_id": "last-license-seat"},
            ]
        }
    )

    result: Final = await bulk_create_users(
        batch.users, _ADMIN, client, license_check, "admin", proxy_server.user_api_key_cache
    )

    assert [(row.user_id, row.success) for row in result.data] == [
        ("refused-at-seat-limit", False),
        ("last-license-seat", True),
    ]
    with psycopg.connect(proxy) as db:
        stored: Final = db.execute(
            'SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id IN (%s, %s)',
            ("refused-at-seat-limit", "last-license-seat"),
        ).fetchall()
    assert stored == [("last-license-seat",)]
