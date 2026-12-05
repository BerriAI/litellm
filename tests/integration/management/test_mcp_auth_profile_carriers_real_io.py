import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import Final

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
from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import UNWRITTEN_GRANTS
from litellm.router import Router
from litellm.types.agents import AgentConfig, PatchAgentRequest
from litellm.types.proxy.management_endpoints.internal_user_endpoints import BulkUpdateUserRequest
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequest
from litellm.types.proxy.management_endpoints.user_requests import UpdateUserRequest
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_GRANT: Final = {"mcp_auth_profiles": {"tickets": "Reader"}}
_TABLES: Final = (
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


def _json_request(path: str, body: dict[str, object]) -> Request:
    payload: Final = json.dumps(body).encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": payload, "more_body": False}

    return Request({"type": "http", "method": "PATCH", "path": path, "headers": []}, receive)


async def _new_customer() -> object:
    return await new_end_user(NewCustomerRequest.model_validate({"user_id": "c1", "object_permission": _GRANT}), _ADMIN)


async def _update_customer() -> object:
    return await update_end_user(
        UpdateCustomerRequest.model_validate({"user_id": "existing-customer", "object_permission": _GRANT}), _ADMIN
    )


async def _new_user() -> object:
    return await new_user(
        NewUserRequest.model_validate({"user_id": "u1", "auto_create_key": False, "object_permission": _GRANT}),
        _ADMIN,
    )


async def _update_user() -> object:
    return await user_update(
        UpdateUserRequest.model_validate({"user_id": "existing-user", "object_permission": _GRANT}), _ADMIN
    )


async def _new_organization() -> object:
    return await new_organization(
        NewOrganizationRequest.model_validate({"organization_alias": "org", "object_permission": _GRANT}), _ADMIN
    )


async def _bulk_update_users() -> object:
    return await bulk_user_update(
        BulkUpdateUserRequest.model_validate({"all_users": True, "user_updates": {"object_permission": _GRANT}}), _ADMIN
    )


async def _update_organization_v1() -> object:
    return await update_organization(
        _json_request("/organization/update", {"organization_id": "any-org", "object_permission": _GRANT}), _ADMIN
    )


async def _update_organization_v1_malformed_grant() -> object:
    return await update_organization(
        _json_request(
            "/organization/update",
            {"organization_id": "any-org", "object_permission": {"mcp_auth_profiles": "not-a-dict"}},
        ),
        _ADMIN,
    )


async def _update_organization() -> object:
    return await update_organization_v2(
        "any-org", OrganizationUpdateRequestV2.model_validate({"object_permission": _GRANT}), _ADMIN
    )


async def _new_project() -> object:
    return await new_project(
        NewProjectRequest.model_validate({"team_id": "t", "object_permission": _GRANT}),
        _request("/project/new"),
        _ADMIN,
    )


async def _update_project() -> object:
    return await update_project(
        UpdateProjectRequest.model_validate({"project_id": "p", "object_permission": _GRANT}),
        _request("/project/update"),
        _ADMIN,
    )


_NON_CARRIERS: Final[dict[str, tuple[Callable[[], Awaitable[object]], str]]] = {
    "customer-new": (_new_customer, "customer"),
    "customer-update": (_update_customer, "customer"),
    "user-new": (_new_user, "user"),
    "user-update": (_update_user, "user"),
    "user-bulk-update": (_bulk_update_users, "user"),
    "organization-new": (_new_organization, "organization"),
    "organization-update-v1": (_update_organization_v1, "organization"),
    "organization-update-v1-malformed": (_update_organization_v1_malformed_grant, "organization"),
    "organization-update-v2": (_update_organization, "organization"),
    "project-new": (_new_project, "project"),
    "project-update": (_update_project, "project"),
}


def _status(error: BaseException) -> int:
    if isinstance(error, HTTPException):
        return error.status_code
    assert isinstance(error, ProxyException)
    return int(error.code)


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("route", sorted(_NON_CARRIERS))
async def test_a_route_that_is_not_a_grant_carrier_refuses_the_field_and_writes_nothing(proxy: str, route: str) -> None:
    call, carrier = _NON_CARRIERS[route]
    before: Final = _counts(proxy)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await call()
    assert _status(refused.value) == 400
    assert f"not on {'an' if carrier == 'organization' else 'a'} {carrier}." in str(
        refused.value.detail if isinstance(refused.value, HTTPException) else refused.value.message
    )
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
async def test_an_empty_grant_map_is_refused_on_a_non_carrier_too(proxy: str) -> None:
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await new_end_user(
            NewCustomerRequest.model_validate({"user_id": "c2", "object_permission": {"mcp_auth_profiles": {}}}),
            _ADMIN,
        )
    assert _status(refused.value) == 400


@pytest.mark.asyncio(loop_scope="module")
async def test_a_config_default_user_permission_cannot_store_a_grant(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {"object_permission": {"mcp_servers": ["tickets"], **_GRANT}},
    )
    await new_user(NewUserRequest.model_validate({"user_id": "defaults", "auto_create_key": False}), _ADMIN)
    with psycopg.connect(proxy) as db:
        stored = db.execute(
            'SELECT p.mcp_servers, p.mcp_auth_profiles FROM "LiteLLM_UserTable" u '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE u.user_id = %s',
            ("defaults",),
        ).fetchone()
    assert stored == (["tickets"], None)


@pytest.mark.asyncio(loop_scope="module")
async def test_a_config_default_key_permission_cannot_store_a_grant(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm,
        "default_key_generate_params",
        {"object_permission": {"mcp_servers": ["tickets"], **_GRANT}},
    )
    created: Final = await generate_key_fn(GenerateKeyRequest(key_alias="defaults"), _ADMIN, None)
    with psycopg.connect(proxy) as db:
        stored = db.execute(
            'SELECT p.mcp_servers, p.mcp_auth_profiles FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (created.token_id,),
        ).fetchone()
    assert stored == (["tickets"], None)


_AGENT: Final = TypeAdapter(AgentConfig)
_AGENT_PATCH: Final = TypeAdapter(PatchAgentRequest)


def _team_update(team_id: str) -> dict[str, object]:
    return {"team_id": team_id, "object_permission": _GRANT}


_UNWRITTEN: Final[dict[str, Callable[[], Awaitable[object]]]] = {
    "key-generate": lambda: generate_key_fn(GenerateKeyRequest.model_validate({"object_permission": _GRANT}), _ADMIN),
    "key-service-account": lambda: generate_service_account_key_fn(
        GenerateKeyRequest.model_validate({"team_id": "existing-team", "object_permission": _GRANT}), _ADMIN
    ),
    "key-update": lambda: update_key_fn(
        _request("/key/update"), UpdateKeyRequest.model_validate({"key": "sk-any", "object_permission": _GRANT}), _ADMIN
    ),
    "key-regenerate": lambda: regenerate_key_fn(
        key="sk-any", data=RegenerateKeyRequest.model_validate({"object_permission": _GRANT}), user_api_key_dict=_ADMIN
    ),
    "team-new": lambda: new_team(
        NewTeamRequest.model_validate({"object_permission": _GRANT}), _request("/team/new"), _ADMIN
    ),
    "team-update": lambda: update_team(
        UpdateTeamRequest.model_validate(_team_update("existing-team")), _request("/team/update"), _ADMIN
    ),
    "team-patch": lambda: patch_team(
        "existing-team", PatchTeamRequest.model_validate({"object_permission": _GRANT}), _request("/team"), _ADMIN
    ),
    "agent-create": lambda: create_agent(
        _AGENT.validate_python({"agent_name": "new-agent", "litellm_params": {}, "object_permission": _GRANT}),
        _request("/v1/agents"),
        _ADMIN,
    ),
    "agent-update": lambda: update_agent(
        "existing-agent",
        _AGENT.validate_python({"agent_name": "existing-agent", "litellm_params": {}, "object_permission": _GRANT}),
        _request("/v1/agents"),
        _ADMIN,
    ),
    "agent-patch": lambda: patch_agent(
        "existing-agent", _AGENT_PATCH.validate_python({"object_permission": _GRANT}), _request("/v1/agents"), _ADMIN
    ),
}


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("route", sorted(_UNWRITTEN))
async def test_a_carrier_route_that_does_not_write_grants_yet_refuses_them_and_writes_nothing(
    proxy: str, route: str
) -> None:
    before: Final = _counts(proxy)
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _UNWRITTEN[route]()
    assert _status(refused.value) == 400
    assert UNWRITTEN_GRANTS in str(
        refused.value.detail if isinstance(refused.value, HTTPException) else refused.value.message
    )
    assert _counts(proxy) == before


@pytest.mark.asyncio(loop_scope="module")
async def test_a_bulk_key_update_refuses_grants_per_key_and_writes_nothing(proxy: str) -> None:
    before: Final = _counts(proxy)

    result: Final = await bulk_update_keys(
        BulkUpdateKeyRequest.model_validate({"keys": [{"key": "sk-any", "object_permission": _GRANT}]}), _ADMIN
    )

    assert [failed.failed_reason for failed in result.failed_updates] == [UNWRITTEN_GRANTS]
    assert _counts(proxy) == before
