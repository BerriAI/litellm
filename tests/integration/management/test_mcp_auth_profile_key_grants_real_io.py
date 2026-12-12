import asyncio
import inspect
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio
from fastapi import HTTPException, Request
from fastapi.encoders import jsonable_encoder
from hypothesis import example, given, settings
from hypothesis import strategies as st
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.constants import LITELLM_INTERNAL_JOBS_SERVICE_ACCOUNT_NAME, LITELLM_KEY_ROTATION_GRACE_PERIOD
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    GenerateKeyRequest,
    GenerateKeyResponse,
    LitellmUserRoles,
    ProxyException,
    RegenerateKeyRequest,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints.key_management_endpoints import (
    bulk_update_keys,
    generate_key_fn,
    generate_service_account_key_fn,
    info_key_fn,
    list_keys,
    regenerate_key_fn,
    update_key_fn,
)
from litellm.proxy.mcp_server.catalog import CatalogSnapshots
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.utils import ProxyLogging
from litellm.repositories.database import Database
from litellm.router import Router
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequest
from tests.integration._support.client import eventually
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_LOOP: Final = "module"
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_NON_ADMINS: Final = (
    UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member"),
    UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer"),
)
_PROFILES: Final = json.dumps(
    [{"id": "Reader", "auth_type": "bearer_token"}, {"id": "Writer", "auth_type": "bearer_token"}]
)
_GRANT: Final = {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Reader"}}
_SEEDED_PERMISSIONS: Final = (
    "team-permission",
    "tickets-team-permission",
    "agent-permission",
    "org-team-permission",
    "org-permission",
)


@pytest.fixture(scope="module")
def key_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url, autocommit=True) as db:
            db.execute(
                'INSERT INTO "LiteLLM_MCPServerTable" (server_id, additional_auth) VALUES (%s, %s::jsonb)',
                ("tickets", _PROFILES),
            )
            db.execute('INSERT INTO "LiteLLM_MCPServerTable" (server_id) VALUES (%s)', ("wiki",))
            db.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES '
                "('team-permission', ARRAY['wiki']), ('tickets-team-permission', ARRAY['tickets']), "
                "('agent-permission', ARRAY['wiki']), "
                "('org-team-permission', ARRAY['tickets']), ('org-permission', ARRAY['wiki'])"
            )
            db.execute(
                'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)',
                ("wiki-team", "team-permission"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)',
                ("tickets-team", "tickets-team-permission"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, object_permission_id, '
                "created_by, updated_by) VALUES (%s, %s, '{}'::jsonb, %s, %s, %s)",
                ("wiki-agent", "wiki-agent", "agent-permission", "admin", "admin"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES (%s, %s, %s)',
                ("org-budget", "admin", "admin"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, '
                "object_permission_id, created_by, updated_by) VALUES (%s, %s, %s, %s, %s, %s)",
                ("wiki-org", "wiki-org", "org-budget", "org-permission", "admin", "admin"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id, object_permission_id) VALUES (%s, %s, %s)',
                ("team-in-wiki-org", "wiki-org", "org-team-permission"),
            )
            db.execute(
                'INSERT INTO "LiteLLM_ProjectTable" (project_id, team_id, models, created_by, updated_by) '
                "VALUES (%s, %s, '{}', %s, %s)",
                ("tickets-project", "tickets-team", "admin", "admin"),
            )
        yield url


@pytest_asyncio.fixture(loop_scope=_LOOP)
async def proxy(key_database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    monkeypatch.setenv("DATABASE_URL", key_database)
    with psycopg.connect(key_database, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_VerificationToken"')
        db.execute('DELETE FROM "LiteLLM_BudgetTable" WHERE budget_id <> %s', ("org-budget",))
        db.execute(
            'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id <> ALL(%s)',
            (list(_SEEDED_PERMISSIONS),),
        )
    async with connected_proxy_prisma(key_database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
        native: Final = await Database.open(client, key_database, None, writer_connections=2, reader_connections=0)
        try:
            yield key_database
        finally:
            await native.aclose()


def _count(url: str, table: str) -> int:
    with psycopg.connect(url) as db:
        row: Final = db.execute(f'SELECT count(*) FROM "{table}"').fetchone()
    return 0 if row is None else int(row[0])


def _written(url: str) -> tuple[int, int, int]:
    return (
        _count(url, "LiteLLM_VerificationToken"),
        _count(url, "LiteLLM_ObjectPermissionTable") - len(_SEEDED_PERMISSIONS),
        _count(url, "LiteLLM_BudgetTable") - 1,
    )


def _stored(url: str, token_hash: str | None) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT p.mcp_auth_profiles, p.mcp_servers FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (token_hash,),
        ).fetchone()


def _request(permission: Mapping[str, object], fields: Mapping[str, object] | None = None) -> GenerateKeyRequest:
    return GenerateKeyRequest.model_validate({"object_permission": permission, **(fields or {})})


class _CountedFailures(ProxyLogging):
    def __init__(self) -> None:
        super().__init__(UserApiKeyCache())
        self.failed_calls: tuple[str, ...] = ()

    def failure_handler(
        self, original_exception: Exception, duration: float, call_type: str, traceback_str: object = ""
    ) -> Coroutine[object, object, None]:
        self.failed_calls = (*self.failed_calls, call_type)
        return super().failure_handler(original_exception, duration, call_type, traceback_str)


def _refusal(error: BaseException) -> tuple[int, str]:
    if isinstance(error, HTTPException):
        return error.status_code, str(error.detail)
    assert isinstance(error, ProxyException)
    return int(error.code), error.message


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_an_admin_creates_a_key_with_its_canonical_grants_in_one_write(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "READER"}}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert "mcp_auth_profiles" not in created.model_dump()
    assert _written(proxy) == (1, 1, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_service_account_key_takes_grants_the_same_way(proxy: str) -> None:
    created: Final = await generate_service_account_key_fn(
        _request({"mcp_auth_profiles": {"tickets": "writer"}}, {"team_id": "tickets-team"}),
        _ADMIN,
        None,
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Writer"}, [])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_the_reserved_default_profile_is_stored_as_default(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "default"}}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "default"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    ("permission", "fields", "message"),
    [
        (
            {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Admin"}},
            {},
            "MCP server 'tickets' does not define auth profile 'Admin'.",
        ),
        (
            {"mcp_servers": ["wiki"], "mcp_auth_profiles": {"tickets": "Reader"}},
            {},
            "This key, team or agent cannot reach MCP server 'tickets'.",
        ),
        (
            {"mcp_servers": ["wiki"], "mcp_auth_profiles": {"ghost": "Reader"}},
            {},
            "This key, team or agent cannot reach MCP server 'ghost'.",
        ),
        (
            {"mcp_servers": ["ghost"], "mcp_auth_profiles": {"ghost": "Reader"}},
            {},
            "This key, team or agent cannot reach MCP server 'ghost'.",
        ),
        (
            {"mcp_servers": ["wiki"], "mcp_auth_profiles": {"wiki": "Reader"}},
            {},
            "MCP server 'wiki' does not define auth profile 'Reader'.",
        ),
        (
            {"mcp_auth_profiles": {"tickets": "Reader"}},
            {"team_id": "wiki-team"},
            "This key, team or agent cannot reach MCP server 'tickets'.",
        ),
        (_GRANT, {"agent_id": "wiki-agent"}, "This key, team or agent cannot reach MCP server 'tickets'."),
        (
            {"mcp_auth_profiles": {"tickets": "Reader"}},
            {"team_id": "team-in-wiki-org"},
            "This key, team or agent cannot reach MCP server 'tickets'.",
        ),
    ],
    ids=[
        "unknown-profile",
        "outside-the-keys-servers",
        "server-that-exists-nowhere",
        "nowhere-server-the-key-lists",
        "server-without-profiles",
        "outside-the-team",
        "outside-the-agent",
        "outside-the-teams-organization",
    ],
)
async def test_a_refused_grant_creates_neither_the_key_nor_its_permission_and_is_tried_once(
    proxy: str,
    permission: Mapping[str, object],
    fields: Mapping[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failures: Final = _CountedFailures()
    monkeypatch.setattr(proxy_server.prisma_client, "proxy_logging_obj", failures)

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(_request(permission, fields), _ADMIN, None)

    assert _refusal(refused.value) == (400, str({"error": message}))
    assert _written(proxy) == (0, 0, 0)
    assert failures.failed_calls == ("insert_data",)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"soft_budget": 1.0}, "soft_budget"),
        ({"project_id": "p"}, "project_id"),
        ({"access_group_ids": []}, "access_group_ids"),
    ],
)
async def test_grants_with_a_field_another_writer_owns_are_refused_before_anything_is_written(
    proxy: str, fields: Mapping[str, object], named: str
) -> None:
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(_request(_GRANT, fields), _ADMIN, None)

    assert _refusal(refused.value) == (
        400,
        str({"error": f"mcp_auth_profiles cannot be set together with {named} yet."}),
    )
    assert _written(proxy) == (0, 0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize("caller", _NON_ADMINS, ids=lambda caller: str(caller.user_role))
@pytest.mark.parametrize("grants", [{"tickets": "Reader"}, {}], ids=["map", "empty"])
async def test_a_non_admin_is_refused_any_grant_before_anything_is_written(
    proxy: str, caller: UserAPIKeyAuth, grants: Mapping[str, str]
) -> None:
    with pytest.raises((HTTPException, ProxyException)) as refused:
        await generate_key_fn(_request({"mcp_servers": ["tickets"], "mcp_auth_profiles": grants}), caller, None)

    assert _refusal(refused.value) == (403, str({"error": "Only a proxy admin can set mcp_auth_profiles."}))
    assert _written(proxy) == (0, 0, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    "grants",
    [{}, {"mcp_auth_profiles": None}, {"mcp_auth_profiles": {}}],
    ids=["omitted", "null", "empty"],
)
async def test_a_key_without_grants_is_created_as_before_with_a_soft_budget(
    proxy: str, grants: Mapping[str, object]
) -> None:
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets"], **grants}, {"soft_budget": 1.0}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == (None, ["tickets"])
    assert _written(proxy) == (1, 1, 1)


@pytest.fixture
def profiles_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_mcp_server_manager, "catalog", CatalogSnapshots(global_mcp_server_manager))
    yaml_server: Final = MCPServer(
        server_id="yaml-docs",
        name="yaml-docs",
        transport="http",
        additional_auth=(StaticAuthProfile.model_validate({"id": "Reader", "auth_type": "bearer_token"}),),
    )
    # Catalog refresh replaces the mapping, so restore the attribute after each test.
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {"yaml-docs": yaml_server})


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_grant_on_a_config_server_names_a_profile_its_yaml_declares(proxy: str) -> None:

    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["yaml-docs"], "mcp_auth_profiles": {"yaml-docs": "reader"}}), _ADMIN, None
    )

    assert _stored(proxy, created.token_id) == ({"yaml-docs": "Reader"}, ["yaml-docs"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_two_creates_of_the_same_key_value_leave_one_key_and_one_permission(proxy: str) -> None:
    seed: Final = await generate_key_fn(GenerateKeyRequest(), _ADMIN, None)
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s', (seed.token_id,))
    key: Final = seed.key
    profiles: Final = ("Reader", "Writer")

    results: Final = await asyncio.gather(
        *(
            generate_key_fn(
                _request({"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": profile}}, {"key": key}),
                _ADMIN,
                None,
            )
            for profile in profiles
        ),
        return_exceptions=True,
    )

    refusals: Final = [_refusal(result) for result in results if isinstance(result, (HTTPException, ProxyException))]
    assert refusals == [(409, str({"error": "A key with this value already exists."}))]
    ((token_id, winner),) = [
        (result.token_id, profile)
        for result, profile in zip(results, profiles, strict=True)
        if isinstance(result, GenerateKeyResponse)
    ]
    assert _stored(proxy, token_id) == ({"tickets": winner}, ["tickets"])
    assert _written(proxy) == (1, 1, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_server_row_locked_elsewhere_answers_409_after_the_lock_wait_and_creates_nothing(proxy: str) -> None:
    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        with pytest.raises((HTTPException, ProxyException)) as busy:
            await generate_key_fn(_request(_GRANT), _ADMIN, None)

    assert _refusal(busy.value) == (
        409,
        str({"error": "Another request is changing this MCP server. Retry in a few seconds."}),
    )
    assert _written(proxy) == (0, 0, 0)


async def _key(grants: Mapping[str, str] | None = None, fields: Mapping[str, object] | None = None) -> str:
    permission: Final = {"mcp_servers": ["tickets"], **({} if grants is None else {"mcp_auth_profiles": grants})}
    created: Final = await generate_key_fn(_request(permission, fields), _ADMIN, None)
    assert created.token_id is not None
    return created.token_id


def _update(token_hash: str, fields: Mapping[str, object], caller: UserAPIKeyAuth = _ADMIN) -> Awaitable[object]:
    return update_key_fn(
        Request({"type": "http", "method": "POST", "path": "/key/update", "headers": [], "server": ("test", 80)}),
        UpdateKeyRequest.model_validate({"key": token_hash, **fields}),
        caller,
        None,
    )


def _rows(url: str, token_hash: str) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT row_to_json(k)::text, row_to_json(p)::text FROM "LiteLLM_VerificationToken" k '
            'LEFT JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (token_hash,),
        ).fetchone()


def _key_columns(url: str, token_hash: str) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT key_alias, max_budget, p.vector_stores FROM "LiteLLM_VerificationToken" k '
            'LEFT JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (token_hash,),
        ).fetchone()


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    ("stored", "sent", "written"),
    [
        (None, {"tickets": "reader"}, {"tickets": "Reader"}),
        ({"tickets": "Reader"}, {"tickets": "WRITER"}, {"tickets": "Writer"}),
        ({"tickets": "Reader"}, {}, None),
    ],
    ids=["set", "change", "clear"],
)
async def test_an_admin_update_writes_the_sent_grants_with_the_keys_other_fields(
    proxy: str, stored: Mapping[str, str] | None, sent: Mapping[str, str], written: Mapping[str, str] | None
) -> None:
    token: Final = await _key(stored)

    await _update(
        token, {"key_alias": "renamed", "object_permission": {"vector_stores": ["docs"], "mcp_auth_profiles": sent}}
    )

    assert _stored(proxy, token) == (written, ["tickets"])
    assert _key_columns(proxy, token) == ("renamed", None, ["docs"])
    assert _written(proxy) == (1, 1, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize("sent", [{}, {"mcp_auth_profiles": None}], ids=["omitted", "null"])
async def test_updating_other_key_permissions_keeps_a_stored_grant(proxy: str, sent: Mapping[str, object]) -> None:
    token: Final = await _key({"tickets": "Reader"})

    await _update(token, {"object_permission": {"vector_stores": ["second"], **sent}})

    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])
    assert _key_columns(proxy, token) == (None, None, ["second"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_key_without_a_permission_gets_one_linked_with_its_grants(proxy: str) -> None:
    created: Final = await generate_key_fn(GenerateKeyRequest(), _ADMIN, None)
    assert created.token_id is not None

    await _update(
        created.token_id,
        {"object_permission": {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "reader"}}},
    )

    assert _stored(proxy, created.token_id) == ({"tickets": "Reader"}, ["tickets"])
    assert _written(proxy) == (1, 1, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize(
    ("sent", "fields", "refusal"),
    [
        ({"tickets": "Admin"}, {}, (400, "MCP server 'tickets' does not define auth profile 'Admin'.")),
        ({"wiki": "Reader"}, {}, (400, "This key, team or agent cannot reach MCP server 'wiki'.")),
        (
            {"tickets": "Writer"},
            {"soft_budget": 1.0},
            (400, "mcp_auth_profiles cannot be set together with soft_budget yet."),
        ),
        (
            {"tickets": "Writer"},
            {"project_id": "p"},
            (400, "mcp_auth_profiles cannot be set together with project_id yet."),
        ),
        (
            {"tickets": "Writer"},
            {"access_group_ids": []},
            (400, "mcp_auth_profiles cannot be set together with access_group_ids yet."),
        ),
        (
            {"tickets": "Writer"},
            {"team_id": "wiki-team"},
            (400, "This key, team or agent cannot reach MCP server 'tickets'."),
        ),
    ],
    ids=[
        "unknown-profile",
        "outside-the-keys-reach",
        "with-soft-budget",
        "with-project",
        "with-access-groups",
        "with-a-team-that-cannot-reach-the-server",
    ],
)
async def test_a_refused_grant_update_leaves_the_key_its_permission_and_its_grants_byte_identical(
    proxy: str, sent: Mapping[str, str], fields: Mapping[str, object], refusal: tuple[int, str]
) -> None:
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "before"})
    before: Final = (_rows(proxy, token), _written(proxy))

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _update(
            token,
            {
                "key_alias": "after",
                "object_permission": {"vector_stores": ["docs"], "mcp_auth_profiles": sent},
                **fields,
            },
        )

    assert _refusal(refused.value) == (refusal[0], str({"error": refusal[1]}))
    assert (_rows(proxy, token), _written(proxy)) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_is_capped_by_the_organization_stored_on_the_key(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"})
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute('UPDATE "LiteLLM_VerificationToken" SET organization_id = %s WHERE token = %s', ("wiki-org", token))
    before: Final = (_rows(proxy, token), _written(proxy))

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _update(token, {"object_permission": {"mcp_auth_profiles": {"tickets": "Writer"}}})

    assert _refusal(refused.value) == (
        400,
        str({"error": "This key, team or agent cannot reach MCP server 'tickets'."}),
    )
    assert (_rows(proxy, token), _written(proxy)) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize("caller", _NON_ADMINS, ids=lambda caller: str(caller.user_role))
@pytest.mark.parametrize("grants", [{"tickets": "Writer"}, {}], ids=["map", "empty"])
async def test_a_non_admin_update_that_sends_grants_is_refused_and_changes_nothing(
    proxy: str, caller: UserAPIKeyAuth, grants: Mapping[str, str]
) -> None:
    token: Final = await _key({"tickets": "Reader"})
    before: Final = _rows(proxy, token)

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _update(token, {"key_alias": "after", "object_permission": {"mcp_auth_profiles": grants}}, caller)

    assert _refusal(refused.value) == (403, str({"error": "Only a proxy admin can set mcp_auth_profiles."}))
    assert _rows(proxy, token) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_bulk_update_writes_each_keys_grants_and_refuses_only_the_bad_row(proxy: str) -> None:
    granted: Final = await _key()
    refused: Final = await _key({"tickets": "Reader"})
    untouched: Final = await _key({"tickets": "Reader"})
    refused_before: Final = _rows(proxy, refused)

    result: Final = await bulk_update_keys(
        BulkUpdateKeyRequest.model_validate(
            {
                "keys": [
                    {"key": granted, "object_permission": {"mcp_auth_profiles": {"tickets": "writer"}}},
                    {
                        "key": refused,
                        "max_budget": 5.0,
                        "object_permission": {"mcp_auth_profiles": {"tickets": "Admin"}},
                    },
                    {"key": untouched, "max_budget": 5.0},
                ]
            }
        ),
        _ADMIN,
        None,
    )

    assert [update.key for update in result.successful_updates] == [granted, untouched]
    assert [(failed.key, failed.failed_reason) for failed in result.failed_updates] == [
        (refused, "MCP server 'tickets' does not define auth profile 'Admin'.")
    ]
    assert _stored(proxy, granted) == ({"tickets": "Writer"}, ["tickets"])
    assert _rows(proxy, refused) == refused_before
    assert (_stored(proxy, untouched), _key_columns(proxy, untouched)) == (
        ({"tickets": "Reader"}, ["tickets"]),
        (None, 5.0, []),
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_waiting_on_a_locked_server_answers_409_and_changes_nothing(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "before"})
    before: Final = _rows(proxy, token)

    with psycopg.connect(proxy) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        with pytest.raises((HTTPException, ProxyException)) as busy:
            await _update(
                token, {"key_alias": "after", "object_permission": {"mcp_auth_profiles": {"tickets": "Writer"}}}
            )

    assert _refusal(busy.value) == (
        409,
        str({"error": "Another request is changing this MCP server. Retry in a few seconds."}),
    )
    assert _rows(proxy, token) == before


def _lock_waiters(url: str) -> int:
    with psycopg.connect(url) as db:
        row: Final = db.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND datname = current_database()"
        ).fetchone()
    return 0 if row is None else int(row[0])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_answers_409_when_the_key_changed_after_it_was_read(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "before"})
    with psycopg.connect(proxy) as db:
        permission: Final = db.execute(
            'SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,)
        ).fetchone()
    assert permission is not None

    with psycopg.connect(proxy) as holder:
        holder.execute(
            'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s FOR UPDATE', permission
        )
        update: Final = asyncio.create_task(
            _update(token, {"key_alias": "late", "object_permission": {"mcp_auth_profiles": {"tickets": "Writer"}}})
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting > 0)
        holder.execute(
            'UPDATE "LiteLLM_VerificationToken" SET key_alias = %s, settings_updated_at = now() WHERE token = %s',
            ("concurrent", token),
        )
    with pytest.raises((HTTPException, ProxyException)) as changed:
        await update

    assert _refusal(changed.value) == (
        409,
        str({"error": "The key changed while this update was running. Retry the request."}),
    )
    assert (_stored(proxy, token), _key_columns(proxy, token)) == (
        ({"tickets": "Reader"}, ["tickets"]),
        ("concurrent", None, []),
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_on_a_key_with_tool_permissions_writes_both(proxy: str) -> None:
    created: Final = await generate_key_fn(
        _request(
            {
                "mcp_servers": ["tickets"],
                "mcp_tool_permissions": {"tickets": ["read"]},
                "mcp_auth_profiles": {"tickets": "Reader"},
            }
        ),
        _ADMIN,
        None,
    )
    assert created.token_id is not None

    await _update(
        created.token_id,
        {
            "object_permission": {
                "mcp_tool_permissions": {"tickets": ["read", "write"]},
                "mcp_auth_profiles": {"tickets": "Writer"},
            }
        },
    )

    with psycopg.connect(proxy) as db:
        tools: Final = db.execute(
            'SELECT p.mcp_tool_permissions FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (created.token_id,),
        ).fetchone()
    assert (_stored(proxy, created.token_id), tools) == (
        ({"tickets": "Writer"}, ["tickets"]),
        ({"tickets": ["read", "write"]},),
    )


def _link_to_a_missing_permission(url: str, token_hash: str, object_permission_id: str) -> None:
    constraint: Final = '"LiteLLM_VerificationToken_object_permission_id_fkey"'
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(f'ALTER TABLE "LiteLLM_VerificationToken" DROP CONSTRAINT {constraint}')
        db.execute(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s WHERE token = %s',
            (object_permission_id, token_hash),
        )
        db.execute(
            f'ALTER TABLE "LiteLLM_VerificationToken" ADD CONSTRAINT {constraint} FOREIGN KEY (object_permission_id) '
            'REFERENCES "LiteLLM_ObjectPermissionTable"(object_permission_id) ON DELETE SET NULL ON UPDATE CASCADE '
            "NOT VALID"
        )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_on_a_key_linked_to_a_missing_permission_recreates_it_under_the_same_id(
    proxy: str,
) -> None:
    created: Final = await generate_key_fn(GenerateKeyRequest(team_id="tickets-team"), _ADMIN, None)
    assert created.token_id is not None
    _link_to_a_missing_permission(proxy, created.token_id, "missing-permission")

    await _update(created.token_id, {"object_permission": {"mcp_auth_profiles": {"tickets": "writer"}}})

    with psycopg.connect(proxy) as db:
        linked: Final = db.execute(
            'SELECT p.object_permission_id, p.mcp_auth_profiles FROM "LiteLLM_VerificationToken" k '
            'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE k.token = %s',
            (created.token_id,),
        ).fetchone()
    assert linked == ("missing-permission", {"tickets": "Writer"})


def _hold_key_row(holder: psycopg.Connection[tuple[object, ...]], token_hash: str) -> None:
    holder.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE', (token_hash,))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.parametrize("grants", [None, {}], ids=["null", "clear"])
async def test_clearing_absent_grants_preserves_an_unscoped_key(proxy: str, grants: Mapping[str, str] | None) -> None:
    created: Final = await generate_key_fn(GenerateKeyRequest(), _ADMIN, None)
    assert created.token_id is not None
    assert _written(proxy) == (1, 0, 0)

    await _update(created.token_id, {"key_alias": "edited", "object_permission": {"mcp_auth_profiles": grants}})

    assert _written(proxy) == (1, 0, 0)
    assert _key_columns(proxy, created.token_id) == ("edited", None, None)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_stale_permission_edit_cannot_replace_a_concurrently_linked_grant(proxy: str) -> None:
    created: Final = await generate_key_fn(GenerateKeyRequest(), _ADMIN, None)
    token: Final = created.token_id
    assert token is not None
    edit: Final = {"object_permission": {"vector_stores": ["docs"]}}
    with psycopg.connect(proxy) as holder:
        _hold_key_row(holder, token)
        grant: Final = asyncio.create_task(_update(token, {"object_permission": _GRANT}))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        ordinary: Final = asyncio.create_task(_update(token, edit))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 2)
    await grant
    with pytest.raises((HTTPException, ProxyException)) as changed:
        await ordinary
    assert _refusal(changed.value)[0] == 409

    await _update(token, edit)
    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])
    assert _key_columns(proxy, token) == (None, None, ["docs"])
    assert _written(proxy) == (1, 1, 0)


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_and_a_project_assignment_queued_on_one_key_both_commit(proxy: str) -> None:
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ProjectTable" (project_id, team_id, created_by, updated_by) '
            "VALUES ('tickets-project', 'tickets-team', 'admin', 'admin') ON CONFLICT DO NOTHING"
        )
    token: Final = await _key({"tickets": "Reader"}, {"team_id": "tickets-team"})

    with psycopg.connect(proxy) as holder:
        _hold_key_row(holder, token)
        grant: Final = asyncio.create_task(
            _update(token, {"object_permission": {"mcp_auth_profiles": {"tickets": "Writer"}}})
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        project: Final = asyncio.create_task(
            _update(token, {"project_id": "tickets-project", "object_permission": {"vector_stores": ["docs"]}})
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 2)
    await asyncio.gather(grant, project)

    with psycopg.connect(proxy) as db:
        assigned: Final = db.execute(
            'SELECT project_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,)
        ).fetchone()
    assert (_stored(proxy, token)[0], _key_columns(proxy, token)[2], assigned) == (
        {"tickets": "Writer"},
        ["docs"],
        ("tickets-project",),
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_grant_update_and_a_soft_budget_update_queued_on_one_key_both_commit(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"})

    with psycopg.connect(proxy) as holder:
        _hold_key_row(holder, token)
        grant: Final = asyncio.create_task(
            _update(token, {"object_permission": {"mcp_auth_profiles": {"tickets": "Writer"}}})
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 1)
        budget: Final = asyncio.create_task(_update(token, {"soft_budget": 3.0}))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(proxy), lambda waiting: waiting == 2)
    await asyncio.gather(grant, budget)

    with psycopg.connect(proxy) as db:
        soft_budget: Final = db.execute(
            'SELECT b.soft_budget FROM "LiteLLM_VerificationToken" k JOIN "LiteLLM_BudgetTable" b USING (budget_id) '
            "WHERE k.token = %s",
            (token,),
        ).fetchone()
    assert (_stored(proxy, token), soft_budget) == (({"tickets": "Writer"}, ["tickets"]), (3.0,))


_GRANT_EDITS: Final[Mapping[str, Mapping[str, object]]] = {
    "omit": {},
    "null": {"mcp_auth_profiles": None},
    "clear": {"mcp_auth_profiles": {}},
    "replace": {"mcp_auth_profiles": {"tickets": "WRITER"}},
    "default": {"mcp_auth_profiles": {"tickets": "default"}},
    "reject": {"mcp_auth_profiles": {"tickets": "unknown"}},
}


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("proxy", "profiles_in_use")
@settings(max_examples=20, deadline=None)
@example(edits=["replace", "replace", "omit", "null", "reject", "clear", "clear", "reject", "default"])
@given(edits=st.lists(st.sampled_from(tuple(_GRANT_EDITS)), min_size=1, max_size=8))
async def test_only_the_last_successful_grant_edit_survives(key_database: str, edits: list[str]) -> None:
    token: Final = await _key({"tickets": "Reader"})
    changes: Final = {"clear": None, "replace": {"tickets": "Writer"}, "default": {"tickets": "default"}}
    assert _stored(key_database, token) == ({"tickets": "Reader"}, ["tickets"])
    for index, edit in enumerate(edits):
        fields: Final = {"max_budget": 2 if edit == "reject" else 1, "object_permission": _GRANT_EDITS[edit]}
        if edit == "reject":
            before: Final = _rows(key_database, token)
            with pytest.raises((HTTPException, ProxyException)) as refused:
                await _update(token, fields)
            assert _refusal(refused.value)[0] == 400
            assert _rows(key_database, token) == before
        else:
            await _update(token, fields)
            columns: Final = _key_columns(key_database, token)
            assert columns is not None and columns[1] == 1
        expected: Final = next(
            (changes[action] for action in reversed(edits[: index + 1]) if action in changes), {"tickets": "Reader"}
        )
        assert _stored(key_database, token) == (expected, ["tickets"])
        info: Final = await info_key_fn(key=token, user_api_key_dict=_ADMIN)
        assert _shown_grants(info) == (expected or "absent")


def _set_grant_column(url: str, token_hash: str, raw: str) -> None:
    with psycopg.connect(url) as db:
        db.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb WHERE object_permission_id = '
            '(SELECT object_permission_id FROM "LiteLLM_VerificationToken" WHERE token = %s)',
            (raw, token_hash),
        )


_STRANDED: Final = (
    "This update would leave the auth profile grant for MCP server 'tickets' out of reach. "
    "Send mcp_auth_profiles without 'tickets' in the same update."
)


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
@pytest.mark.parametrize(
    "reach_change",
    [{"object_permission": {"mcp_servers": ["wiki"]}}, {"team_id": "wiki-team"}],
    ids=["narrows-the-keys-servers", "moves-to-a-team-without-the-server"],
)
async def test_a_reach_change_that_strands_a_stored_grant_is_refused_and_changes_nothing(
    proxy: str, reach_change: Mapping[str, object]
) -> None:
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "before"})
    before: Final = (_rows(proxy, token), _written(proxy))

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _update(token, {"key_alias": "after", **reach_change})

    assert _refusal(refused.value) == (400, str({"error": _STRANDED}))
    assert (_rows(proxy, token), _written(proxy)) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_bulk_row_whose_reach_change_strands_a_grant_fails_alone(proxy: str) -> None:
    stranded: Final = await _key({"tickets": "Reader"})
    before: Final = _rows(proxy, stranded)
    plain: Final = await _key()

    result: Final = await bulk_update_keys(
        BulkUpdateKeyRequest.model_validate(
            {
                "keys": [
                    {"key": stranded, "object_permission": {"mcp_servers": ["wiki"]}},
                    {"key": plain, "object_permission": {"mcp_servers": ["wiki"]}},
                ]
            }
        ),
        _ADMIN,
        None,
    )

    assert [(failed.key, failed.failed_reason) for failed in result.failed_updates] == [(stranded, _STRANDED)]
    assert [update.key for update in result.successful_updates] == [plain]
    assert (_rows(proxy, stranded), _stored(proxy, plain)) == (before, (None, ["wiki"]))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
@pytest.mark.parametrize(
    ("stored", "sent", "written"),
    [
        ({"tickets": "Reader"}, {"mcp_servers": ["wiki"], "mcp_auth_profiles": {}}, (None, ["wiki"])),
        (None, {"mcp_servers": ["wiki"]}, (None, ["wiki"])),
        ({"tickets": "Reader"}, {"mcp_servers": ["tickets", "wiki"]}, ({"tickets": "Reader"}, ["tickets", "wiki"])),
    ],
    ids=["with-a-new-grant-map", "on-a-key-without-grants", "that-keeps-the-grant-in-reach"],
)
async def test_a_reach_change_that_strands_no_grant_is_written(
    proxy: str, stored: Mapping[str, str] | None, sent: Mapping[str, object], written: tuple[object, ...]
) -> None:
    token: Final = await _key(stored)

    await _update(token, {"key_alias": "after", "object_permission": sent})

    assert (_stored(proxy, token), _key_columns(proxy, token)) == (written, ("after", None, []))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
@pytest.mark.parametrize(
    "fields",
    [{"soft_budget": 1.0}, {"project_id": "tickets-project"}],
    ids=["soft-budget", "project"],
)
async def test_a_reach_change_on_a_granted_key_with_a_budget_or_project_is_refused_and_changes_nothing(
    proxy: str, fields: Mapping[str, object]
) -> None:
    token: Final = await _key({"tickets": "Reader"}, {"team_id": "tickets-team"})
    before: Final = (_rows(proxy, token), _written(proxy))

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _update(token, {"object_permission": {"mcp_servers": []}, **fields})

    assert _refusal(refused.value) == (
        400,
        str(
            {
                "error": "A key with MCP auth profile grants cannot change its MCP reach together with soft_budget "
                "or project_id yet."
            }
        ),
    )
    assert (_rows(proxy, token), _written(proxy)) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_reach_change_on_a_key_whose_grants_cannot_be_read_answers_503_and_changes_nothing(
    proxy: str,
) -> None:
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "before"})
    _set_grant_column(proxy, token, '"unparseable"')
    before: Final = _rows(proxy, token)

    with pytest.raises((HTTPException, ProxyException)) as unreadable:
        await _update(token, {"key_alias": "after", "object_permission": {"mcp_servers": ["tickets", "wiki"]}})

    assert _refusal(unreadable.value) == (
        503,
        str(
            {
                "error": "This key's MCP auth profile grants could not be read. "
                "Retry, or send mcp_auth_profiles to replace them."
            }
        ),
    )
    assert _rows(proxy, token) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_stale_registry_cannot_hide_profiles_during_a_reach_change(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    token: Final = await _key({"tickets": "Reader"})
    before: Final = _rows(proxy, token)
    stale: Final = MCPServer(server_id="yaml-docs", name="yaml-docs", transport="http")
    monkeypatch.setattr(global_mcp_server_manager, "registry", {"yaml-docs": stale})
    global_mcp_server_manager.catalog.invalidate_snapshot()
    assert global_mcp_server_manager.get_registry()["yaml-docs"].additional_auth is None

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await _update(token, {"object_permission": {"mcp_servers": ["wiki"]}})

    assert _refusal(refused.value) == (400, str({"error": _STRANDED}))
    assert _rows(proxy, token) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_without_profiled_servers_a_reach_change_never_reads_the_grant_column(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        global_mcp_server_manager.registry, "wiki", MCPServer(server_id="wiki", name="wiki", transport="http")
    )
    token: Final = await _key({"tickets": "Reader"})
    _set_grant_column(proxy, token, '"unparseable"')

    await _update(token, {"key_alias": "after", "object_permission": {"mcp_servers": ["wiki"]}})

    assert (_stored(proxy, token), _key_columns(proxy, token)) == (("unparseable", ["wiki"]), ("after", None, []))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_key_that_moves_to_a_team_reaching_its_granted_server_keeps_the_grant(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"})

    await _update(token, {"team_id": "tickets-team"})

    with psycopg.connect(proxy) as db:
        team: Final = db.execute(
            'SELECT team_id FROM "LiteLLM_VerificationToken" WHERE token = %s', (token,)
        ).fetchone()
    assert (team, _stored(proxy, token)) == (("tickets-team",), ({"tickets": "Reader"}, ["tickets"]))


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
@pytest.mark.parametrize(
    ("resent", "servers"),
    [
        ({"object_permission": {"mcp_servers": ["tickets", "wiki"]}}, ["tickets", "wiki"]),
        ({"object_permission": {"mcp_servers": ["wiki", "tickets"]}}, ["wiki", "tickets"]),
        (
            {
                "object_permission": {
                    "mcp_servers": ["tickets", "wiki"],
                    "mcp_access_groups": [],
                    "mcp_toolsets": [],
                    "mcp_tool_permissions": {},
                }
            },
            ["tickets", "wiki"],
        ),
        ({"access_group_ids": ["group-b", "group-a"]}, ["tickets", "wiki"]),
    ],
    ids=["as-stored", "reordered", "full-object-with-empty-fields", "reordered-access-groups"],
)
async def test_resending_unchanged_reach_on_a_key_a_team_edit_stranded_is_written(
    proxy: str, resent: Mapping[str, object], servers: Sequence[str]
) -> None:
    team: Final = f"team-{uuid4()}"
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) '
            "VALUES (%s, ARRAY['tickets', 'wiki'])",
            (team,),
        )
        db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id) VALUES (%s, %s)', (team, team))
    created: Final = await generate_key_fn(
        _request({"mcp_servers": ["tickets", "wiki"], "mcp_auth_profiles": {"tickets": "Reader"}}, {"team_id": team}),
        _ADMIN,
        None,
    )
    assert created.token_id is not None
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            "UPDATE \"LiteLLM_VerificationToken\" SET access_group_ids = ARRAY['group-a', 'group-b'] WHERE token = %s",
            (created.token_id,),
        )
        db.execute(
            "UPDATE \"LiteLLM_ObjectPermissionTable\" SET mcp_servers = ARRAY['wiki'] WHERE object_permission_id = %s",
            (team,),
        )

    await _update(created.token_id, {"key_alias": "after", **resent})

    assert (_stored(proxy, created.token_id), _key_columns(proxy, created.token_id)) == (
        ({"tickets": "Reader"}, servers),
        ("after", None, []),
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_an_update_by_alias_that_empties_the_reach_a_grant_needs_is_refused(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(proxy_server.general_settings, "require_key_mcp_access_defined", True)
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "by-alias", "team_id": "tickets-team"})
    before: Final = (_rows(proxy, token), _written(proxy))

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await update_key_fn(
            Request({"type": "http", "method": "POST", "path": "/key/update", "headers": [], "server": ("test", 80)}),
            UpdateKeyRequest.model_validate({"key_alias": "by-alias", "object_permission": {"mcp_servers": []}}),
            _ADMIN,
            None,
        )

    assert _refusal(refused.value) == (400, str({"error": _STRANDED}))
    assert (_rows(proxy, token), _written(proxy)) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_sent_grant_map_replaces_grants_that_cannot_be_read(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"})
    _set_grant_column(proxy, token, '"unparseable"')

    await _update(
        token, {"object_permission": {"mcp_servers": ["tickets", "wiki"], "mcp_auth_profiles": {"tickets": "Writer"}}}
    )

    assert _stored(proxy, token) == ({"tickets": "Writer"}, ["tickets", "wiki"])


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
@pytest.mark.parametrize(
    "change",
    [{"object_permission": {"mcp_servers": ["wiki"]}}, {"team_id": "wiki-team"}],
    ids=["narrows-the-keys-servers", "moves-to-a-team-without-the-server"],
)
async def test_a_regenerate_that_changes_a_granted_keys_reach_is_refused_and_changes_nothing(
    proxy: str, monkeypatch: pytest.MonkeyPatch, change: Mapping[str, object]
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "before"})
    before: Final = (_rows(proxy, token), _written(proxy))

    with pytest.raises((HTTPException, ProxyException)) as refused:
        await regenerate_key_fn(key=token, data=RegenerateKeyRequest.model_validate(change), user_api_key_dict=_ADMIN)

    assert _refusal(refused.value) == (
        400,
        str(
            {
                "error": "A key with MCP auth profile grants cannot change its MCP reach on /key/regenerate yet. "
                "Change it on /key/update."
            }
        ),
    )
    assert (_rows(proxy, token), _written(proxy)) == before


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_regenerate_that_changes_the_reach_of_a_key_without_grants_is_written(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    token: Final = await _key()

    regenerated: Final = await regenerate_key_fn(
        key=token,
        data=RegenerateKeyRequest.model_validate({"object_permission": {"mcp_servers": ["wiki"]}}),
        user_api_key_dict=_ADMIN,
    )

    assert regenerated is not None
    assert (_stored(proxy, token), _stored(proxy, regenerated.token_id)) == (None, (None, ["wiki"]))


def _scheduled_rotation(token_hash: str) -> Awaitable[GenerateKeyResponse | None]:
    return regenerate_key_fn(
        data=RegenerateKeyRequest(
            key=token_hash, key_alias="rotated", grace_period=LITELLM_KEY_ROTATION_GRACE_PERIOD or None
        ),
        user_api_key_dict=UserAPIKeyAuth.get_litellm_internal_jobs_user_api_key_auth(),
        litellm_changed_by=LITELLM_INTERNAL_JOBS_SERVICE_ACCOUNT_NAME,
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
@pytest.mark.parametrize(
    "regenerate",
    [lambda token_hash: regenerate_key_fn(key=token_hash, user_api_key_dict=_ADMIN), _scheduled_rotation],
    ids=["no-request-body", "scheduled-rotation"],
)
async def test_a_regenerate_that_keeps_a_granted_keys_reach_rotates_it_with_its_grant(
    proxy: str, monkeypatch: pytest.MonkeyPatch, regenerate: Callable[[str], Awaitable[GenerateKeyResponse | None]]
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    token: Final = await _key({"tickets": "Reader"}, {"key_alias": "rotated"})

    regenerated: Final = await regenerate(token)

    assert isinstance(regenerated, GenerateKeyResponse)
    assert (_stored(proxy, token), _stored(proxy, regenerated.token_id)) == (None, ({"tickets": "Reader"}, ["tickets"]))


def _shown_record(response: object) -> Mapping[str, object]:
    body: Final = jsonable_encoder(response)
    return body.get("info") or body


def _shown_grants(response: object) -> object:
    return _shown_record(response).get("mcp_auth_profiles", "absent")


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
@pytest.mark.parametrize(
    ("raw_grants", "shown"),
    [
        ('{"tickets": "Reader"}', {"tickets": "Reader"}),
        ('"unparseable"', "unreadable"),
        ('{"tickets": 1}', "unreadable"),
        (None, "absent"),
    ],
    ids=["granted", "not-json-object", "non-string-profile", "no-grants"],
)
async def test_key_info_shows_the_stored_grants_beside_object_permission_never_inside_it(
    proxy: str, raw_grants: str | None, shown: object
) -> None:
    token: Final = await _key(None if raw_grants is None else {"tickets": "Reader"})
    if raw_grants is not None:
        _set_grant_column(proxy, token, raw_grants)

    record: Final = _shown_record(await info_key_fn(key=token, user_api_key_dict=_ADMIN))

    assert (record.get("mcp_auth_profiles", "absent"), "mcp_auth_profiles" in record["object_permission"]) == (
        shown,
        False,
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_non_admin_owner_sees_the_grants_on_their_own_key(proxy: str) -> None:
    owner: Final = _NON_ADMINS[0]
    token: Final = await _key({"tickets": "Reader"}, {"user_id": owner.user_id})

    assert _shown_grants(await info_key_fn(key=token, user_api_key_dict=owner)) == {"tickets": "Reader"}


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_team_admin_can_send_back_the_object_permission_they_read_and_keeps_the_grants(proxy: str) -> None:
    team: Final = f"team-{uuid4()}"
    lead: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-lead")
    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) '
            "VALUES (%s, ARRAY['tickets'])",
            (team,),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id, members_with_roles) '
            "VALUES (%s, %s, %s::jsonb)",
            (team, team, json.dumps([{"user_id": lead.user_id, "role": "admin"}])),
        )
    token: Final = await _key({"tickets": "Reader"}, {"team_id": team, "user_id": lead.user_id})
    record: Final = _shown_record(await info_key_fn(key=token, user_api_key_dict=lead))

    await _update(token, {"object_permission": record["object_permission"]}, lead)

    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_an_admin_can_send_back_the_object_permission_of_a_key_whose_grants_are_unreadable(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"})
    _set_grant_column(proxy, token, '"unparseable"')
    record: Final = _shown_record(await info_key_fn(key=token, user_api_key_dict=_ADMIN))

    await _update(token, {"object_permission": record["object_permission"]}, _ADMIN)

    assert _shown_grants(await info_key_fn(key=token, user_api_key_dict=_ADMIN)) == "unreadable"


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_key_info_tracks_the_last_profiled_server_across_catalog_revisions(proxy: str) -> None:
    token: Final = await _key({"tickets": "Reader"})
    assert _shown_grants(await info_key_fn(key=token, user_api_key_dict=_ADMIN)) == {"tickets": "Reader"}

    with psycopg.connect(proxy, autocommit=True) as db:
        db.execute('INSERT INTO "LiteLLM_MCPServerTable" (server_id) VALUES (%s)', ("yaml-docs",))
        try:
            assert _shown_grants(await info_key_fn(key=token, user_api_key_dict=_ADMIN)) == "absent"
        finally:
            db.execute('DELETE FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', ("yaml-docs",))

    assert _shown_grants(await info_key_fn(key=token, user_api_key_dict=_ADMIN)) == {"tickets": "Reader"}
    assert _stored(proxy, token) == ({"tickets": "Reader"}, ["tickets"])


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_without_profiled_servers_key_info_never_reads_the_grant_column(
    proxy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        global_mcp_server_manager.registry, "wiki", MCPServer(server_id="wiki", name="wiki", transport="http")
    )
    token: Final = await _key({"tickets": "Reader"})
    _set_grant_column(proxy, token, '"unparseable"')

    assert _shown_grants(await info_key_fn(key=token, user_api_key_dict=_ADMIN)) == "absent"


def _list(*, return_full_object: bool) -> Awaitable[object]:
    return list_keys(
        request=Request({"type": "http", "method": "GET", "path": "/key/list", "headers": [], "server": ("test", 80)}),
        user_api_key_dict=_ADMIN,
        page=1,
        size=10,
        user_id=None,
        team_id=None,
        organization_id=None,
        key_hash=None,
        key_alias=None,
        search=None,
        return_full_object=return_full_object,
        include_team_keys=False,
        include_created_by_keys=False,
        sort_by="key_alias",
        sort_order="asc",
        expand=None,
        status=None,
        project_id=None,
        access_group_id=None,
        agent_id=None,
        substring_matching=False,
        expires=None,
    )


async def _listed_keys(proxy: str) -> tuple[str, str, str]:
    granted: Final = await _key({"tickets": "Reader"}, {"key_alias": "a-granted"})
    unreadable: Final = await _key({"tickets": "Writer"}, {"key_alias": "b-unreadable"})
    _set_grant_column(proxy, unreadable, '"unparseable"')
    plain: Final = await _key(None, {"key_alias": "c-plain"})
    return granted, unreadable, plain


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_full_key_list_shows_each_keys_stored_grants(proxy: str) -> None:
    tokens: Final = await _listed_keys(proxy)

    listed: Final = jsonable_encoder(await _list(return_full_object=True))["keys"]

    assert [(key["token"], _shown_grants(key)) for key in listed] == list(
        zip(tokens, [{"tickets": "Reader"}, "unreadable", "absent"], strict=True)
    )


@pytest.mark.asyncio(loop_scope=_LOOP)
@pytest.mark.usefixtures("profiles_in_use")
async def test_a_token_only_key_list_carries_tokens_only(proxy: str) -> None:
    tokens: Final = await _listed_keys(proxy)

    assert jsonable_encoder(await _list(return_full_object=False)) == {
        "keys": list(tokens),
        "total_count": 3,
        "current_page": 1,
        "total_pages": 1,
    }


class _CallLog:
    def __init__(self) -> None:
        self.paths: tuple[str, ...] = ()


class _CountedCalls:
    def __init__(self, target: object, log: _CallLog, path: str = "prisma_client") -> None:
        self._target, self._log, self._path = target, log, path

    def __getattr__(self, name: str) -> object:
        value: Final = getattr(self._target, name)
        if isinstance(value, (str, bytes, int, float, bool, type(None), dict, list, tuple, type)):
            return value
        return _CountedCalls(value, self._log, f"{self._path}.{name}")

    def __call__(
        self,
        *args: object,
        **kwargs: object,  # kwargs-ok: forwards the wrapped call's own arguments
    ) -> object:
        assert callable(self._target)
        result: Final = self._target(*args, **kwargs)
        if not inspect.isawaitable(result):
            return result
        self._log.paths = (*self._log.paths, self._path)
        return result


async def _token_list_calls(monkeypatch: pytest.MonkeyPatch) -> tuple[str, ...]:
    log: Final = _CallLog()
    with monkeypatch.context() as patched:
        patched.setattr(proxy_server, "prisma_client", _CountedCalls(proxy_server.prisma_client, log))
        await _list(return_full_object=False)
    return log.paths


@pytest.mark.asyncio(loop_scope=_LOOP)
async def test_a_token_only_key_list_makes_the_same_database_calls_with_profiled_servers(
    proxy: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    await _listed_keys(proxy)
    without_profiles: Final = await _token_list_calls(monkeypatch)
    request.getfixturevalue("profiles_in_use")

    assert (len(without_profiles), await _token_list_calls(monkeypatch)) == (5, without_profiles)
