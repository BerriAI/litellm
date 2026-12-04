import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import jwt
import psycopg
import pytest
import pytest_asyncio
from cryptography.hazmat.primitives.asymmetric import ec
from starlette.requests import Request

from litellm.proxy.auth.auth_checks import OrganizationNotFoundError, get_org_object_for_request
from litellm.proxy.auth.connected_app_proofs import sha256_b64
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.connected_app_model_policy import read_registry_rows, registry_generation
from litellm.proxy.db.connected_app_tokens import (
    InvalidGrant,
    authenticate_client,
    check_access_revision,
    credential_digest,
    exchange_code,
    new_secret,
    read_access_identity,
    refresh_grant,
    revoke_grant,
)
from litellm.proxy.db.connected_apps import (
    ConnectedAppMembershipDenied,
    ConnectedAppPolicyUnavailable,
    ConnectedAppRepository,
    PublicKey,
)
from litellm.proxy.spend_tracking.budget_reservation import release_budget_reservation
from litellm.proxy.utils import PrismaClient
from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore, user_counter
from litellm.repositories.database import Database
from tests.integration._support.database import scratch_database
from tests.integration._support.openai_wire import chat_reply
from tests.integration._support.wire import wire_server

if TYPE_CHECKING:
    from prisma import Prisma

_MIGRATION = (
    Path(__file__).resolve().parents[3]
    / "litellm/proxy-extras/litellm_proxy_extras/migrations/20261202000000_connected_apps/migration.sql"
)
_REGISTRY_MIGRATION = _MIGRATION.parent.parent / "20261206000000_connected_app_registry_revision/migration.sql"
_CLIENT = "llmca_client_" + "A" * 43


class Writer:
    def __init__(self, db: "Prisma") -> None:
        self.writer_db = db


@pytest.mark.asyncio
async def test_strict_organization_policy_reads_committed_primary_over_warm_cache(database: str) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    with psycopg.connect(database) as conn:
        conn.execute(
            """CREATE TABLE "LiteLLM_BudgetTable" (
                   budget_id text PRIMARY KEY, budget_reset_count int NOT NULL DEFAULT 0,
                   created_at timestamp NOT NULL DEFAULT now(), updated_at timestamp NOT NULL DEFAULT now(),
                   created_by text NOT NULL DEFAULT 'owner', updated_by text NOT NULL DEFAULT 'owner');
               CREATE TABLE "LiteLLM_OrganizationTable" (
                   organization_id text PRIMARY KEY, organization_alias text, budget_id text, metadata jsonb,
                   models text[], spend float, model_spend jsonb, object_permission_id text,
                   created_by text NOT NULL, updated_by text NOT NULL);
               INSERT INTO "LiteLLM_BudgetTable" VALUES ('budget');
               INSERT INTO "LiteLLM_OrganizationTable" VALUES (
                   'org', 'before', 'budget', '{}', '{}', 0, '{}', NULL, 'owner', 'owner');"""
        )
    prisma = PrismaClient(database_url=database, proxy_logging_obj=proxy_logging_obj)
    db = await Database.open(prisma, database, None, writer_connections=2, reader_connections=0)
    cache = UserApiKeyCache()
    try:
        before = await get_org_object_for_request("org", prisma, cache, None, None)
        assert before is not None and before.organization_alias == "before"
        with psycopg.connect(database) as conn:
            conn.execute("""UPDATE "LiteLLM_OrganizationTable" SET organization_alias = 'after'""")
        fresh = await get_org_object_for_request("org", prisma, cache, None, None, check_db_only=True)
        assert fresh is not None and fresh.organization_alias == "after"
        cached = await get_org_object_for_request("org", prisma, cache, None, None)
        assert cached is not None and cached.organization_alias == "before"
        with psycopg.connect(database) as conn:
            conn.execute('DELETE FROM "LiteLLM_OrganizationTable"')
        with pytest.raises(OrganizationNotFoundError, match="Referenced organization"):
            await get_org_object_for_request("org", prisma, cache, None, None, check_db_only=True)
    finally:
        await db.aclose()


@pytest.mark.asyncio
async def test_strict_organization_bridge_routes_around_distinct_stale_reader() -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    with scratch_database("strict_writer") as writer, scratch_database("strict_reader") as reader:
        for dsn, alias in ((writer, "writer"), (reader, "stale reader")):
            with psycopg.connect(dsn) as conn:
                conn.execute(
                    """CREATE TABLE "LiteLLM_BudgetTable" (
                           budget_id text PRIMARY KEY, budget_reset_count int NOT NULL DEFAULT 0,
                           created_at timestamp NOT NULL DEFAULT now(), updated_at timestamp NOT NULL DEFAULT now(),
                           created_by text NOT NULL DEFAULT 'owner', updated_by text NOT NULL DEFAULT 'owner');
                       CREATE TABLE "LiteLLM_OrganizationTable" (
                           organization_id text PRIMARY KEY, organization_alias text, budget_id text NOT NULL, metadata jsonb,
                           models text[], spend float, model_spend jsonb, object_permission_id text,
                           created_by text NOT NULL, updated_by text NOT NULL);
                       INSERT INTO "LiteLLM_BudgetTable" VALUES ('budget')"""
                )
                conn.execute(
                    """INSERT INTO "LiteLLM_OrganizationTable" VALUES (
                           'org', %s, 'budget', '{}', '{}', 0, '{}', NULL, 'owner', 'owner')""",
                    (alias,),
                )
        prisma = PrismaClient(database_url=writer, proxy_logging_obj=proxy_logging_obj)
        db = await Database.open(prisma, writer, reader, writer_connections=2, reader_connections=2)
        try:
            ordinary = await get_org_object_for_request("org", prisma, UserApiKeyCache(), None, None)
            strict = await get_org_object_for_request("org", prisma, UserApiKeyCache(), None, None, check_db_only=True)
            assert ordinary is not None and ordinary.organization_alias == "stale reader"
            assert strict is not None and strict.organization_alias == "writer"
        finally:
            await db.aclose()


@pytest.fixture
def database() -> Iterator[str]:
    with scratch_database("connected_apps") as dsn:
        with psycopg.connect(dsn) as conn:
            conn.execute(
                """CREATE TABLE "LiteLLM_UserTable" (user_id text PRIMARY KEY, teams text[], metadata jsonb, spend float,
                                                      user_alias text, models text[], password_reset_required boolean,
                                                      organization_id text, object_permission_id text);
                   CREATE TABLE "LiteLLM_TeamTable" (team_id text PRIMARY KEY, members_with_roles jsonb, spend float,
                                                      models text[], blocked boolean NOT NULL DEFAULT false,
                                                      organization_id text);
                   CREATE TABLE "LiteLLM_TeamMembership" (user_id text, team_id text, budget_id text, spend float,
                                                          PRIMARY KEY (user_id, team_id));"""
            )
            conn.execute(_MIGRATION.read_text(), prepare=False)
            conn.execute(
                (_MIGRATION.parent.parent / "20261203000000_connected_app_browser/migration.sql").read_text(),
                prepare=False,
            )
            conn.execute(
                """INSERT INTO "LiteLLM_UserTable" VALUES ('u', ARRAY['t'], '{}', 0);
                   INSERT INTO "LiteLLM_TeamTable" VALUES ('t', '[{"user_id":"u","role":"user"}]', 0);"""
            )
            assert conn.execute('SELECT count(*) FROM "LiteLLM_ConnectedAppGateway"').fetchone() == (0,)
        yield dsn


def test_connected_storage_migrations_can_be_replayed(database: str) -> None:
    with psycopg.connect(database) as conn:
        conn.execute(_MIGRATION.read_text(), prepare=False)
        conn.execute(
            (_MIGRATION.parent.parent / "20261203000000_connected_app_browser/migration.sql").read_text(),
            prepare=False,
        )
        assert conn.execute('SELECT user_id FROM "LiteLLM_UserTable"').fetchall() == [("u",)]


@pytest.mark.asyncio
async def test_connected_agent_scopes_survive_nullable_grant_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.connected_apps import connected_agents
    from litellm.proxy.auth.connected_app_admission import (
        ConnectedAdmissionError,
        ConnectedDecision,
        verify_connected_resource,
    )

    gateway_id = str(uuid4())
    with scratch_database("connected_agents") as dsn:
        schema = _MIGRATION.parents[4] / "proxy" / "schema.prisma"
        subprocess.run(
            [sys.executable, "-I", "-m", "prisma", "db", "push", "--skip-generate", "--schema", str(schema)],
            env={**os.environ, "DATABASE_URL": dsn},
            check=True,
            capture_output=True,
            timeout=90,
        )
        with psycopg.connect(dsn) as conn:
            conn.execute(_MIGRATION.read_text(), prepare=False)
            for migration in (
                "20261204000000_connected_app_policy_revisions",
                "20261206000000_connected_app_registry_revision",
                "20261207000000_connected_app_resource_revisions",
            ):
                conn.execute((_MIGRATION.parent.parent / migration / "migration.sql").read_text(), prepare=False)
            conn.execute(
                """INSERT INTO "LiteLLM_AgentsTable"
                       (agent_id, agent_name, agent_card_params, agent_access_groups, created_by, updated_by, updated_at)
                   VALUES ('shared', 'Shared', '{}', ARRAY['shared-group'], 'owner', 'owner', now()),
                          ('team-only', 'Team', '{}', ARRAY['shared-group'], 'owner', 'owner', now()),
                          ('user-only', 'User', '{}', ARRAY['user-group'], 'owner', 'owner', now());
                   INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents, agent_access_groups)
                   VALUES ('user', ARRAY['shared', 'user-only'], NULL), ('team', NULL, ARRAY['shared-group']);
                   INSERT INTO "LiteLLM_UserTable" (user_id, teams, object_permission_id)
                   VALUES ('u', ARRAY['t'], 'user');
                   INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles, object_permission_id, updated_at)
                   VALUES ('t', '[{"user_id":"u","role":"user"}]', 'team', now());"""
            )
            conn.execute('INSERT INTO "LiteLLM_ConnectedAppGateway" (instance_id) VALUES (%s)', (gateway_id,))
        with monkeypatch.context() as db_env:
            db_env.setenv("DATABASE_URL", dsn)
            db_env.delenv("DATABASE_URL_READ_REPLICA", raising=False)
            prisma = PrismaClient(database_url=dsn, proxy_logging_obj=proxy_server.proxy_logging_obj)
            await prisma.connect()
        db = await Database.open(prisma, dsn, None, writer_connections=2, reader_connections=0)
        try:
            monkeypatch.setattr(proxy_server, "prisma_client", prisma)
            now = datetime.now(timezone.utc)
            decision = ConnectedDecision(
                {"user_id": "u", "team_id": "t"},
                gateway_id,
                0,
                now.isoformat(),
                (now + timedelta(seconds=25)).isoformat(),
                monotonic() + 25,
            )
            auth = UserAPIKeyAuth(user_id="u", team_id="t", object_permission_id="user")
            auth.requires_fresh_policy = True
            auth.is_delegated = True
            assert tuple(agent.agent_id for agent in await connected_agents(decision, auth)) == ("shared",)
            with psycopg.connect(dsn) as conn:
                conn.execute("""INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ('roi_report', '{}');
                                UPDATE "LiteLLM_AgentsTable" SET spend = 1 WHERE agent_id = 'shared'""")
            await verify_connected_resource(decision)
            with psycopg.connect(dsn) as conn:
                conn.execute("""UPDATE "LiteLLM_AgentsTable" SET enabled = false WHERE agent_id = 'shared'""")
            with pytest.raises(ConnectedAdmissionError, match="gateway_policy_unavailable"):
                await verify_connected_resource(decision)
        finally:
            await db.aclose()


@pytest.mark.asyncio
async def test_local_qualification_pins_the_startup_digest(database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from prisma import Prisma

    from litellm.proxy import proxy_server
    from litellm.proxy.auth import connected_app_oauth

    issuer = "https://localhost:45443"
    monkeypatch.setenv("PROXY_BASE_URL", issuer)
    monkeypatch.setenv("LITELLM_CONNECTED_APPS_QUALIFICATION_MODE", "local")
    monkeypatch.setitem(proxy_server.general_settings, "enable_connected_apps", True)
    monkeypatch.setattr(connected_app_oauth._qualification, "issuer", None)
    async with Prisma(datasource={"url": database}) as db:
        monkeypatch.setattr(proxy_server, "prisma_client", Writer(db))
        await connected_app_oauth.initialize_local_qualification("startup-a")
        assert (await connected_app_oauth.advertised_capability() or {}).get("qualification") is True
        await connected_app_oauth.initialize_local_qualification("startup-a")
        with pytest.raises(RuntimeError, match="matching issuer and config"):
            await connected_app_oauth.initialize_local_qualification("startup-b")
        assert await connected_app_oauth.advertised_capability() is None
        rows = await db.query_raw('SELECT issuer, resource, approved_config_digest FROM "LiteLLM_ConnectedAppGateway"')
        assert rows == [{"issuer": issuer, "resource": issuer, "approved_config_digest": "startup-a"}]


def test_policy_revisions_commit_with_changes_and_ignore_spend(database: str) -> None:
    with psycopg.connect(database) as conn:
        conn.execute(
            """CREATE TABLE "LiteLLM_OrganizationTable" (spend float);
               CREATE TABLE "LiteLLM_BudgetTable" (max_budget float);
               CREATE TABLE "LiteLLM_ModelAccessGroupBudgetTable" (spend float);
               CREATE TABLE "LiteLLM_ObjectPermissionTable" (models text[]);
               CREATE TABLE "LiteLLM_AccessGroupTable" (access_model_names text[]);
               CREATE TABLE "LiteLLM_ModelTable" (aliases jsonb);
               CREATE TABLE "LiteLLM_ProxyModelTable" (model_name text, litellm_params jsonb);
               CREATE TABLE "LiteLLM_CredentialsTable" (credential_values jsonb);
               CREATE TABLE "LiteLLM_PolicyTable" (policy_name text);
               CREATE TABLE "LiteLLM_PolicyAttachmentTable" (models text[]);
               CREATE TABLE "LiteLLM_Config" (param_name text, param_value jsonb, reload_revision bigint);
               CREATE TABLE "LiteLLM_ConfigOverrides" (config_type text, config_value jsonb);
               INSERT INTO "LiteLLM_ConnectedAppGateway" (instance_id) VALUES (gen_random_uuid());"""
        )
        conn.execute(
            (_MIGRATION.parent.parent / "20261204000000_connected_app_policy_revisions/migration.sql").read_text(),
            prepare=False,
        )
        conn.commit()
        revision = 'SELECT authorization_revision FROM "LiteLLM_ConnectedAppGateway"'
        conn.execute('UPDATE "LiteLLM_UserTable" SET spend = 10')
        conn.execute('UPDATE "LiteLLM_TeamTable" SET spend = 5')
        conn.execute("UPDATE \"LiteLLM_UserTable\" SET models = ARRAY['test-model']")
        assert conn.execute(revision).fetchone() == (1,)
        conn.rollback()
        assert conn.execute(revision).fetchone() == (0,)
        conn.execute("INSERT INTO \"LiteLLM_AccessGroupTable\" VALUES (ARRAY['test-model'])")
        conn.execute("""INSERT INTO "LiteLLM_ProxyModelTable" VALUES ('test-model', '{}')""")
        conn.execute("""UPDATE "LiteLLM_ProxyModelTable" SET litellm_params = '{}'""")
        conn.commit()
        assert conn.execute(revision).fetchone() == (2,)


@pytest.mark.asyncio
async def test_connected_registry_generation_tracks_primary_rows(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prisma import Prisma

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.router_api import ChangeSet

    monkeypatch.setattr(proxy_server, "premium_user", True)
    with psycopg.connect(database) as conn:
        conn.execute(
            """ALTER TABLE "LiteLLM_TeamTable"
                   ADD COLUMN object_permission_id text,
                   ADD COLUMN access_group_ids text[], ADD COLUMN model_id integer, ADD COLUMN metadata jsonb;
               CREATE TABLE "LiteLLM_OrganizationTable" (
                   organization_id text, budget_id text, object_permission_id text, spend float,
                   model_spend jsonb, models text[]);
               CREATE TABLE "LiteLLM_BudgetTable" (budget_id text, max_budget float, allowed_models text[], rpm_limit int);
               CREATE TABLE "LiteLLM_ObjectPermissionTable" (object_permission_id text, models text[]);
               CREATE TABLE "LiteLLM_AccessGroupTable" (
                   access_group_id text, access_model_names text[], assigned_team_ids text[]);
               CREATE TABLE "LiteLLM_ModelTable" (id integer, aliases jsonb);
               CREATE TABLE "LiteLLM_ProxyModelTable" (
                   model_id text PRIMARY KEY, model_name text, litellm_params jsonb, model_info jsonb, blocked bool,
                   created_at timestamp DEFAULT now(), created_by text DEFAULT 'admin',
                   updated_at timestamp DEFAULT now(), updated_by text DEFAULT 'admin');
               CREATE TABLE "LiteLLM_CredentialsTable" (
                   credential_name text, display_name text, credential_values jsonb, credential_info jsonb);
               CREATE TABLE "LiteLLM_Config" (
                   param_name text PRIMARY KEY, param_value jsonb, last_run_at timestamp, reload_revision bigint DEFAULT 0);
               CREATE TABLE "LiteLLM_ConfigOverrides" (config_type text, config_value jsonb);
               INSERT INTO "LiteLLM_AccessGroupTable" VALUES ('group', ARRAY['group-model'], ARRAY['t']);
               INSERT INTO "LiteLLM_ModelTable" VALUES (1, '{"alias": "allowed-model"}');
               INSERT INTO "LiteLLM_ObjectPermissionTable" VALUES ('permission', ARRAY['allowed-model']);
               UPDATE "LiteLLM_TeamTable" SET model_id = 1, object_permission_id = 'permission',
                    metadata = '{"guardrails": ["team_guardrail"], "unrelated": "private"}';
               UPDATE "LiteLLM_UserTable" SET metadata = '{"cache_params": {"enabled": false}, "unrelated": "private"}';"""
        )
        conn.execute(
            (_MIGRATION.parent.parent / "20261204000000_connected_app_policy_revisions/migration.sql").read_text()
            .split("CREATE OR REPLACE TRIGGER", 1)[0],
            prepare=False,
        )
        conn.execute(_REGISTRY_MIGRATION.read_text(), prepare=False)
    async with Prisma(datasource={"url": database}) as db:
        repository = ConnectedAppRepository(cast(PrismaClient, Writer(db)))
        async with repository.transaction(issuance=True) as tx:
            registry_before = await read_registry_rows(tx)
        with psycopg.connect(database) as conn:
            conn.execute(
                """INSERT INTO "LiteLLM_BudgetTable" VALUES ('member-budget', 25.0, ARRAY['allowed-model'], 6);
                   INSERT INTO "LiteLLM_TeamMembership" VALUES ('u', 't', 'member-budget', 3.0);
                   INSERT INTO "LiteLLM_ProxyModelTable" (model_id, model_name, litellm_params, model_info, blocked)
                   VALUES ('deployment', 'allowed-model', '{"model":"openai/example"}', '{}', false);
                   INSERT INTO "LiteLLM_CredentialsTable" VALUES ('provider', NULL, '{}', '{}');
                   INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES
                   ('router_settings', '{"num_retries": 0}'),
                   ('litellm_settings', '{"success_callback": ["registry-test-callback"]}');"""
            )
        async with repository.transaction(issuance=True) as tx:
            registry_after = await read_registry_rows(tx)
        assert registry_before.models == registry_before.credentials == ()
        assert tuple(model.model_id for model in registry_after.models) == ("deployment",)
        assert tuple(credential["credential_name"] for credential in registry_after.credentials) == ("provider",)
        assert registry_after.router_settings == {"num_retries": 0}
        proxy_config = ProxyConfig()
        proxy_config.connected_startup_digest = "startup-digest"
        proxy_config.connected_startup_config = {
            "search_tools": [{"search_tool_name": "connected-search", "litellm_params": {"search_provider": "tavily"}}]
        }
        router = litellm.Router(
            model_list=[{
                "model_name": "startup",
                "litellm_params": {"model": "openai/startup"},
                "model_info": {"id": "startup-file"},
            }],
            ignore_invalid_deployments=False,
        )
        monkeypatch.setattr(litellm, "credential_list", litellm.credential_list)
        monkeypatch.setattr(litellm, "success_callback", [])
        monkeypatch.setattr(proxy_server, "store_model_in_db", True)
        monkeypatch.setenv("CONNECTED_REGISTRY_TEST_ENV", "startup")
        monkeypatch.setattr(proxy_server, "llm_router", router)
        monkeypatch.setattr(proxy_server, "llm_model_list", [])
        monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})

        async def reload_registry():
            await proxy_config.reload_configured_registry(
                cast(PrismaClient, Writer(db)), proxy_server.proxy_logging_obj
            )
            return proxy_config.loaded_connected_generation(router)

        try:
            initial = await reload_registry()
            assert initial == registry_generation(registry_after.database_generation, "startup-digest")
            assert router.registry().deployment("deployment") is not None
            assert [credential.credential_name for credential in litellm.credential_list] == ["provider"]
            assert [tool["search_tool_name"] for tool in router.search_tools] == ["connected-search"]
            assert litellm.success_callback == ["registry-test-callback"]

            with psycopg.connect(database) as conn:
                conn.execute("""UPDATE "LiteLLM_CredentialsTable" SET credential_values = '{"region_name":"test"}'""")
            rotated = await reload_registry()
            assert rotated is not None and rotated != initial
            assert litellm.credential_list[0].credential_values == {"region_name": "test"}

            with psycopg.connect(database) as conn:
                conn.execute("""UPDATE "LiteLLM_Config" SET param_value = '{"num_retries": 2}'
                             WHERE param_name = 'router_settings'""")
            configured = await reload_registry()
            assert configured is not None and configured != rotated
            with psycopg.connect(database) as conn:
                conn.execute("""INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES
                    ('model_list', '[{"model_name":"legacy-only","litellm_params":{"model":"openai/legacy"},
                        "model_info":{"id":"legacy-only"}}]')""")
            assert await reload_registry() == configured
            assert set(router.registry().names(kind="ids")) == {"startup-file", "deployment"}
            for change in (
                """UPDATE "LiteLLM_ProxyModelTable" SET blocked = true""",
                """INSERT INTO "LiteLLM_Config" (param_name, param_value, reload_revision)
                   VALUES ('environment_variables', '{"CONNECTED_REGISTRY_TEST_ENV":"database"}', 1)""",
                """INSERT INTO "LiteLLM_ConfigOverrides" VALUES ('future-override', '{}')""",
            ):
                with psycopg.connect(database) as conn:
                    conn.execute(change)
                generation = await reload_registry()
                assert generation is not None and generation != configured
                configured = generation
            assert os.environ["CONNECTED_REGISTRY_TEST_ENV"] == "database"

            router.apply(ChangeSet(delete=("deployment",)))
            assert proxy_config.loaded_connected_generation(router) is None
            assert await reload_registry() == configured

            with psycopg.connect(database) as conn:
                conn.execute("""DELETE FROM "LiteLLM_Config" WHERE param_name = 'environment_variables'""")
            deleted = await reload_registry()
            assert deleted is not None and deleted != configured
            assert os.environ["CONNECTED_REGISTRY_TEST_ENV"] == "startup"

            with psycopg.connect(database) as conn:
                conn.execute("""UPDATE "LiteLLM_ProxyModelTable" SET litellm_params = '[]'""")
            with pytest.raises(ConnectedAppPolicyUnavailable, match="Invalid model"):
                await reload_registry()
            assert proxy_config.loaded_connected_generation(router) is None
        finally:
            router.retire()
        assert registry_after.database_generation != registry_before.database_generation


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_change", [None, "user", "team"])
async def test_connected_entry_uses_primary_policy_and_rechecks_revision(
    monkeypatch: pytest.MonkeyPatch, policy_change: str | None
) -> None:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import connected_app_oauth
    from litellm.proxy.auth.connected_app_admission import ConnectedAdmissionError
    from litellm.proxy.auth.connected_app_models import dispatch_connected_model, verify_connected_model_dispatch
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    issuer = "https://gw.example"
    sender = ec.generate_private_key(ec.SECP256R1())
    jwk = jwt.algorithms.ECAlgorithm.to_jwk(sender.public_key(), as_dict=True)
    dpop = PublicKey(sha256_b64(json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode()), json.dumps(jwk))
    token = new_secret("llmca_at_")
    scopes = ["models:read", "models:invoke"]

    def request(method: str, path: str) -> Request:
        proof = jwt.encode(
            {
                "htm": method,
                "htu": issuer + path,
                "iat": int(datetime.now(timezone.utc).timestamp()),
                "jti": str(uuid4()),
                "ath": sha256_b64(token.encode()),
            },
            sender,
            algorithm="ES256",
            headers={"typ": "dpop+jwt", "jwk": jwk},
        )

        async def receive():
            return {
                "type": "http.request",
                "body": b'{"model":"alias","messages":[{"role":"user","content":"Hello"}]}',
            }

        return Request(
            {
                "type": "http",
                "method": method,
                "path": path,
                "query_string": b"",
                "headers": [
                    (b"authorization", f"DPoP {token}".encode()),
                    (b"dpop", proof.encode()),
                    (b"content-type", b"application/json"),
                ],
            },
            receive,
        )

    reply = chat_reply("chatcmpl-connected", "gpt-4o", "Connected reply", stream=False)
    with scratch_database("connected_shared_entry") as dsn, wire_server(lambda _: reply) as upstream:
        schema = Path(litellm.__file__).parent / "proxy" / "schema.prisma"
        subprocess.run(
            [sys.executable, "-I", "-m", "prisma", "db", "push", "--skip-generate", "--schema", str(schema)],
            env={**os.environ, "DATABASE_URL": dsn},
            check=True,
            capture_output=True,
            timeout=90,
        )
        with psycopg.connect(dsn) as conn:
            conn.execute(_MIGRATION.read_text(), prepare=False)
            conn.execute(
                (_MIGRATION.parent.parent / "20261204000000_connected_app_policy_revisions/migration.sql").read_text(),
                prepare=False,
            )
            conn.execute(_REGISTRY_MIGRATION.read_text(), prepare=False)
            conn.execute(
                """INSERT INTO "LiteLLM_UserTable" (user_id, teams, models, rpm_limit, tpm_limit, max_budget)
                   VALUES ('u', ARRAY['t'], ARRAY['served'], 9, 90, 10.0);
                   INSERT INTO "LiteLLM_ModelTable" (id, aliases, created_by, updated_by, updated_at)
                   VALUES (1, '{"alias":"served"}', 'owner', 'owner', now());
                   INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles, models, model_id, updated_at, metadata)
                   VALUES ('t', '[{"user_id":"u","role":"user"}]', ARRAY['served'], 1, now(),
                           '{"guardrails":["team_guardrail"]}');"""
            )
        with monkeypatch.context() as db_env:
            db_env.setenv("DATABASE_URL", dsn)
            db_env.delenv("DATABASE_URL_READ_REPLICA", raising=False)
            prisma = PrismaClient(database_url=dsn, proxy_logging_obj=proxy_server.proxy_logging_obj)
            await prisma.connect()
        db = await Database.open(prisma, dsn, None, writer_connections=2, reader_connections=0)
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "served",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "api_base": f"{upstream.url}/v1",
                        "api_key": "synthetic-connected-provider",
                    },
                    "model_info": {"id": "served"},
                }
            ]
        )
        cache = UserApiKeyCache()
        counters = SpendCounterStore(connect(None).spend_counters())
        config = proxy_server.ProxyConfig()
        monkeypatch.setenv("PROXY_BASE_URL", issuer)
        monkeypatch.setattr(connected_app_oauth, "RELEASE_GATES_PASSED", True)
        monkeypatch.setattr(proxy_server, "general_settings", {"enable_connected_apps": True})
        monkeypatch.setattr(proxy_server, "prisma_client", prisma)
        monkeypatch.setattr(proxy_server, "llm_router", router)
        monkeypatch.setattr(proxy_server, "proxy_config", config)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
        monkeypatch.setattr(proxy_server, "spend_counter_store", counters)
        try:
            repository = ConnectedAppRepository(prisma)
            assert await repository.register(
                client_id=_CLIENT,
                installation_id=str(uuid4()),
                redirect_uri="https://app.example/callback",
                scopes=scopes,
                team_ids=["t"],
                allow_personal=False,
                client_auth=PublicKey("assertion", "{}"),
                dpop=dpop,
                actor_id="owner",
            )
            async with repository.transaction(issuance=True) as tx:
                await tx.execute_raw('UPDATE "LiteLLM_ConnectedAppGateway" SET approved_config_digest = $1', "startup")
                identity = await repository.lock_identity(tx, _CLIENT, "u", "t")
                grant = str(uuid4())
                await tx.execute_raw(
                    """INSERT INTO "LiteLLM_ConnectedAppGrant"
                       (grant_id, refresh_hash, client_id, subject_id, team_incarnation_id, scopes, issuer, resource,
                        dpop_jkt, security_epoch, expires_at, idle_expires_at)
                       VALUES ($1::text::uuid, decode($2, 'hex'), $3, $4::text::uuid, $5::text::uuid,
                               ARRAY['models:read','models:invoke'], $6, $6, $7, $8::bigint,
                               now() + interval '1 hour', now() + interval '1 hour')""",
                    grant,
                    sha256(b"refresh").hexdigest(),
                    _CLIENT,
                    identity.subject_id,
                    identity.team_incarnation_id,
                    issuer,
                    dpop.jkt,
                    identity.security_epoch,
                )
                await tx.execute_raw(
                    """INSERT INTO "LiteLLM_ConnectedAppAccessToken" (token_hash, grant_id, expires_at)
                       VALUES (decode($1, 'hex'), $2::text::uuid, now() + interval '1 hour')""",
                    credential_digest("llmca_at_", token),
                    grant,
                )
                registry = await read_registry_rows(tx)
            config.connected_loaded_registry = (
                router,
                router.registry().version,
                config._connected_credential_digest(),
                registry_generation(registry.database_generation, "startup"),
            )

            listing_request = request("GET", "/v1/models")
            listing_auth = await user_api_key_auth(listing_request)
            listing = await proxy_server.model_list(listing_request, listing_auth)
            assert {row["id"] for row in listing["data"]} == {"alias", "served"}
            assert listing_auth.budget_reservation is None
            assert (await counters.read(user_counter("u")))[0] in (None, 0.0)
            with psycopg.connect(dsn) as conn:
                assert conn.execute('SELECT count(*) FROM "LiteLLM_ConnectedAppReplayClaim"').fetchone() == (1,)

            inference = request("POST", "/v1/chat/completions")
            auth = await user_api_key_auth(inference)
            assert (auth.user_rpm_limit, auth.user_tpm_limit) == (9, 90)
            assert auth.team_metadata == {"guardrails": ["team_guardrail"]}
            assert inference.state.connected_model == "served"
            reservation = auth.budget_reservation
            assert reservation is not None
            try:
                held = reservation["reserved_cost"]
                assert held > 0
                assert ((await counters.read(user_counter("u")))[0]) == pytest.approx(held)
                with psycopg.connect(dsn) as conn:
                    assert conn.execute('SELECT count(*) FROM "LiteLLM_ConnectedAppReplayClaim"').fetchone() == (2,)
                    conn.execute("""INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ('roi_report', '{}')""")
                assert await verify_connected_model_dispatch(inference, router) is router
                if policy_change is None:
                    result = await dispatch_connected_model(
                        inference,
                        {"model": "served", "messages": [{"role": "user", "content": "Hello"}]},
                        "acompletion",
                        router,
                        auth,
                    )
                    assert isinstance(result, litellm.ModelResponse)
                    assert result.id == "chatcmpl-connected"
                    assert tuple(item.target for item in upstream.drain()) == ("/v1/chat/completions",)
                    return
                with psycopg.connect(dsn) as conn:
                    if policy_change == "user":
                        conn.execute("""UPDATE "LiteLLM_UserTable" SET models = ARRAY['other'] WHERE user_id = 'u'""")
                    else:
                        conn.execute("""UPDATE "LiteLLM_TeamTable" SET models = ARRAY['other'] WHERE team_id = 't'""")
                with pytest.raises(ConnectedAdmissionError, match="gateway_policy_unavailable"):
                    await dispatch_connected_model(inference, {"model": "served"}, "acompletion", router, auth)
                assert upstream.drain() == ()
                assert ((await counters.read(user_counter("u")))[0]) == pytest.approx(held)
                with psycopg.connect(dsn) as conn:
                    assert conn.execute('SELECT count(*) FROM "LiteLLM_ConnectedAppReplayClaim"').fetchone() == (2,)
            finally:
                await release_budget_reservation(reservation)
        finally:
            router.retire()
            await db.aclose()


@pytest.mark.asyncio
async def test_sender_bound_code_refresh_and_revocation_on_primary(database: str, repo: ConnectedAppRepository) -> None:
    sender = ec.generate_private_key(ec.SECP256R1())
    assertion_key = ec.generate_private_key(ec.SECP256R1())
    sender_jwk = jwt.algorithms.ECAlgorithm.to_jwk(sender.public_key(), as_dict=True)
    sender_jkt = sha256_b64(json.dumps(sender_jwk, sort_keys=True, separators=(",", ":")).encode())
    issuer = "https://gw.example"
    callback = "https://app.example/callback"
    verifier = "v" * 43
    code = new_secret("llmca_code_")
    async with repo.transaction(issuance=True) as tx:
        await tx.execute_raw('UPDATE "LiteLLM_ConnectedAppClient" SET dpop_jkt = $1', sender_jkt)
        await tx.execute_raw(
            'UPDATE "LiteLLM_ConnectedAppClientKey" SET jwk = $1::text::jsonb',
            jwt.algorithms.ECAlgorithm.to_jwk(assertion_key.public_key()),
        )
        identity = await repo.lock_identity(tx, _CLIENT, "u", "t")
        await tx.execute_raw(
            """INSERT INTO "LiteLLM_ConnectedAppCode"
                   (code_hash, client_id, subject_id, team_incarnation_id, scopes, redirect_uri, issuer, resource,
                    dpop_jkt, pkce_challenge, security_epoch, expires_at, grant_deadline)
               VALUES (decode($1, 'hex'), $2, $3::text::uuid, $4::text::uuid, ARRAY['identity:read'],
                       $5, $6, $6, $7, $8, $9::bigint, now() + interval '60 seconds', now() + interval '1 hour')""",
            credential_digest("llmca_code_", code),
            _CLIENT,
            identity.subject_id,
            identity.team_incarnation_id,
            callback,
            issuer,
            sender_jkt,
            sha256_b64(verifier.encode()),
            identity.security_epoch,
        )

    now = int(datetime.now(timezone.utc).timestamp())

    def proof(method: str, target: str, token: str | None = None) -> str:
        return jwt.encode(
            {
                "htm": method,
                "htu": target,
                "iat": now,
                "jti": str(uuid4()),
                **({"ath": sha256_b64(token.encode())} if token else {}),
            },
            sender,
            algorithm="ES256",
            headers={"typ": "dpop+jwt", "jwk": sender_jwk},
        )

    endpoint = issuer + "/token"
    assertion = jwt.encode(
        {"iss": _CLIENT, "sub": _CLIENT, "aud": issuer, "iat": now, "exp": now + 60, "jti": str(uuid4())},
        assertion_key,
        algorithm="ES256",
    )
    async with repo.transaction(issuance=True) as tx:
        client = await authenticate_client(
            tx, client_id=_CLIENT, assertion=assertion, dpop=proof("POST", endpoint), issuer=issuer, endpoint=endpoint
        )
        token = await exchange_code(
            tx, client=client, code=code, redirect_uri=callback, resource=issuer, verifier=verifier, issuer=issuer
        )
    with pytest.raises(InvalidGrant, match="code is unavailable"):
        async with repo.transaction(issuance=True) as tx:
            await exchange_code(
                tx, client=client, code=code, redirect_uri=callback, resource=issuer, verifier=verifier, issuer=issuer
            )
    async with repo.transaction(issuance=True) as tx:
        renewed = await refresh_grant(
            tx, client=client, refresh_token=str(token["refresh_token"]), resource=issuer, issuer=issuer
        )
    assert (renewed["refresh_token"], renewed["grant_expires_at"]) == (
        token["refresh_token"],
        token["grant_expires_at"],
    )
    access_token = str(renewed["access_token"])
    uri = issuer + "/connected_apps/me"
    async with repo.transaction(issuance=True) as tx:
        record = await read_access_identity(
            tx, access_token=access_token, dpop=proof("GET", uri, access_token), method="GET", uri=uri
        )
    assert (record["subject_id"], record["team_incarnation_id"]) == (identity.subject_id, identity.team_incarnation_id)
    stamp = {
        "gateway_id": str(record["gateway_id"]),
        "authorization_revision": int(str(record["authorization_revision"])),
        "validated_at": str(record["validated_at"]),
        "admission_expires_at": str(record["admission_expires_at"]),
    }
    async with repo.transaction() as tx:
        await check_access_revision(tx, **stamp)
    with psycopg.connect(database) as conn:
        conn.execute('UPDATE "LiteLLM_TeamTable" SET blocked = true')
    with pytest.raises(InvalidGrant, match="Access grant is unavailable"):
        async with repo.transaction() as tx:
            await read_access_identity(
                tx, access_token=access_token, dpop=proof("GET", uri, access_token), method="GET", uri=uri
            )
    with psycopg.connect(database) as conn:
        conn.execute('UPDATE "LiteLLM_TeamTable" SET blocked = false')
    stale = datetime.fromisoformat(stamp["validated_at"]) - timedelta(seconds=31)
    with pytest.raises(ConnectedAppPolicyUnavailable, match="decision is stale"):
        async with repo.transaction() as tx:
            await check_access_revision(tx, **{**stamp, "validated_at": stale.isoformat()})
    async with repo.transaction() as tx:
        await revoke_grant(tx, _CLIENT, str(token["refresh_token"]))
    with pytest.raises(ConnectedAppPolicyUnavailable, match="decision is stale"):
        async with repo.transaction() as tx:
            await check_access_revision(tx, **stamp)
    with pytest.raises(InvalidGrant, match="Access grant is unavailable"):
        async with repo.transaction() as tx:
            await read_access_identity(
                tx, access_token=access_token, dpop=proof("GET", uri, access_token), method="GET", uri=uri
            )


@pytest_asyncio.fixture(loop_scope="function")
async def repo(database: str) -> AsyncIterator[ConnectedAppRepository]:
    from prisma import Prisma

    db = Prisma(datasource={"url": database})
    await db.connect()
    try:
        repository = ConnectedAppRepository(cast(PrismaClient, Writer(db)))
        assert await repository.register(
            client_id=_CLIENT,
            installation_id=str(uuid4()),
            redirect_uri="https://app.example/callback",
            scopes=["identity:read"],
            team_ids=None,
            allow_personal=False,
            client_auth=PublicKey("assertion", "{}"),
            dpop=PublicKey("dpop", "{}"),
            actor_id="admin",
        )
        yield repository
    finally:
        await db.disconnect()


async def _issue(
    repo: ConnectedAppRepository,
    label: str,
    acquired: asyncio.Event | None = None,
    proceed: asyncio.Event | None = None,
) -> tuple[str, str | None]:
    async with repo.transaction(issuance=True) as tx:
        identity = await repo.lock_identity(tx, _CLIENT, "u", "t")
        if acquired is not None and proceed is not None:
            acquired.set()
            await proceed.wait()
        await tx.execute_raw(
            """INSERT INTO "LiteLLM_ConnectedAppCode"
                 (code_hash, client_id, subject_id, team_incarnation_id, scopes, redirect_uri, issuer, resource,
                  dpop_jkt, pkce_challenge, security_epoch, expires_at)
               VALUES (decode($1, 'hex'), $2, $3::text::uuid, $4::text::uuid, ARRAY['identity:read'], 'https://app.example/callback',
                       'https://gw.example', 'https://gw.example', 'dpop', 'challenge', $5::bigint, now() + interval '1 minute')""",
            sha256(("code:" + label).encode()).hexdigest(),
            _CLIENT,
            identity.subject_id,
            identity.team_incarnation_id,
            identity.security_epoch,
        )
        await tx.execute_raw(
            """INSERT INTO "LiteLLM_ConnectedAppGrant"
                 (grant_id, refresh_hash, client_id, subject_id, team_incarnation_id, scopes, issuer, resource,
                  dpop_jkt, security_epoch, expires_at, idle_expires_at)
               VALUES ($1::text::uuid, decode($2, 'hex'), $3, $4::text::uuid, $5::text::uuid, ARRAY['identity:read'],
                       'https://gw.example', 'https://gw.example', 'dpop', $6::bigint,
                       now() + interval '1 hour', now() + interval '1 hour')""",
            str(uuid4()),
            sha256(("refresh:" + label).encode()).hexdigest(),
            _CLIENT,
            identity.subject_id,
            identity.team_incarnation_id,
            identity.security_epoch,
        )
        return identity.subject_id, identity.team_incarnation_id


def _revocation(conn: psycopg.Connection[tuple[object, ...]]) -> tuple[object, ...] | None:
    return conn.execute(
        """SELECT (SELECT count(*) FROM "LiteLLM_ConnectedAppCode" WHERE invalidated_at IS NOT NULL),
                  (SELECT count(*) FROM "LiteLLM_ConnectedAppGrant" WHERE revoked_at IS NOT NULL),
                  (SELECT authorization_revision FROM "LiteLLM_ConnectedAppGateway")"""
    ).fetchone()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "remove,restore",
    [
        pytest.param(
            "UPDATE \"LiteLLM_UserTable\" SET teams = ARRAY[]::text[] WHERE user_id IN ('u', 'another')",
            "UPDATE \"LiteLLM_UserTable\" SET teams = ARRAY['t']",
            id="user-array-only",
        ),
        pytest.param(
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles = '[{"user_email":"u@example.com","role":"user"}]' """,
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles = '[{"user_id":"u","role":"user"}]' """,
            id="stable-id-roster-loss",
        ),
        pytest.param(
            "DELETE FROM \"LiteLLM_TeamMembership\" WHERE user_id = 'u'",
            "INSERT INTO \"LiteLLM_TeamMembership\" VALUES ('u', 't', NULL, 0)",
            id="optional-row-delete",
        ),
        pytest.param(
            "UPDATE \"LiteLLM_TeamMembership\" SET team_id = 'other'",
            "UPDATE \"LiteLLM_TeamMembership\" SET team_id = 't'",
            id="optional-row-key-change",
        ),
        pytest.param(
            """UPDATE "LiteLLM_UserTable" SET metadata = '{"scim_active": false}' """,
            """UPDATE "LiteLLM_UserTable" SET metadata = '{}' """,
            id="scim-disable",
        ),
    ],
)
async def test_membership_removal_is_atomic_and_rejoin_never_revives(
    database: str, repo: ConnectedAppRepository, remove: str, restore: str
) -> None:
    await _issue(repo, "without-optional-row")
    with psycopg.connect(database) as conn:
        conn.execute("INSERT INTO \"LiteLLM_TeamMembership\" VALUES ('u', 't', NULL, 0)")
        conn.commit()
        assert _revocation(conn) == (0, 0, 1)
        conn.execute(remove)
        assert _revocation(conn) == (1, 1, 2)
        conn.rollback()
        assert _revocation(conn) == (0, 0, 1)
        conn.execute(remove)
        conn.commit()
        conn.execute(restore)
    await _issue(repo, "issued-after-restore")
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_user", [True, False], ids=["user", "team"])
async def test_identity_deletion_cascades_and_new_incarnation_is_distinct(
    database: str, repo: ConnectedAppRepository, delete_user: bool
) -> None:
    prior = await _issue(repo, "before-deletion")
    with psycopg.connect(database) as conn:
        if delete_user:
            conn.execute("DELETE FROM \"LiteLLM_UserTable\" WHERE user_id = 'u'")
            conn.execute("INSERT INTO \"LiteLLM_UserTable\" VALUES ('u', ARRAY['t'], '{}', 0)")
        else:
            conn.execute("DELETE FROM \"LiteLLM_TeamTable\" WHERE team_id = 't'")
            conn.execute("""INSERT INTO "LiteLLM_TeamTable" VALUES ('t', '[{"user_id":"u","role":"user"}]', 0)""")
        assert conn.execute(
            """SELECT (SELECT count(*) FROM "LiteLLM_ConnectedAppCode"),
                      (SELECT count(*) FROM "LiteLLM_ConnectedAppGrant")"""
        ).fetchone() == (0, 0)
        tombstone = conn.execute(
            """SELECT action, subject_id::text, team_incarnation_id::text FROM "LiteLLM_ConnectedAppAudit"
               WHERE action IN ('subject_deleted', 'team_deleted')"""
        ).fetchone()
        assert tombstone == (("subject_deleted", prior[0], None) if delete_user else ("team_deleted", None, prior[1]))
    current = await _issue(repo, "after-deletion")
    assert current != prior
    assert current[1 if delete_user else 0] == prior[1 if delete_user else 0]


@pytest.mark.asyncio
async def test_spend_and_roster_reorder_do_not_change_revision(database: str, repo: ConnectedAppRepository) -> None:
    with psycopg.connect(database) as conn:
        conn.execute(
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles =
               '[{"user_id":"u","role":"user"},{"user_id":"v","role":"user"}]' """
        )
        conn.execute("INSERT INTO \"LiteLLM_TeamMembership\" VALUES ('u', 't', NULL, 0)")
        conn.commit()
        conn.execute('UPDATE "LiteLLM_UserTable" SET spend = 5')
        conn.execute('UPDATE "LiteLLM_TeamTable" SET spend = 5')
        conn.execute('UPDATE "LiteLLM_TeamMembership" SET spend = 5')
        conn.execute(
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles =
               '[{"user_id":"v","role":"user"},{"user_id":"u","role":"user"}]' """
        )
        assert _revocation(conn) == (0, 0, 2)


@pytest.mark.asyncio
async def test_removal_waits_for_issuance_and_revokes_its_code_and_grant(
    database: str, repo: ConnectedAppRepository
) -> None:
    acquired, proceed = asyncio.Event(), asyncio.Event()
    async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
        tasks.create_task(_issue(repo, "racing", acquired, proceed))
        await acquired.wait()
        async with await psycopg.AsyncConnection.connect(database) as conn:
            remove = tasks.create_task(conn.execute('UPDATE "LiteLLM_UserTable" SET teams = ARRAY[]::text[]'))
            async with await psycopg.AsyncConnection.connect(database) as observer:
                while True:
                    status = await observer.execute(
                        "SELECT cardinality(pg_blocking_pids(%s))", (conn.info.backend_pid,)
                    )
                    if await status.fetchone() == (1,):
                        break
            proceed.set()
            await remove
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 1)
    with pytest.raises(ConnectedAppMembershipDenied):
        await _issue(repo, "after-removal")


@pytest.mark.asyncio
async def test_replay_is_logged_unique_namespaced_and_pruned(database: str, repo: ConnectedAppRepository) -> None:
    with psycopg.connect(database) as conn:
        row = conn.execute('SELECT instance_id::text FROM "LiteLLM_ConnectedAppGateway"').fetchone()
        assert row is not None
        gateway = str(row[0])
        assert conn.execute(
            """SELECT relpersistence FROM pg_class WHERE oid = '"LiteLLM_ConnectedAppReplayClaim"'::regclass"""
        ).fetchone() == ("p",)
    expires = datetime.now(timezone.utc) + timedelta(seconds=90)
    digest = sha256(b"test jti").digest()
    claims = await asyncio.gather(
        repo.claim_replay(gateway, "dpop", "key", digest, expires),
        repo.claim_replay(gateway, "dpop", "key", digest, expires),
    )
    assert sorted(claims) == [False, True]
    assert await repo.claim_replay(gateway, "client_assertion", "key", digest, expires)
    assert await repo.claim_replay(gateway, "dpop", "other", digest, expires)
    assert not await repo.claim_replay(gateway, "dpop", "expired", digest, expires - timedelta(minutes=5))
    with psycopg.connect(database) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute("UPDATE \"LiteLLM_ConnectedAppReplayClaim\" SET jti_digest = decode('ff', 'hex')")
        conn.rollback()
        conn.execute('UPDATE "LiteLLM_ConnectedAppReplayClaim" SET expires_at = now()')
    assert await repo.prune_replay(2) == 2
    assert await repo.prune_replay(2) == 1


@pytest.mark.asyncio
async def test_key_overlap_dpop_replacement_and_disable(database: str, repo: ConnectedAppRepository) -> None:
    await _issue(repo, "first-key")
    assert await repo.revise_key(_CLIENT, "client_auth", PublicKey("second", "{}"), "admin") == "ok"
    assert await repo.revise_key(_CLIENT, "client_auth", PublicKey("third", "{}"), "admin") == "conflict"
    assert await repo.revise_key(_CLIENT, "dpop", PublicKey("assertion", "{}"), "admin") == "conflict"
    assert await repo.revise_key(_CLIENT, "dpop", PublicKey("new-proof", "{}"), "admin") == "ok"
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 2)
        assert conn.execute(
            """SELECT jkt, retires_at IS NULL FROM "LiteLLM_ConnectedAppClientKey" ORDER BY jkt"""
        ).fetchall() == [("assertion", False), ("second", True)]
    await repo.disable(_CLIENT, "admin")
    await repo.disable(_CLIENT, "admin")
    assert await repo.revise_key(_CLIENT, "dpop", PublicKey("another", "{}"), "admin") == "not_found"
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 3)
        assert conn.execute('SELECT action FROM "LiteLLM_ConnectedAppAudit" ORDER BY event_id').fetchall() == [
            ("client_registered",),
            ("client_auth_key_replaced",),
            ("dpop_key_replaced",),
            ("client_disabled",),
        ]
