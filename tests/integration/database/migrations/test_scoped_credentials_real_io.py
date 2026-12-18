import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Final
from unittest.mock import Mock

import httpx
import psycopg
import pytest
import pytest_asyncio
from fastapi import FastAPI
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from opensandbox.resolver_auth import CredentialVaultCallerAuth

from litellm.models.credentials import CredentialItem
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_if_encrypted_with, encrypt_value_helper
from litellm.proxy.credential_endpoints import exchange, scoped
from litellm.proxy.db.master_key_migration import reencrypt_scoped_credentials, reencrypt_stored_values
from litellm.proxy.deps.database import get_database
from litellm.proxy.utils import PrismaClient
from litellm.repositories.credentials_repository import CredentialScope, CredentialsRepository
from litellm.repositories.database import Database
from tests.integration._support.prisma_clients import connected_proxy_prisma

SCHEMA: Final = Path(__file__).resolve().parents[4] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"


@pytest.fixture(autouse=True)
def migrated_credentials(unseeded_database: None) -> None:
    deploy: Final = (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(SCHEMA))
    run_prisma(deploy, env=os.environ, timeout=prisma_migrate_deploy_timeout())
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute(
            """INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES ('north', 'admin', 'admin');
               INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, created_by,
                   updated_by) VALUES ('north', 'North', 'north', 'admin', 'admin');
               INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id) VALUES ('red', 'north'), ('green', 'north');
               INSERT INTO "LiteLLM_UserTable" (user_id, teams)
               VALUES ('alice', '{red}'), ('bob', '{red}'), ('carol', '{green}')"""
        )
        connection.execute(
            """INSERT INTO "LiteLLM_CredentialsTable"
                   (credential_id, credential_name, credential_values, credential_info, created_by, updated_by)
               VALUES ('global-1', 'openai-prod', '{"api_key": "enc"}', '{"custom_llm_provider": "openai"}',
                       'admin', 'admin')"""
        )


_ADMIN: Final = CredentialScope("alice", "red", "red", "north")
_MEMBER: Final = CredentialScope("bob", "red")
_PUBLISHER: Final = CredentialScope("alice", "red", "red", "north", "north")
_COLLEAGUE: Final = CredentialScope("carol", "green", None, "north")
_ORDERS: Final = {"id": "orders", "host": "staging.example.com", "path": "/orders/{id}"}


@pytest_asyncio.fixture(loop_scope="function")
async def client_db() -> AsyncIterator[PrismaClient]:
    async with connected_proxy_prisma() as db:
        yield db


async def save(
    store: CredentialsRepository, *, session: str | None = None, value: str = "encrypted", **owner: str
) -> str:
    return await store.create_scoped(
        "alice", name="Orders", target="orders", policy="v1", encrypted=value, session=session, **owner
    )


async def test_grant_and_resolve_use_the_same_owner_and_target(
    client_db: PrismaClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "unit-test-salt")
    monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([_ORDERS]))
    app: Final = FastAPI()
    app.include_router(exchange.router)
    verifier: Final = Mock(spec=CredentialVaultCallerAuth)
    verifier.verify_caller.return_value = "box"
    app.dependency_overrides[exchange.configured_verifier] = lambda: verifier
    app.dependency_overrides[get_database] = lambda: Database(prisma=client_db, native=None)
    app.dependency_overrides[scoped.member] = lambda: _MEMBER
    root: Final = "/scoped-credentials"
    request: Final = {"name": "Orders", "target": "orders", "value": "original"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        box: Final = f"{root}/sandboxes/box"
        temporary: Final = (await http.post(root, json={**request, "session_id": "s1"})).json()["id"]
        session_grant: Final = {"credentials": [{"id": temporary, "resource": "42"}]}
        assert (await http.put(box, json={**session_grant, "session_id": "s2"})).json()["rules"] == []
        assert (await http.put(box, json={**session_grant, "session_id": "s1"})).json()["rules"][0]["id"] == temporary
        assert (await http.put(box, json={"credentials": []})).json()["rules"] == []
        assert (await http.delete(f"{root}/{temporary}")).status_code == 200
        assert (await http.post(root, json={**request, "team_id": "red"})).status_code == 403
        assert (await http.post(root, json={**request, "team_id": ""})).status_code == 422
        app.dependency_overrides[scoped.member] = lambda: _ADMIN
        for fields in ({"team_id": "blue"}, {"team_id": "red", "session_id": "s1"}):
            assert (await http.post(root, json={**request, **fields})).status_code == 403
        saved: Final = (await http.post(root, json={**request, "team_id": "red"})).json()["id"]
        path: Final = f"{root}/{saved}"
        assert (await http.get(root)).json()["credentials"][0]["manage"] is True
        app.dependency_overrides[scoped.member] = lambda: _MEMBER
        listed: Final = {"id": saved, "target": "orders", "name": "Orders", "manage": False, "expires": None}
        assert (await http.get(root)).json()["credentials"] == [{**listed, "team_id": "red", "organization_id": None}]
        assert (await http.delete(path)).status_code == 404
        assert (await http.patch(path, json={"value": "other"})).status_code == 404
        grant: Final = {"credentials": [{"id": saved, "resource": "42"}]}
        assert (await http.put(f"{root}/sandboxes/Box%0Aforged", json=grant)).status_code == 422
        assert (await http.put(box, json=grant)).json()["rules"] == [
            {"id": saved, "host": _ORDERS["host"], "method": "GET", "path": "/orders/42"}
        ]
        app.dependency_overrides[scoped.member] = lambda: _ADMIN
        assert (await http.put(box, json=grant)).json()["rules"] == []
        assert (await http.patch(path, json={"value": "two\nlines"})).status_code == 400
        assert (await http.patch(path, json={"value": "rotated"})).status_code == 200
        host: Final = _ORDERS["host"]
        outbound: Final = {"method": "GET", "host": host, "path": "/orders/42", "headers": {}}
        document: Final = {
            "credential": f"cred-{saved}",
            "subject": "box",
            "request": outbound,
            "destination": {"scheme": "https", "authority": host, "sni": host},
        }
        for headers in (
            {},
            {"Authorization": "Bearer litellm-placeholder"},
            {"Authorization": "Bearer moyai-placeholder"},
        ):
            response = await http.post("/resolve", json={**document, "request": {**outbound, "headers": headers}})
            assert response.json() == {"headers": {"Authorization": "Bearer rotated"}}
            assert response.headers["cache-control"] == "no-store"
        wrong: Final = {**document, "request": {**outbound, "path": "/orders/43"}}
        assert (await http.post("/resolve", json=wrong)).status_code == 403
        monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([{**_ORDERS, "header": "X-API-Key"}]))
        assert (await http.post("/resolve", json=document)).status_code == 403
        assert (await http.get(root)).json()["credentials"] == []
        assert (await http.delete(path)).status_code == 200
        monkeypatch.setenv("LITELLM_CREDENTIAL_TARGETS", json.dumps([_ORDERS]))
        everyone: Final = {**request, "organization_id": "north"}
        assert (await http.post(root, json=everyone)).status_code == 403
        app.dependency_overrides[scoped.member] = lambda: _PUBLISHER
        for fields in ({"organization_id": "south"}, {"session_id": "s1"}, {"team_id": "red"}):
            assert (await http.post(root, json={**everyone, **fields})).status_code == 403
        published: Final = (await http.post(root, json=everyone)).json()["id"]
        assert (await http.get(root)).json()["organizations"] == ["north"]
        app.dependency_overrides[scoped.member] = lambda: _COLLEAGUE
        colleague: Final = (await http.get(root)).json()
        everyones: Final = [{**listed, "id": published, "team_id": None, "organization_id": "north"}]
        assert (colleague["organizations"], colleague["credentials"]) == ([], everyones)


async def test_organization_credential_reaches_every_team_in_the_organization_until_the_user_leaves(
    client_db: PrismaClient,
) -> None:
    store: Final = CredentialsRepository(client_db)
    db: Final = client_db.writer_db
    published: Final = await save(store, organization="north")
    assert await store.eligible(CredentialScope("carol", "green", "green", "south", "south"), None) == ()
    assert [row.manage for row in await store.eligible(_PUBLISHER, None)] == [True]
    assert not await store.rotate_scoped(_ADMIN, published, "other")
    assert await store.rotate_scoped(_PUBLISHER, published, "rotated")
    assert await store.grant("box", "carol", {published: None}) == (published,)
    used: Final = await store.granted("box", published)
    assert used and (used.grantee, used.encrypted) == ("carol", "rotated")
    await db.execute_raw("""UPDATE "LiteLLM_TeamTable" SET blocked = true WHERE team_id = 'green'""")
    assert await store.granted("box", published) is None
    await db.execute_raw(
        """UPDATE "LiteLLM_TeamTable" SET blocked = false, organization_id = NULL WHERE team_id = 'green'"""
    )
    assert await store.granted("box", published) is None
    await db.execute_raw("""UPDATE "LiteLLM_UserTable" SET teams = '{red}' WHERE user_id = 'carol'""")
    assert await store.granted("box", published)
    await db.execute_raw('DELETE FROM "LiteLLM_OrganizationTable"')
    assert await store.eligible(_PUBLISHER, None) == ()


async def test_shared_credential_grants_survive_concurrent_writes_revocation_and_expiry(
    client_db: PrismaClient,
) -> None:
    store: Final = CredentialsRepository(client_db)
    db: Final = client_db.writer_db
    shared: Final = await save(store, team="red")
    assert [row.id for row in await store.eligible(_ADMIN, None)] == [shared]
    assert await store.eligible(CredentialScope("alice", "blue"), None) == ()
    await asyncio.gather(
        store.grant("first", "alice", {shared: "41"}),
        store.grant("second", "bob", {shared: "42"}),
        store.grant("third", "bob", {shared: "43"}),
    )
    assert await store.grant("first", "bob", {shared: "99"}) == ()
    first: Final = await store.granted("first", shared)
    assert first and (first.grantee, first.resource) == ("alice", "41")
    assert await store.granted("second", shared)
    await store.grant("first", "alice", {})
    assert await store.granted("first", shared) is None
    assert await store.grant("first", "bob", {shared: "99"}) == ()
    assert await store.grant("first", "alice", {shared: "41"}) == (shared,)
    assert await store.granted("first", shared)
    await store.grant("first", "alice", {})
    await db.execute_raw(
        """UPDATE "LiteLLM_CredentialsTable"
           SET sandbox_grants = jsonb_set(
               jsonb_set(sandbox_grants, '{first,expires_at}', to_jsonb(now() - interval '1 hour')),
               '{second,expires_at}', to_jsonb(now() - interval '1 hour'))
           WHERE credential_id = $1""",
        shared,
    )
    assert await store.granted("second", shared) is None
    assert await store.grant("first", "bob", {shared: "99"}) == (shared,)
    await store.expire_scoped()
    third: Final = await store.granted("third", shared)
    assert third and (third.grantee, third.resource) == ("bob", "43")
    assert await store.grant("second", "alice", {shared: "44"}) == (shared,)
    renewed: Final = await store.granted("second", shared)
    assert renewed and renewed.grantee == "alice"
    await db.execute_raw("""UPDATE "LiteLLM_UserTable" SET teams = '{}' WHERE user_id = 'alice'""")
    assert await store.granted("second", shared) is None
    await db.execute_raw("""UPDATE "LiteLLM_UserTable" SET teams = '{red}', metadata = '{"scim_active":false}'""")
    assert await store.granted("second", shared) is None
    await db.execute_raw("""UPDATE "LiteLLM_UserTable" SET metadata = '{}'""")
    assert await store.granted("second", shared)
    await db.execute_raw('UPDATE "LiteLLM_TeamTable" SET blocked = true')
    assert await store.granted("second", shared) is None
    await db.execute_raw('DELETE FROM "LiteLLM_TeamTable"')
    assert await store.eligible(_ADMIN, None) == ()


async def test_expired_session_credential_cannot_be_renewed_or_rotated_before_cleanup(client_db: PrismaClient) -> None:
    store: Final = CredentialsRepository(client_db)
    db: Final = client_db.writer_db
    once: Final = await save(store, session="chat")
    assert await store.eligible(_MEMBER, "chat") == ()
    assert await store.eligible(_ADMIN, "other") == ()
    assert await store.rotate_scoped(_ADMIN, once, "replacement")
    assert not await store.rotate_scoped(_MEMBER, once, "other")
    assert not await store.delete_scoped(_MEMBER, once)
    assert await store.grant("box", "alice", {once: None}) == (once,)
    await db.execute_raw(
        """UPDATE "LiteLLM_CredentialsTable" SET expires_at = now() + interval '1 hour',
            sandbox_grants = jsonb_set(sandbox_grants, '{box,expires_at}', to_jsonb(now() + interval '1 hour'))
            WHERE credential_id = $1""",
        once,
    )
    assert await store.grant("box", "alice", {once: None}) == (once,)
    assert await db.query_raw(
        """SELECT credential_id FROM "LiteLLM_CredentialsTable" WHERE credential_id = $1
           AND expires_at > now() + interval '23 hours'
           AND (sandbox_grants #>> '{box,expires_at}')::timestamptz(3) = expires_at""",
        once,
    )
    await db.execute_raw(
        """UPDATE "LiteLLM_CredentialsTable" SET expires_at = now() - interval '1 hour' WHERE credential_id = $1""",
        once,
    )
    assert await store.granted("box", once) is None
    assert await store.eligible(_ADMIN, "chat") == ()
    assert await store.grant("box", "alice", {once: None}) == ()
    assert not await store.rotate_scoped(_ADMIN, once, "new")
    await store.expire_scoped()
    assert not await store.delete_scoped(_ADMIN, once)


async def test_scoped_credentials_are_isolated_from_global_reads_and_writes(client_db: PrismaClient) -> None:
    store: Final = CredentialsRepository(client_db)
    db: Final = client_db.writer_db
    mine: Final = await save(store)
    team: Final = await save(store, team="red")
    organization: Final = await save(store, organization="north")
    assert [row.credential_name for row in await store.find_all()] == ["openai-prod"]
    assert await store.find_by_name(f"scoped/{organization}") is None
    assert await store.find_by_name(f"scoped/{mine}") is None
    assert await store.update_by_name(f"scoped/{mine}", {"display_name": "changed"}) is None
    assert await store.delete_by_name(f"scoped/{team}") is None
    assert {row.name for row in await store.eligible(_ADMIN, None)} == {"Orders"}
    assert await store.update_by_name("openai-prod", {"display_name": "new"})
    assert await store.delete_by_name("openai-prod")
    await db.execute_raw('DELETE FROM "LiteLLM_UserTable"')
    assert {row.id for row in await store.eligible(_ADMIN, None)} == {team, organization}


async def test_global_reencryption_preserves_a_concurrent_rotation(client_db: PrismaClient) -> None:
    store: Final = CredentialsRepository(client_db)
    snapshot: Final = (await store.find_all())[0]
    encrypted: Final = CredentialItem(
        credential_name=snapshot.credential_name, credential_info={}, credential_values={"api_key": "reencrypted"}
    )
    assert await store.reencrypt_if_unchanged(snapshot, encrypted, "admin")
    assert not await store.reencrypt_if_unchanged(
        snapshot, encrypted.model_copy(update={"credential_values": {"api_key": "stale"}}), "admin"
    )
    rotated: Final = await store.find_by_name(snapshot.credential_name)
    assert rotated and rotated.credential_values == {"api_key": "reencrypted"}


async def test_scoped_token_survives_key_migrations_outside_the_legacy_registry_projection(
    client_db: PrismaClient,
) -> None:
    store: Final = CredentialsRepository(client_db)
    db: Final = client_db.writer_db
    encrypted: Final = encrypt_value_helper("original", "first-key")
    shared: Final = await save(store, team="red", value=encrypted)
    await store.grant("first", "alice", {shared: "41"})
    await store.grant("second", "bob", {shared: "42"})
    await store.grant("first", "alice", {})
    await reencrypt_scoped_credentials(db, from_key="first-key", to_key="next-key")
    assert await store.granted("first", shared) is None
    active: Final = await store.granted("second", shared)
    assert active and active.resource == "42" and decrypt_if_encrypted_with(active.encrypted, "next-key") == "original"
    assert await reencrypt_stored_values(db, from_key="next-key", to_key="last-key", require_unchanged=True) == 1
    rotated: Final = await store.granted("second", shared)
    assert rotated and decrypt_if_encrypted_with(rotated.encrypted, "last-key") == "original"
    assert await db.query_raw(
        """SELECT credential_values FROM "LiteLLM_CredentialsTable" WHERE credential_id = $1""", shared
    ) == [{"credential_values": {}}]
    assert await store.delete_scoped(_ADMIN, shared)
    assert await store.granted("second", shared) is None


def test_database_rejects_mixed_ownership_and_legacy_visible_values() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as db:
        owners: Final = ("user_id = 'alice', team_id = 'red'", "user_id = 'alice'", "organization_id = 'north'")
        scoped_row: Final = "organization_id = 'north', credential_b64 = 'encrypted', credential_values = '{}'"
        two_owners: Final = f"""{scoped_row}, team_id = 'red', credential_info = '{{"kind": "exchange"}}'"""
        expiring: Final = (
            f"""{scoped_row}, expires_at = now(), credential_info = '{{"kind": "exchange", "session_id": "s"}}'"""
        )
        for invalid in (*owners, "credential_b64 = 'encrypted'", two_owners, expiring):
            with pytest.raises(psycopg.errors.CheckViolation):
                db.execute(f'UPDATE "LiteLLM_CredentialsTable" SET {invalid}')
