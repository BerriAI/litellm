import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Final

import psycopg
import pytest
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.models.credentials import CredentialItem
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_if_encrypted_with, encrypt_value_helper
from litellm.proxy.db.master_key_migration import reencrypt_scoped_credentials, reencrypt_stored_values
from litellm.repositories.credentials_repository import CredentialsRepository
from litellm.repositories.scoped_credentials_repository import ScopedCredentialsRepository
from tests.integration._support.prisma_clients import connected_prisma

SCHEMA: Final = Path(__file__).resolve().parents[4] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"


@pytest.fixture(autouse=True)
def migrated_credentials(unseeded_database: None) -> None:
    deploy: Final = (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(SCHEMA))
    run_prisma(deploy, env=os.environ, timeout=prisma_migrate_deploy_timeout())
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute("INSERT INTO \"LiteLLM_TeamTable\" (team_id) VALUES ('red')")
        connection.execute(
            """INSERT INTO "LiteLLM_UserTable" (user_id, teams) VALUES ('alice', '{red}'), ('bob', '{red}')"""
        )
        connection.execute(
            """INSERT INTO "LiteLLM_CredentialsTable"
                   (credential_id, credential_name, credential_values, credential_info, created_by, updated_by)
               VALUES ('global-1', 'openai-prod', '{"api_key": "enc"}', '{"custom_llm_provider": "openai"}',
                       'admin', 'admin')"""
        )


async def test_shared_credential_grants_survive_concurrent_writes_revocation_and_expiry() -> None:
    async with connected_prisma() as db:
        store: Final = ScopedCredentialsRepository(db)
        await store.create(
            credential_id="shared",
            name="Orders",
            target="orders",
            policy="v1",
            encrypted="encrypted",
            user="alice",
            team="red",
            session=None,
        )
        assert [row.id for row in await store.eligible("alice", "red", None)] == ["shared"]
        assert await store.eligible("alice", "blue", None) == ()
        await asyncio.gather(
            store.grant("first", "alice", {"shared": "41"}),
            store.grant("second", "bob", {"shared": "42"}),
            store.grant("third", "bob", {"shared": "43"}),
        )
        assert await store.grant("first", "bob", {"shared": "99"}) == ()
        first: Final = await store.granted("first", "shared")
        assert first and (first.grantee, first.resource) == ("alice", "41")
        assert await store.granted("second", "shared")
        await store.grant("first", "alice", {})
        assert await store.granted("first", "shared") is None
        await db.execute_raw(
            """UPDATE "LiteLLM_CredentialsTable"
               SET sandbox_grants = jsonb_set(sandbox_grants, '{second,expires_at}', to_jsonb(now() - interval '1 hour'))
               WHERE credential_id = 'shared'"""
        )
        assert await store.granted("second", "shared") is None
        await store.expire()
        third: Final = await store.granted("third", "shared")
        assert third and (third.grantee, third.resource) == ("bob", "43")
        assert await store.grant("second", "alice", {"shared": "44"}) == ("shared",)
        renewed: Final = await store.granted("second", "shared")
        assert renewed and renewed.grantee == "alice"
        await db.execute_raw("""UPDATE "LiteLLM_UserTable" SET teams = '{}' WHERE user_id = 'alice'""")
        assert await store.granted("second", "shared") is None
        await db.execute_raw("""UPDATE "LiteLLM_UserTable" SET teams = '{red}', metadata = '{"scim_active":false}'""")
        assert await store.granted("second", "shared") is None
        await db.execute_raw("""UPDATE "LiteLLM_UserTable" SET metadata = '{}'""")
        assert await store.granted("second", "shared")
        await db.execute_raw('UPDATE "LiteLLM_TeamTable" SET blocked = true')
        assert await store.granted("second", "shared") is None
        await db.execute_raw('DELETE FROM "LiteLLM_TeamTable"')
        assert await store.eligible("alice", "red", None) == ()


async def test_expired_session_credential_cannot_be_renewed_or_rotated_before_cleanup() -> None:
    async with connected_prisma() as db:
        store: Final = ScopedCredentialsRepository(db)
        await store.create(
            credential_id="once",
            name="Orders",
            target="orders",
            policy="v1",
            encrypted="encrypted",
            user="alice",
            team=None,
            session="chat",
        )
        assert await store.eligible("bob", "red", "chat") == ()
        assert await store.eligible("alice", "red", "other") == ()
        assert not await store.rotate("once", "bob", "red", "other")
        assert not await store.delete("once", "bob", "red")
        assert await store.grant("box", "alice", {"once": None}) == ("once",)
        await db.execute_raw(
            """UPDATE "LiteLLM_CredentialsTable" SET expires_at = now() + interval '1 hour',
                sandbox_grants = jsonb_set(sandbox_grants, '{box,expires_at}', to_jsonb(now() + interval '1 hour'))
                WHERE credential_id = 'once'"""
        )
        assert await store.grant("box", "alice", {"once": None}) == ("once",)
        assert await db.query_raw(
            """SELECT credential_id FROM "LiteLLM_CredentialsTable" WHERE credential_id = 'once'
               AND expires_at > now() + interval '23 hours'
               AND (sandbox_grants #>> '{box,expires_at}')::timestamptz(3) = expires_at"""
        )
        await db.execute_raw(
            """UPDATE "LiteLLM_CredentialsTable" SET expires_at = now() - interval '1 hour' WHERE credential_id = 'once' """
        )
        assert await store.granted("box", "once") is None
        assert await store.eligible("alice", None, "chat") == ()
        assert await store.grant("box", "alice", {"once": None}) == ()
        assert not await store.rotate("once", "alice", None, "new")
        await store.expire()
        assert not await store.delete("once", "alice", None)


async def test_scoped_credentials_are_isolated_from_global_reads_and_writes() -> None:
    async with connected_prisma() as db:
        store: Final = ScopedCredentialsRepository(db)
        global_store: Final = CredentialsRepository(SimpleNamespace(db=db))
        await store.create(
            credential_id="mine",
            name="Orders",
            target="orders",
            policy="v1",
            encrypted="encrypted",
            user="alice",
            team=None,
            session=None,
        )
        await store.create(
            credential_id="team",
            name="Orders",
            target="orders",
            policy="v1",
            encrypted="shared",
            user="alice",
            team="red",
            session=None,
        )
        assert [row.credential_name for row in await global_store.find_all()] == ["openai-prod"]
        assert await global_store.find_by_name("scoped/mine") is None
        assert await global_store.update_by_name("scoped/mine", {"display_name": "changed"}) is None
        assert await global_store.delete_by_name("scoped/team") is None
        assert {row.name for row in await store.eligible("alice", "red", None)} == {"Orders"}
        assert await global_store.update_by_name("openai-prod", {"display_name": "new"})
        assert await global_store.delete_by_name("openai-prod")
        await db.execute_raw('DELETE FROM "LiteLLM_UserTable"')
        assert [row.id for row in await store.eligible("alice", "red", None)] == ["team"]


async def test_global_reencryption_preserves_a_concurrent_rotation() -> None:
    async with connected_prisma() as db:
        global_store: Final = CredentialsRepository(SimpleNamespace(db=db))
        snapshot: Final = (await global_store.find_all())[0]
        encrypted: Final = CredentialItem(
            credential_name=snapshot.credential_name, credential_info={}, credential_values={"api_key": "reencrypted"}
        )
        assert await global_store.reencrypt_if_unchanged(snapshot, encrypted, "admin")
        assert not await global_store.reencrypt_if_unchanged(
            snapshot, encrypted.model_copy(update={"credential_values": {"api_key": "stale"}}), "admin"
        )
        rotated: Final = await global_store.find_by_name(snapshot.credential_name)
        assert rotated and rotated.credential_values == {"api_key": "reencrypted"}


async def test_scoped_token_survives_key_migrations_outside_the_legacy_registry_projection() -> None:
    async with connected_prisma() as db:
        store: Final = ScopedCredentialsRepository(db)
        encrypted: Final = encrypt_value_helper("original", "first-key")
        await store.create(
            credential_id="shared",
            name="Orders",
            target="orders",
            policy="v1",
            encrypted=encrypted,
            user="alice",
            team="red",
            session=None,
        )
        await store.grant("first", "alice", {"shared": "41"})
        await store.grant("second", "bob", {"shared": "42"})
        await store.grant("first", "alice", {})
        await reencrypt_scoped_credentials(db, from_key="first-key", to_key="next-key")
        assert await store.granted("first", "shared") is None
        active: Final = await store.granted("second", "shared")
        assert (
            active and active.resource == "42" and decrypt_if_encrypted_with(active.encrypted, "next-key") == "original"
        )
        assert await reencrypt_stored_values(db, from_key="next-key", to_key="last-key", require_unchanged=True) == 1
        rotated: Final = await store.granted("second", "shared")
        assert rotated and decrypt_if_encrypted_with(rotated.encrypted, "last-key") == "original"
        assert await db.query_raw(
            """SELECT credential_values FROM "LiteLLM_CredentialsTable" WHERE credential_id = 'shared'"""
        ) == [{"credential_values": {}}]
        assert await store.delete("shared", "alice", "red")
        assert await store.granted("second", "shared") is None


def test_database_rejects_mixed_ownership_and_legacy_visible_values() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as db:
        for invalid in ("user_id = 'alice', team_id = 'red'", "user_id = 'alice'", "credential_b64 = 'encrypted'"):
            with pytest.raises(psycopg.errors.CheckViolation):
                db.execute(f'UPDATE "LiteLLM_CredentialsTable" SET {invalid}')
