import asyncio
import os
import sys
from pathlib import Path
from typing import Final

import psycopg
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.repositories.scoped_credentials_repository import ScopedCredentialsRepository
from tests.integration._support.prisma_clients import connected_prisma

SCHEMA: Final = Path(__file__).resolve().parents[4] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"


async def test_shared_credential_grants_survive_concurrent_writes_revocation_and_expiry() -> None:
    deploy: Final = (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(SCHEMA))
    run_prisma(deploy, env=os.environ, timeout=prisma_migrate_deploy_timeout())

    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(
            """INSERT INTO "LiteLLM_CredentialsTable"
                   (credential_id, credential_name, credential_values, credential_info, created_by, updated_by)
               VALUES ('global-1', 'openai-prod', '{"api_key": "enc"}', '{"custom_llm_provider": "openai"}',
                       'admin', 'admin')"""
        )

    async with connected_prisma() as db:
        store: Final = ScopedCredentialsRepository(db)
        await store.create("shared", "Orders", "orders", "v1", "encrypted", "alice", "red", None)
        assert [row["id"] for row in await store.eligible("alice", ["red"], None)] == ["shared"]
        await asyncio.gather(
            store.grant("first", "alice", ["shared"], ["41"]),
            store.grant("second", "bob", ["shared"], ["42"]),
            store.grant("third", "bob", ["shared"], ["43"]),
        )
        await store.grant("first", "bob", ["shared"], ["99"])
        first: Final = await store.granted("first", "shared")
        assert first and (first["grantee"], first["resource"]) == ("alice", "41")
        assert await store.granted("second", "shared")
        await store.grant("first", "alice", [], [])
        assert await store.granted("first", "shared") is None

        await db.execute_raw(
            """UPDATE "LiteLLM_CredentialsTable"
               SET credential_info = jsonb_set(
                   credential_info, '{sandbox_grants,second,expires_at}', to_jsonb(now() - interval '1 hour')
               )
               WHERE credential_id = 'shared'"""
        )
        assert await store.granted("second", "shared") is None
        await store.expire()
        third: Final = await store.granted("third", "shared")
        assert third and (third["grantee"], third["resource"]) == ("bob", "43")
        await store.grant("second", "alice", ["shared"], ["44"])
        renewed: Final = await store.granted("second", "shared")
        assert renewed and renewed["grantee"] == "alice"

        global_rows: Final = await db.query_raw(
            """SELECT credential_id, user_id, team_id, expires_at
               FROM "LiteLLM_CredentialsTable" WHERE credential_id = 'global-1'"""
        )
        assert global_rows == [{"credential_id": "global-1", "user_id": None, "team_id": None, "expires_at": None}]
