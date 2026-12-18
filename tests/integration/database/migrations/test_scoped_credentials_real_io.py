import asyncio
import os
from pathlib import Path
from typing import Final

import psycopg

from litellm.repositories.scoped_credentials_repository import ScopedCredentialsRepository
from tests.integration._support.prisma_clients import connected_prisma

MIGRATION: Final = (
    Path(__file__).resolve().parents[4]
    / "litellm/proxy-extras/litellm_proxy_extras/migrations/20261216183000_scoped_credentials/migration.sql"
)


async def test_shared_credential_grants_survive_concurrent_writes_revocation_and_expiry() -> None:
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        connection.execute(MIGRATION.read_text())

    async with connected_prisma() as db:
        store: Final = ScopedCredentialsRepository(db)
        await store.create("shared", "Orders", "orders", "v1", "encrypted", "alice", "red", None)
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
            """UPDATE "LiteLLM_ScopedCredentials"
               SET grants = jsonb_set(grants, '{second,expires_at}', to_jsonb(now() - interval '1 hour'))"""
        )
        assert await store.granted("second", "shared") is None
        await store.expire()
        third: Final = await store.granted("third", "shared")
        assert third and (third["grantee"], third["resource"]) == ("bob", "43")
        await store.grant("second", "alice", ["shared"], ["44"])
        renewed: Final = await store.granted("second", "shared")
        assert renewed and renewed["grantee"] == "alice"
