from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import psycopg
import pytest

from litellm.repositories.user_repository import UserRepository
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma


@pytest.fixture(scope="module")
def database_url() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "stored", "expected"),
    [
        ("json-null", "'null'::jsonb", {"scim_active": False}),
        ("with-metadata", """'{"dept": "eng"}'::jsonb""", {"dept": "eng", "scim_active": False}),
    ],
)
async def test_deactivate_stores_an_object_whatever_metadata_the_user_had(
    database_url: str, monkeypatch: pytest.MonkeyPatch, user_id: str, stored: str, expected: dict[str, object]
) -> None:
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute(f'INSERT INTO "LiteLLM_UserTable" (user_id, metadata) VALUES (%s, {stored})', (user_id,))

    async with connected_proxy_prisma(database_url) as client:
        returned: Final = await UserRepository(client, use_writer=True).deactivate(user_id)

    with psycopg.connect(database_url) as db:
        kept: Final = db.execute(
            'SELECT metadata FROM "LiteLLM_UserTable" WHERE user_id=%s', (user_id,)
        ).fetchall()
    assert (returned, kept) == (expected, [(expected,)])
