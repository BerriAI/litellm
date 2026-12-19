from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Final

import psycopg
import pytest

from litellm.proxy.agent_endpoints.agent_commit import transaction
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.change_refusal import Refused
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def agent_database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    return _migrated_database


@pytest.mark.asyncio
async def test_a_returned_refusal_after_mutation_rolls_back_on_the_primary(agent_database: str) -> None:
    refusal: Final = Refused("team_changed", "Team grant changed.")

    async def refuse(tx: PrismaTransaction) -> Refused:
        inserted: Final = await tx.execute_raw(
            'INSERT INTO "LiteLLM_RetiredAgent" (original_agent_id) VALUES ($1)', "refused"
        )
        assert inserted == 1
        return refusal

    async with connected_proxy_prisma(agent_database) as client:
        assert await transaction(client, refuse) == refusal
    with psycopg.connect(agent_database) as observer:
        assert (
            observer.execute(
                'SELECT original_agent_id FROM "LiteLLM_RetiredAgent" WHERE original_agent_id=%s', ("refused",)
            ).fetchall()
            == []
        )


@pytest.mark.asyncio
async def test_a_worker_serves_what_it_saved_even_when_it_cannot_read_it_back(
    agent_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(agent_database) as client:
        saved: Final = await registry.add_agent_to_db({"agent_name": "served", "rpm_limit": 1}, client, "alice")
    # Leaving the block disconnected the client, so every read through it now fails.
    await registry.apply_committed_agent(client, saved.agent_id, saved.model_copy(update={"rpm_limit": 2}))
    assert [(agent.agent_id, agent.rpm_limit) for agent in registry.get_agent_list()] == [(saved.agent_id, 2)]
    await registry.apply_committed_agent(client, saved.agent_id, None)
    assert registry.get_agent_list() == ()
