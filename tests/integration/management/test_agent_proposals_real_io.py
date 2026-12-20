from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

import psycopg
import pytest

from litellm.proxy.agent_endpoints import agent_history
from litellm.proxy.agent_endpoints.agent_commit import transaction
from litellm.proxy.agent_endpoints.agent_history import Revision, TeamIdentity
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
from litellm.proxy.agent_endpoints.change_refusal import Refused
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

_TEAM: Final = TeamIdentity("team", datetime(2026, 1, 1, tzinfo=timezone.utc))
_HIDDEN: Final = "hidden-marker"


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        with psycopg.connect(url) as db:
            db.execute(
                """INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles)
                   VALUES ('team', '[{"user_id": "alice", "role": "user"}]')"""
            )
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    return _migrated_database


async def _propose(client: PrismaClient, agent: str, snapshot: AgentSnapshot, made_from: int | None = None) -> Revision:
    async def propose(tx: PrismaTransaction) -> Revision:
        return await agent_history.propose(
            tx, agent_id=agent, made_from=made_from, team=_TEAM, author="alice", snapshot=snapshot
        )

    proposed: Final = await transaction(client, propose)
    assert not isinstance(proposed, Refused), proposed
    return proposed


@pytest.mark.asyncio
async def test_a_proposal_is_found_by_its_author_and_decided_once(database: str) -> None:
    snapshot: Final = AgentSnapshot("new", litellm_params={"api_key": _HIDDEN})
    async with connected_proxy_prisma(database) as client:
        proposed: Final = await _propose(client, "found-once", snapshot)
        assert (proposed.kind, proposed.status, proposed.version) == ("proposal_create", "proposed", None)
        assert proposed.snapshot() == snapshot
        assert _HIDDEN not in repr(proposed) + (proposed.config or "")

        async def decide(tx: PrismaTransaction) -> tuple[Revision | None, ...]:
            return (
                await agent_history.find(tx, proposed.id, author="alice"),
                await agent_history.find(tx, proposed.id, author="bob"),
                await agent_history.hold(tx, proposed.id, author=None),
                await agent_history.promote(tx, proposed.id, version=1, reviewer="reviewer", note="good"),
                await agent_history.close(tx, proposed.id, status="withdrawn", actor="alice", note=None),
                await agent_history.deployed(tx, "found-once", 1),
            )

        decided: Final = await transaction(client, decide)
        assert not isinstance(decided, Refused), decided
        own, foreign, held, deployed, again, stored = decided
        assert (own, foreign, held, again) == (proposed, None, proposed, None)
        assert deployed is not None and deployed == stored
        assert deployed == replace(
            proposed, status="deployed", version=1, decided_by="reviewer", decided_at=deployed.decided_at, note="good"
        )
