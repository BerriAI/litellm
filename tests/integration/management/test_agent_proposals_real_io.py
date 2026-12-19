from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

import psycopg
import pytest

from litellm.proxy.agent_endpoints import agent_history, change_requests, change_views
from litellm.proxy.agent_endpoints.agent_commit import transaction
from litellm.proxy.agent_endpoints.agent_history import Revision, TeamIdentity
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.change_requests import Submit
from litellm.proxy.agent_endpoints.change_views import NOT_FOUND, Actor, AgentChangeDetail
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

_ADMIN: Final = Actor("reviewer", admin=True)
_ALICE: Final = Actor("alice", admin=False)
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


async def _propose(
    client: PrismaClient, agent: str, snapshot: AgentSnapshot, made_from: int | None = None
) -> Revision:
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


@pytest.mark.asyncio
async def test_each_person_sees_the_part_of_a_change_that_is_theirs_to_see(database: str) -> None:
    registry: Final = AgentRegistry()
    async with connected_proxy_prisma(database) as client:
        live: Final = await registry.add_agent_to_db(
            {"agent_name": "seen", "agent_card_params": {"description": "old"}, "static_headers": {"X-Key": _HIDDEN}},
            client,
            "reviewer",
        )
        edited: Final = AgentSnapshot(
            "seen", agent_card_params={"description": "new"}, litellm_params={}, static_headers={"X-Key": _HIDDEN}
        )
        proposed: Final = await _propose(client, live.agent_id, edited, made_from=1)

        async def seen(actor: Actor) -> AgentChangeDetail | Refused:
            return await transaction(client, lambda tx: change_views.read(tx, actor, proposed.id))

        admin, author = await seen(_ADMIN), await seen(_ALICE)
        assert not isinstance(admin, Refused) and not isinstance(author, Refused)
        assert admin.diff is not None and admin.config is not None and author.config is not None
        assert admin.diff["changed_public_fields"] == {
            "agent_card_params.description": {"old_json": '"old"', "proposed_json": '"new"'}
        }
        assert (admin.actions, author.actions) == (("deploy", "reject"), ("withdraw",))
        assert (author.diff, author.suggested_change, "static_headers" in author.config) == (None, None, False)
        assert _HIDDEN not in repr((admin, author))
        assert await seen(Actor("bob", admin=False)) == NOT_FOUND

        await registry.patch_agent_in_db(live.agent_id, {"rpm_limit": 1}, client, "reviewer")
        outdated, revisable = await seen(_ADMIN), await seen(_ALICE)
        assert not isinstance(outdated, Refused) and not isinstance(revisable, Refused)
        assert (outdated.current_version, outdated.actions) == (2, ("reject",))
        assert revisable.suggested_change == {"agent_card_params": {"description": "new"}}


@pytest.mark.asyncio
async def test_proposing_stores_a_change_and_leaves_the_live_agent_alone(database: str) -> None:
    registry: Final = AgentRegistry()
    registry.load_agents_from_config([{"agent_name": "from-file", "agent_card_params": {"name": "File agent"}}])
    (configured,) = registry.get_agent_list()
    async with connected_proxy_prisma(database) as client:
        live: Final = await registry.add_agent_to_db(
            {"agent_name": "proposed-to", "agent_card_params": {"description": "old"}}, client, "reviewer"
        )

        async def propose(
            agent: str | None, version: int | None, change: dict[str, object], actor: Actor = _ALICE
        ) -> AgentChangeDetail | Refused:
            request: Final = Submit.model_validate(
                {
                    "resource_type": "agent",
                    "team_id": "team",
                    "change": change,
                    **({} if agent is None else {"resource_id": agent, "made_from": version}),
                }
            )
            return await change_requests.propose(
                client, registry, actor, request, proxy_url="https://proxy.example.com"
            )

        description: Final[dict[str, object]] = {"agent_card_params": {"description": "new"}}
        edit: Final = await propose(live.agent_id, 1, description)
        new: Final = await propose(None, None, {"agent_name": "brand-new"})
        assert not isinstance(edit, Refused) and not isinstance(new, Refused)
        assert (edit.kind, edit.status, edit.made_from) == ("proposal_edit", "proposed", 1)
        assert (new.kind, new.status, new.made_from) == ("proposal_create", "proposed", None)
        refusals: Final = [
            await propose(live.agent_id, 0, description),
            await propose(configured.agent_id, 1, description),
            await propose("no such agent", 1, description),
            await propose(live.agent_id, 1, {"rpm_limit": 5}),
            await propose(live.agent_id, 1, description, Actor("bob", admin=False)),
        ]
        assert [refusal.code for refusal in refusals if isinstance(refusal, Refused)] == [
            "stale_version",
            "read_only_agent",
            "not_found",
            "forbidden_field",
            "membership_required",
        ]
    with psycopg.connect(database) as db:
        assert db.execute(
            """SELECT agent_name, version, agent_card_params->>'description' FROM "LiteLLM_AgentsTable"
               WHERE agent_id = ANY(%s)""",
            ([live.agent_id, new.resource_id],),
        ).fetchall() == [("proposed-to", 1, "old")]
