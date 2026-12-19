from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import product
from typing import Final

import psycopg
import pytest

from litellm.proxy.agent_endpoints import change_views, team_grant
from litellm.proxy.agent_endpoints.agent_commit import transaction
from litellm.proxy.agent_endpoints.agent_history import PROPOSAL_KINDS
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.change_views import Actor, Filters
from litellm.proxy.utils import PrismaClient
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

ADMIN: Final = Actor("reviewer", admin=True)
ACTORS: Final = (ADMIN, Actor("alice", admin=False), Actor("bob", admin=False), Actor("nobody", admin=False))
STATUSES: Final = (None, "proposed", "rejected", "withdrawn", "deployed")
START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Row:
    id: str
    agent: str
    kind: str
    author: str
    status: str
    created_at: datetime
    version: int | None

    def shown_to(self, actor: Actor, status: str | None, agent: str | None) -> bool:
        return (
            (actor.admin or self.author == actor.user_id)
            and status in (None, self.status)
            and agent in (None, self.agent)
        )


# Eight proposals share each moment, so a page boundary falls between rows that only their IDs tell apart.
PROPOSALS: Final = tuple(
    Row(
        id=f"{(index * 7) % 32:02d}-{kind}",
        agent=agent,
        kind=kind,
        author=author,
        status=status,
        created_at=START + timedelta(seconds=index // 8),
        version=index + 100
        if status == "deployed" and kind == "proposal_edit"
        else 1
        if status == "deployed"
        else None,
    )
    for index, (agent, kind, author, status) in enumerate(
        product(("one", "two"), PROPOSAL_KINDS, ("alice", "bob"), STATUSES[1:])
    )
    if not (kind == "proposal_create" and status == "deployed" and author == "bob")
)
SAVES: Final = tuple(
    Row(f"save-{version}", "one", "admin_edit", "alice", "deployed", START, version) for version in range(2, 9)
)


@pytest.fixture(scope="module")
def agent_database() -> Iterator[str]:
    with migrated_database() as url, pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", url)
        patch.delenv("DIRECT_URL", raising=False)
        patch.setenv("LITELLM_SALT_KEY", "test-only")
        with psycopg.connect(url) as db:
            for row in (*PROPOSALS, *SAVES):
                by_author = row.kind not in PROPOSAL_KINDS or row.status == "withdrawn"
                decided = None if row.status == "proposed" else row.author if by_author else "reviewer"
                team = ("team", START) if row.kind in PROPOSAL_KINDS else (None, None)
                base = None if row.kind == "proposal_create" else (row.version or 2) - 1
                db.execute(
                    """INSERT INTO "LiteLLM_AgentRevision" (id, resource_type, resource_id, kind, made_from, version,
                           team_id, team_created_at, status, created_by, created_at, decided_by, decided_at, note, config)
                       VALUES (%s, 'agent', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'sealed')""",
                    (
                        row.id, row.agent, row.kind, base, row.version, *team, row.status, row.author, row.created_at,
                        decided, decided and row.created_at, "why" if row.status == "rejected" else None,
                    ),
                )  # fmt: skip
        yield url


async def _walk(client: PrismaClient, actor: Actor, status: str | None, agent: str | None, limit: int) -> list[str]:
    seen: list[str] = []
    cursor: str | None = None
    while True:
        filters = Filters(status=status, resource_id=agent, limit=limit, cursor=cursor)
        page = await transaction(client, lambda tx, filters=filters: change_views.page(tx, actor, filters))
        assert not isinstance(page, Refused), page
        seen = [*seen, *(item.id for item in page.items)]
        assert len(page.items) == limit or page.next_cursor is None
        if page.next_cursor is None:
            return seen
        cursor = page.next_cursor


@pytest.mark.asyncio
async def test_paging_shows_every_change_a_person_may_see_once_and_newest_first(agent_database: str) -> None:
    async with connected_proxy_prisma(agent_database) as client:
        for actor, status, agent, limit in product(ACTORS, STATUSES, (None, "one", "two", "gone"), (1, 3, 100)):
            if status == "deployed" and agent is not None:
                continue
            rows = [row for row in PROPOSALS if row.shown_to(actor, status, agent)]
            expected = [row.id for row in sorted(rows, key=lambda row: (row.created_at, row.id), reverse=True)]
            assert await _walk(client, actor, status, agent, limit) == expected, (actor, status, agent, limit)


@pytest.mark.asyncio
async def test_version_history_is_complete_for_administrators_and_absent_for_others(agent_database: str) -> None:
    deployed: Final = [row for row in (*PROPOSALS, *SAVES) if row.agent == "one" and row.version is not None]
    expected: Final = [row.id for row in sorted(deployed, key=lambda row: row.version or 0, reverse=True)]
    async with connected_proxy_prisma(agent_database) as client:
        for limit in (1, 2, len(expected), 100):
            assert await _walk(client, ADMIN, "deployed", "one", limit) == expected
        filters: Final = Filters(status="deployed", resource_id="one")
        for actor in ACTORS[1:]:
            page = await transaction(client, lambda tx, actor=actor: change_views.page(tx, actor, filters))
            assert page == change_views.NOT_FOUND


@pytest.mark.asyncio
async def test_a_cursor_only_continues_the_list_it_came_from(agent_database: str) -> None:
    alice, bob = ACTORS[1:3]
    first: Final = Filters(limit=1)
    async with connected_proxy_prisma(agent_database) as client:
        page: Final = await transaction(client, lambda tx: change_views.page(tx, alice, first))
        assert not isinstance(page, Refused)
        cursor: Final = page.next_cursor
        assert cursor is not None
        foreign: Final = (
            (bob, Filters(cursor=cursor)),
            (Actor("alice", admin=True), Filters(cursor=cursor)),
            (alice, Filters(cursor=cursor, status="proposed")),
            (alice, Filters(cursor=cursor, resource_id="one")),
            (alice, Filters(cursor="A" + cursor[1:] if cursor[0] != "A" else "B" + cursor[1:])),
            (alice, Filters(cursor="not a cursor")),
        )
        for actor, filters in foreign:
            refused = await transaction(
                client, lambda tx, actor=actor, filters=filters: change_views.page(tx, actor, filters)
            )
            assert isinstance(refused, Refused) and (refused.code, refused.field) == ("invalid_page", "cursor")


@pytest.mark.asyncio
@pytest.mark.parametrize("default_deny", [False, True])
async def test_a_team_that_reaches_an_agent_through_its_group_gets_no_second_grant(
    agent_database: str, monkeypatch: pytest.MonkeyPatch, default_deny: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"agent_access_default_deny": default_deny})
    team: Final = f"grouped-{default_deny}"
    with psycopg.connect(agent_database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agent_access_groups) VALUES (%s, %s)',
            (team, ["operations"]),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, object_permission_id, members_with_roles) VALUES (%s, %s, %s)',
            (team, team, '[{"user_id": "alice", "role": "user"}]'),
        )
        db.execute(
            """INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, agent_access_groups,
                   created_by, updated_by) VALUES (%s, %s, '{}', %s, 'alice', 'alice')""",
            (team, team, ["operations"]),
        )
        async with connected_proxy_prisma(agent_database) as client:
            access: Final = await transaction(
                client, lambda tx: team_grant.access_of_author(tx, team, "alice", team, creating=True)
            )
            assert isinstance(access, team_grant.TeamAccess)
            assert access.default_deny is default_deny
            assert await transaction(client, lambda tx: team_grant.grant(tx, access, team)) == ()
            outside: Final = await transaction(
                client, lambda tx: team_grant.access_of_author(tx, team, "alice", "elsewhere", creating=False)
            )
            assert isinstance(outside, Refused) and outside.code == "agent_not_allowed"
        assert db.execute(
            'SELECT agents FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s', (team,)
        ).fetchall() == [([],)]
