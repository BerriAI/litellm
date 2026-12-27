from __future__ import annotations

import base64
import itertools
import json
import random
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Final, TypeAlias

import psycopg
import pytest

from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.change_requests import Actor, ListedAgentChange, ListQuery, page, read
from litellm.proxy.utils import PrismaClient
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_database

_LATER: Final = itertools.count(1000)
_EPOCH: Final = datetime(2026, 1, 2, 3, 4, 5, 678000, tzinfo=UTC)
_Row: TypeAlias = tuple[str, str, str, int | None, datetime]
_USERS: Final = ("alice", "bob")
_AGENTS: Final = ("agent-a", "agent-b", "agent-c")
_STATUSES: Final = (None, "proposed", "withdrawn", "deployed", "rejected")
_ADMIN: Final = Actor("root", admin=True)
_ACTORS: Final = (_ADMIN, *(Actor(user, admin=False) for user in _USERS), Actor("nobody", admin=False))
_REVISION: Final = """INSERT INTO "LiteLLM_AgentRevision" (id, resource_id, team_id, team_created_at, kind, made_from,
    version, status, created_by, created_at, decided_by, decided_at, note, config)
    VALUES (%(id)s, %(agent)s, %(team)s, %(born)s, %(kind)s, %(made_from)s, %(version)s, %(status)s, %(author)s,
    %(at)s, %(decider)s, %(decided_at)s, %(note)s, %(config)s)"""


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "change-list")
    with psycopg.connect(_migrated_database) as db:
        db.execute('TRUNCATE "LiteLLM_AgentRevision", "LiteLLM_AgentsTable", "LiteLLM_UserTable" CASCADE')
    return _migrated_database


def _insert(
    db: psycopg.Connection,
    agent: str,
    author: str,
    at: datetime,
    *,
    kind: str = "proposal_edit",
    status: str = "proposed",
    version: int | None = None,
) -> str:
    proposal: Final = kind.startswith("proposal")
    creates: Final = kind in ("proposal_create", "admin_create", "baseline")
    identity: Final = str(uuid.uuid4())
    decider: Final = {"proposed": None, "withdrawn": author}.get(status, "root" if proposal else author)
    db.execute(
        _REVISION,
        {
            "id": identity,
            "agent": agent,
            "team": "team" if proposal else None,
            "born": _EPOCH if proposal else None,
            "kind": kind,
            "made_from": None if creates else (version or 1) - 1,
            "version": version,
            "status": status,
            "author": author,
            "at": at,
            "decider": "system:legacy-capture" if kind == "baseline" else decider,
            "decided_at": None if status == "proposed" else at,
            "note": "no" if status == "rejected" else None,
            "config": None if kind == "delete" else "unreadable",
        },
    )
    return identity


def _populate(db: psycopg.Connection, seed: int) -> None:
    """Changes of every kind and state, many of them made in the same millisecond, and versions saved out of order."""
    chosen: Final = random.Random(seed)
    for agent in _AGENTS[:2]:
        db.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
            "VALUES (%s, %s, '{}', 'root', 'root')",
            (agent, f"name of {agent}"),
        )
    db.execute(
        'INSERT INTO "LiteLLM_UserTable" (user_id, created_at) VALUES (%s, %s)',
        ("bob", _EPOCH.replace(tzinfo=None) + timedelta(seconds=20)),
    )
    versions: Final = chosen.sample(range(2, 72), 70)
    for version in versions:
        _insert(
            db,
            "agent-a",
            chosen.choice(_USERS),
            _moment(chosen),
            kind=chosen.choice(("admin_edit", "proposal_edit")),
            status="deployed",
            version=version,
        )
    for _ in range(130):
        _insert(
            db,
            chosen.choice(_AGENTS),
            chosen.choice(_USERS),
            _moment(chosen),
            kind=chosen.choice(("proposal_edit", "proposal_create")),
            status=chosen.choice(("proposed", "withdrawn", "rejected")),
        )


def _moment(chosen: random.Random) -> datetime:
    return _EPOCH + timedelta(seconds=chosen.randrange(60))


async def _walk(
    client: PrismaClient,
    actor: Actor,
    db: psycopg.Connection,
    filters: Mapping[str, str],
    cursor: str | None = None,
    pages_left: int = 20,
) -> tuple[ListedAgentChange, ...]:
    """Every page in turn, with a new change made after each."""
    assert pages_left, "The pages do not end"
    found: Final = await page(client, actor, ListQuery(cursor=cursor, **filters))
    assert not isinstance(found, Refused), found
    _insert(db, "agent-a", "alice", datetime.now(UTC), kind="admin_edit", status="deployed", version=next(_LATER))
    if found.next_cursor is None:
        return found.items
    assert len(found.items) == 50
    return (*found.items, *await _walk(client, actor, db, filters, found.next_cursor, pages_left - 1))


async def _assert_pages(
    client: PrismaClient,
    db: psycopg.Connection,
    actor: Actor,
    readable: tuple[_Row, ...],
    original: frozenset[str],
    status: str | None,
    agent: str | None,
) -> None:
    """The pages for one filter against the rows ``read`` gives ``actor``. Rows written during the walk are left out."""
    history: Final = status == "deployed" and agent is not None
    expected: Final = sorted(
        (row for row in readable if status in (None, row[2]) and agent in (None, row[1])),
        key=lambda row: row[3] if history else (row[4], row[0].encode()),
        reverse=True,
    )
    filters: Final = {name: value for name, value in (("status", status), ("resource_id", agent)) if value}
    listed: Final = await _walk(client, actor, db, filters)
    assert [item.id for item in listed if item.id in original] == [row[0] for row in expected], (actor, filters)
    assert len({item.id for item in listed}) == len(listed)


async def _assert_actor(client: PrismaClient, db: psycopg.Connection, actor: Actor, rows: tuple[_Row, ...]) -> None:
    answers: Final = [(row, await read(client, actor, row[0])) for row in rows]
    readable: Final = tuple(row for row, answer in answers if not isinstance(answer, Refused))
    original: Final = frozenset(row[0] for row in rows)
    for status, agent in itertools.product(_STATUSES, (None, "agent-a", "agent-c")):
        await _assert_pages(client, db, actor, readable, original, status, agent)


@pytest.mark.parametrize("seed", [1, 2])
async def test_the_pages_hold_every_change_the_caller_can_read_once_and_newest_first(database: str, seed: int) -> None:
    with psycopg.connect(database, autocommit=True) as db:
        _populate(db, seed)
        rows: Final = tuple(
            db.execute('SELECT id, resource_id, status, version, created_at FROM "LiteLLM_AgentRevision"').fetchall()
        )
        async with connected_proxy_database(database) as client:
            for actor in _ACTORS:
                await _assert_actor(client, db, actor, rows)


async def test_a_row_names_its_agent_and_holds_no_configuration(database: str) -> None:
    with psycopg.connect(database, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
            "VALUES ('agent-a', 'helper', '{}', 'root', 'root')"
        )
        _insert(db, "agent-a", "alice", _EPOCH)
        _insert(db, "gone", "alice", _EPOCH - timedelta(seconds=1), kind="proposal_create")
    async with connected_proxy_database(database) as client:
        found: Final = await page(client, _ADMIN, ListQuery())
    assert not isinstance(found, Refused)
    assert [(item.agent_name, item.created_at) for item in found.items] == [
        ("helper", _EPOCH),
        (None, _EPOCH - timedelta(seconds=1)),
    ]
    assert "unreadable" not in json.dumps([asdict(item) for item in found.items], default=str)


def _encoded(value: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode()


@pytest.mark.parametrize(
    "cursor",
    [
        "",
        "not base64!",
        "é",
        _encoded([1]),
        _encoded({}),
        _encoded({"created_at": "yesterday", "id": "a"}),
        _encoded({"created_at": "2026-01-02T03:04:05", "id": "a"}),
        _encoded({"created_at": "2026-01-02T03:04:05+23:00", "id": "a"}),
        _encoded({"created_at": "2026-01-02T03:04:05Z", "id": "a\x00"}),
        _encoded({"created_at": "2026-01-02T03:04:05Z", "id": "a", "admin": True}),
        _encoded({"version": 2}),
    ],
)
async def test_a_cursor_that_no_page_gave_is_refused(database: str, cursor: str) -> None:
    async with connected_proxy_database(database) as client:
        found: Final = await page(client, Actor("alice", admin=False), ListQuery(cursor=cursor))
    assert isinstance(found, Refused)
    assert (found.status, found.code, found.field) == (400, "invalid_field", "cursor")


@pytest.mark.parametrize("version", [-1, 2**31, "2", 1.5])
async def test_a_version_cursor_outside_the_column_is_refused(database: str, version: object) -> None:
    query: Final = ListQuery(status="deployed", resource_id="agent-a", cursor=_encoded({"version": version}))
    async with connected_proxy_database(database) as client:
        found: Final = await page(client, _ADMIN, query)
    assert isinstance(found, Refused)
    assert (found.status, found.field) == (400, "cursor")


async def test_a_cursor_taken_from_an_admin_shows_a_member_nothing_more(database: str) -> None:
    with psycopg.connect(database, autocommit=True) as db:
        for second in range(60):
            _insert(db, "agent-a", "bob", _EPOCH + timedelta(seconds=second))
    async with connected_proxy_database(database) as client:
        first: Final = await page(client, _ADMIN, ListQuery())
        assert not isinstance(first, Refused)
        again: Final = await page(client, Actor("alice", admin=False), ListQuery(cursor=first.next_cursor))
    assert not isinstance(again, Refused)
    assert (again.items, again.next_cursor) == ((), None)
