import asyncio
import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Final

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy.management_helpers.mcp_auth_profile_grants import UnknownProfile, UnknownServer, UnreachableServer
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GrantHolder,
    GrantOwner,
    GrantsWritten,
    LockBusy,
    NewOwner,
    OwnerKind,
    OwnerMissing,
    PermissionGrantWrite,
    StillGranted,
    grant_holders,
    lock_server_unless_granted,
    write_grants_in,
    write_permission_with_grants,
)
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from tests.integration._support.client import eventually
from tests.integration._support.database import scratch_database

if TYPE_CHECKING:
    from prisma import Prisma

_PROFILES: Final = json.dumps(
    [{"id": "Reader", "auth_type": "bearer_token"}, {"id": "Writer", "auth_type": "bearer_token"}]
)
_OWNERS: Final[dict[OwnerKind, str]] = {"key": "hashed-key", "team": "team-1", "agent": "agent-1"}


@pytest.fixture(scope="module")
def grant_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        yield url


@pytest.fixture
def database_url(grant_database: str) -> str:
    with psycopg.connect(grant_database, autocommit=True) as db:
        db.execute(
            'TRUNCATE "LiteLLM_VerificationToken", "LiteLLM_TeamTable", "LiteLLM_AgentsTable", '
            '"LiteLLM_ObjectPermissionTable", "LiteLLM_MCPServerTable" CASCADE'
        )
        db.execute(
            'INSERT INTO "LiteLLM_MCPServerTable" (server_id, additional_auth) VALUES (%s, %s::jsonb)',
            ("tickets", _PROFILES),
        )
        db.execute('INSERT INTO "LiteLLM_VerificationToken" (token) VALUES (%s)', (_OWNERS["key"],))
        db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', (_OWNERS["team"],))
        db.execute(
            'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, created_by, updated_by) '
            "VALUES (%s, 'agent', '{}', 'admin', 'admin')",
            (_OWNERS["agent"],),
        )
    return grant_database


@pytest_asyncio.fixture(loop_scope="function")
async def prisma(database_url: str) -> AsyncIterator["Prisma"]:
    from prisma import Prisma
    from prisma.types import DatasourceOverride

    client: Final = Prisma(datasource=DatasourceOverride(url=database_url))
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect(timeout=timedelta(seconds=2))


def _owner(kind: OwnerKind = "key") -> GrantOwner:
    return GrantOwner(kind, _OWNERS[kind])


def _intent(grants: dict[str, str], servers: tuple[str, ...] = ("tickets",)) -> PermissionGrantWrite:
    return PermissionGrantWrite(
        permission={"mcp_servers": list(servers)},
        grants=grants,
        reachable=frozenset(servers),
        config_profiles={"config-server": (StaticAuthProfile(id="Deploy", auth_type=MCPAuth.bearer_token),)},
    )


def _stored(url: str, kind: OwnerKind = "key", owner_id: str | None = None) -> tuple[object, ...] | None:
    table, column = {"key": ("LiteLLM_VerificationToken", "token"), "team": ("LiteLLM_TeamTable", "team_id")}.get(
        kind, ("LiteLLM_AgentsTable", "agent_id")
    )
    with psycopg.connect(url) as db:
        return db.execute(
            f'SELECT p.mcp_auth_profiles, p.mcp_auth_profiles IS NULL, p.mcp_servers FROM "{table}" o '
            f'LEFT JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE o."{column}" = %s',
            (owner_id or _OWNERS[kind],),
        ).fetchone()


def _scalars(url: str, query: str) -> tuple[object, ...]:
    with psycopg.connect(url) as db:
        return tuple(row[0] for row in db.execute(query).fetchall())


class _Commits:
    def __init__(self, url: str, kind: OwnerKind = "key") -> None:
        self.url: Final = url
        self.kind: Final = kind
        self.seen: Final[list[tuple[GrantsWritten, tuple[object, ...] | None]]] = []

    async def __call__(self, written: GrantsWritten) -> None:
        self.seen.append((written, _stored(self.url, self.kind)))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["key", "team", "agent"])
async def test_canonical_grants_are_committed_and_linked_before_invalidation(
    prisma: "Prisma", database_url: str, kind: OwnerKind
) -> None:
    commits: Final = _Commits(database_url, kind)
    result: Final = await write_permission_with_grants(
        prisma,
        _owner(kind),
        _intent({"tickets": "READER", "config-server": "deploy"}, ("tickets", "config-server")),
        commits,
    )
    canonical: Final = {"tickets": "Reader", "config-server": "Deploy"}
    assert isinstance(result, GrantsWritten)
    assert dict(result.grants) == canonical
    stored: Final = (canonical, False, ["tickets", "config-server"])
    assert _stored(database_url, kind) == stored
    assert commits.seen == [(result, stored)]


@pytest.mark.asyncio
async def test_an_empty_grant_map_is_stored_as_null(prisma: "Prisma", database_url: str) -> None:
    await write_permission_with_grants(prisma, _owner(), _intent({"tickets": "Writer"}), _Commits(database_url))
    result: Final = await write_permission_with_grants(prisma, _owner(), _intent({}), _Commits(database_url))
    assert isinstance(result, GrantsWritten)
    assert _stored(database_url) == (None, True, ["tickets"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("grants", "servers", "refusal"),
    [
        ({"tickets": "Reader"}, (), UnreachableServer("tickets")),
        ({"tickets": "Admin"}, ("tickets",), UnknownProfile("tickets", "Admin")),
        ({"config-server": "Reader"}, ("tickets",), UnreachableServer("config-server")),
    ],
)
async def test_a_refused_grant_writes_nothing(
    prisma: "Prisma", database_url: str, grants: dict[str, str], servers: tuple[str, ...], refusal: object
) -> None:
    commits: Final = _Commits(database_url)
    result: Final = await write_permission_with_grants(prisma, _owner(), _intent(grants, servers=servers), commits)
    assert result == refusal
    assert _stored(database_url) == (None, True, None)
    assert commits.seen == []


@pytest.mark.asyncio
async def test_a_missing_owner_is_refused(prisma: "Prisma", database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_VerificationToken"')
    result: Final = await write_permission_with_grants(
        prisma, _owner(), _intent({"tickets": "Reader"}), _Commits(database_url)
    )
    assert result == OwnerMissing(GrantOwner("key", _OWNERS["key"]))
    with psycopg.connect(database_url) as db:
        assert db.execute('SELECT count(*) FROM "LiteLLM_ObjectPermissionTable"').fetchone() == (0,)


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [{"tickets": "Writer"}, {}])
async def test_a_held_server_lock_reports_busy_and_writes_nothing(
    prisma: "Prisma", database_url: str, grants: dict[str, str]
) -> None:
    await write_permission_with_grants(prisma, _owner(), _intent({"tickets": "Reader"}), _Commits(database_url))
    commits: Final = _Commits(database_url)
    with psycopg.connect(database_url) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        result: Final = await write_permission_with_grants(
            prisma, _owner(), _intent(grants), commits, lock_wait=timedelta(milliseconds=200)
        )
    assert result == LockBusy()
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["tickets"])
    assert commits.seen == []


def _lock_waiters(url: str) -> int:
    with psycopg.connect(url) as db:
        row: Final = db.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND datname = current_database()"
        ).fetchone()
    return 0 if row is None else int(row[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        (
            ("additional_auth", json.dumps([{"id": "Reader", "auth_type": "bearer_token"}])),
            UnknownProfile("tickets", "Writer"),
        ),
        (("approval_status", "rejected"), UnknownServer("tickets")),
    ],
)
async def test_a_grant_waiting_on_a_server_change_sees_the_committed_server(
    prisma: "Prisma", database_url: str, change: tuple[str, str], refusal: object
) -> None:
    commits: Final = _Commits(database_url)
    column, value = change
    with psycopg.connect(database_url) as removal:
        removal.execute(
            f'UPDATE "LiteLLM_MCPServerTable" SET {column} = %s::{"jsonb" if column == "additional_auth" else "text"} '
            "WHERE server_id = %s",
            (value, "tickets"),
        )
        grant: Final = asyncio.create_task(
            write_permission_with_grants(prisma, _owner(), _intent({"tickets": "Writer"}), commits)
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)
        removal.commit()
    assert await grant == refusal
    assert _stored(database_url) == (None, True, None)
    assert commits.seen == []


@pytest.mark.asyncio
async def test_unreadable_stored_profiles_grant_only_the_default_credential(
    prisma: "Prisma", database_url: str
) -> None:
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute("""UPDATE "LiteLLM_MCPServerTable" SET additional_auth = '{"Reader": {}}'::jsonb""")
    refused: Final = await write_permission_with_grants(
        prisma, _owner(), _intent({"tickets": "Reader"}), _Commits(database_url)
    )
    granted: Final = await write_permission_with_grants(
        prisma, _owner(), _intent({"tickets": "DEFAULT"}), _Commits(database_url)
    )
    assert refused == UnknownProfile("tickets", "Reader")
    assert isinstance(granted, GrantsWritten)
    assert _stored(database_url) == ({"tickets": "default"}, False, ["tickets"])


@pytest.mark.asyncio
async def test_a_deadlock_with_a_concurrent_key_update_reports_busy_and_the_update_commits(
    prisma: "Prisma", database_url: str
) -> None:
    first: Final = await write_permission_with_grants(
        prisma, _owner(), _intent({"tickets": "Reader"}), _Commits(database_url)
    )
    assert isinstance(first, GrantsWritten)
    commits: Final = _Commits(database_url)
    with psycopg.connect(database_url) as key_update:
        key_update.execute("SET deadlock_timeout = '30s'")
        key_update.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_servers = %s WHERE object_permission_id = %s',
            (["config-server"], first.object_permission_id),
        )
        grant: Final = asyncio.create_task(
            write_permission_with_grants(prisma, _owner(), _intent({"tickets": "Writer"}), commits)
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)
        await asyncio.to_thread(
            key_update.execute, 'UPDATE "LiteLLM_VerificationToken" SET key_alias = %s', ("billing",)
        )
    assert await grant == LockBusy()
    assert commits.seen == []
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["config-server"])
    assert _scalars(database_url, 'SELECT key_alias FROM "LiteLLM_VerificationToken"') == ("billing",)


@pytest.mark.asyncio
async def test_a_failed_invalidation_after_commit_is_logged_and_the_grants_stay_written(
    prisma: "Prisma", database_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    sentinel: Final = "invalidation-callback-detail"

    async def failing_invalidation(written: GrantsWritten) -> None:
        raise RuntimeError(sentinel)

    with caplog.at_level(logging.WARNING):
        result: Final = await write_permission_with_grants(
            prisma, _owner(), _intent({"tickets": "Reader"}), failing_invalidation
        )
    assert isinstance(result, GrantsWritten)
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["tickets"])
    assert [record.levelno for record in caplog.records if result.object_permission_id in record.getMessage()] == [
        logging.WARNING
    ]
    assert sentinel not in caplog.text


@pytest.mark.asyncio
async def test_a_refusal_inside_a_caller_transaction_writes_nothing_and_the_transaction_commits_the_rest(
    prisma: "Prisma", database_url: str
) -> None:
    await write_permission_with_grants(prisma, _owner(), _intent({"tickets": "Reader"}), _Commits(database_url))
    async with prisma.tx() as tx:
        await tx.execute_raw('UPDATE "LiteLLM_VerificationToken" SET key_alias = $1', "before")
        refused: Final = await write_grants_in(
            tx, _intent({"tickets": "Admin"}, ("tickets", "config-server")), _owner()
        )
        await tx.execute_raw('UPDATE "LiteLLM_TeamTable" SET team_alias = $1', "after")
    assert refused == UnknownProfile("tickets", "Admin")
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["tickets"])
    assert _scalars(database_url, 'SELECT key_alias FROM "LiteLLM_VerificationToken"') == ("before",)
    assert _scalars(database_url, 'SELECT team_alias FROM "LiteLLM_TeamTable"') == ("after",)


async def _insert_key(tx: "Prisma", object_permission_id: str | None) -> None:
    await tx.execute_raw(
        'INSERT INTO "LiteLLM_VerificationToken" (token, object_permission_id) VALUES ($1, $2)',
        "new-key",
        object_permission_id,
    )


@pytest.mark.asyncio
async def test_grants_for_a_new_owner_commit_with_the_callers_owner_insert(prisma: "Prisma", database_url: str) -> None:
    async with prisma.tx() as tx:
        written: Final = await write_grants_in(tx, _intent({"tickets": "READER"}), NewOwner())
        assert isinstance(written, GrantsWritten)
        await _insert_key(tx, written.object_permission_id)
    assert _stored(database_url, owner_id="new-key") == ({"tickets": "Reader"}, False, ["tickets"])


@pytest.mark.asyncio
async def test_a_refused_grant_for_a_new_owner_keeps_the_callers_owner_insert(
    prisma: "Prisma", database_url: str
) -> None:
    async with prisma.tx() as tx:
        await _insert_key(tx, None)
        refused: Final = await write_grants_in(tx, _intent({"tickets": "Admin"}), NewOwner())
    assert refused == UnknownProfile("tickets", "Admin")
    assert _stored(database_url, owner_id="new-key") == (None, True, None)
    assert _scalars(database_url, 'SELECT count(*) FROM "LiteLLM_ObjectPermissionTable"') == (0,)


class _CallerAborted(Exception):
    pass


async def _insert_and_abort(prisma: "Prisma", grants: dict[str, str]) -> None:
    async with prisma.tx() as tx:
        await _insert_key(tx, None)
        await write_grants_in(tx, _intent(grants), NewOwner())
        raise _CallerAborted


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [{"tickets": "READER"}, {"tickets": "Admin"}])
async def test_an_aborted_caller_transaction_keeps_no_owner_and_no_grants(
    prisma: "Prisma", database_url: str, grants: dict[str, str]
) -> None:
    with pytest.raises(_CallerAborted):
        await _insert_and_abort(prisma, grants)
    assert _stored(database_url, owner_id="new-key") is None
    assert _scalars(database_url, 'SELECT count(*) FROM "LiteLLM_ObjectPermissionTable"') == (0,)


def _seed_holders(url: str) -> None:
    with psycopg.connect(url, autocommit=True) as db:
        for permission_id, grants in (
            ("key-grants", {"tickets": "Reader"}),
            ("team-grants", {"tickets": "Writer"}),
            ("agent-grants", {"other": "Reader"}),
            ("bare-key-grants", {"tickets": "default"}),
        ):
            db.execute(
                'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_auth_profiles) '
                "VALUES (%s, %s::jsonb)",
                (permission_id, json.dumps(grants)),
            )
        db.execute(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s, key_alias = %s',
            ("key-grants", "billing"),
        )
        db.execute(
            'INSERT INTO "LiteLLM_VerificationToken" (token, object_permission_id) VALUES (%s, %s)',
            ("h2", "bare-key-grants"),
        )
        db.execute('UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s', ("team-grants",))
        db.execute('UPDATE "LiteLLM_AgentsTable" SET object_permission_id = %s', ("agent-grants",))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_id", "profile_ids", "holders"),
    [
        ("tickets", None, (("key", "billing"), ("key", "key without alias"), ("team", "team-1"))),
        ("tickets", {"READER"}, (("key", "billing"),)),
        ("tickets", {"writer", "Deploy"}, (("team", "team-1"),)),
        ("tickets", {"Deploy"}, ()),
        ("tickets", set(), ()),
        ("other", None, (("agent", "agent"),)),
        ("unheld", None, ()),
    ],
)
async def test_grant_holders_name_each_carrier_of_a_server_or_profile(
    prisma: "Prisma",
    database_url: str,
    server_id: str,
    profile_ids: set[str] | None,
    holders: tuple[tuple[OwnerKind, str], ...],
) -> None:
    _seed_holders(database_url)
    async with prisma.tx() as tx:
        found: Final = await grant_holders(tx, server_id, profile_ids)
    assert found == tuple(GrantHolder(kind, name) for kind, name in holders)


@pytest.mark.asyncio
async def test_keep_stored_returns_unreadable_instead_of_claiming_empty_grants(
    prisma: "Prisma", database_url: str
) -> None:
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_auth_profiles) '
            "VALUES (%s, %s::jsonb)",
            ("corrupt-perm", json.dumps(["not-a-map"])),
        )
        db.execute(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s',
            ("corrupt-perm",),
        )
    result: Final = await write_permission_with_grants(
        prisma,
        _owner(),
        PermissionGrantWrite(
            permission={"mcp_servers": ["tickets"]},
            grants={},
            reachable={"tickets"},
            config_profiles={},
            keep_stored=True,
        ),
        _Commits(database_url),
    )
    assert result is StoredProfileGrantError.UNREADABLE


@pytest.mark.asyncio
async def test_deletion_guard_waits_for_concurrent_grant_save_and_sees_committed_holder(
    prisma: "Prisma", database_url: str
) -> None:
    grant_locked: Final = asyncio.Event()
    release_grant: Final = asyncio.Event()

    async def save_grant() -> object:
        async with prisma.tx() as tx:
            written: Final = await write_grants_in(tx, _intent({"tickets": "Reader"}), _owner())
            grant_locked.set()
            await release_grant.wait()
            return written

    async def guard_delete() -> object:
        await grant_locked.wait()
        async with prisma.tx() as tx:
            return await lock_server_unless_granted(tx, "tickets")

    save_task: Final = asyncio.create_task(save_grant())
    guard_task: Final = asyncio.create_task(guard_delete())
    await grant_locked.wait()
    await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)
    assert not guard_task.done()
    release_grant.set()
    written, holders = await asyncio.gather(save_task, guard_task)
    assert isinstance(written, GrantsWritten)
    assert holders == StillGranted((GrantHolder("key", "key without alias"),))
