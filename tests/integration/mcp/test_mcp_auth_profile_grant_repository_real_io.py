import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Final, LiteralString, TypeAlias

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy.management_helpers.mcp_auth_profile_grants import (
    AmbiguousProfile,
    GrantError,
    UnknownProfile,
    UnknownServer,
    UnreachableServer,
)
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GRANT_LOCK_WAIT,
    GRANT_TX_MARGIN,
    GrantOwner,
    GrantPermissionChanged,
    GrantsWritten,
    NewOwner,
    NothingWritten,
    OwnerMissing,
    PermissionGrantWrite,
    bounded_lock_wait,
    is_lock_contention,
    write_grants_in,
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
_KEY: Final = "hashed-key"
_BUSY: Final = "lock busy"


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
            'TRUNCATE "LiteLLM_VerificationToken", "LiteLLM_TeamTable", '
            '"LiteLLM_ObjectPermissionTable", "LiteLLM_MCPServerTable" CASCADE'
        )
        db.execute(
            'INSERT INTO "LiteLLM_MCPServerTable" (server_id, additional_auth) VALUES (%s, %s::jsonb)',
            ("tickets", _PROFILES),
        )
        db.execute('INSERT INTO "LiteLLM_VerificationToken" (token) VALUES (%s)', (_KEY,))
        db.execute('INSERT INTO "LiteLLM_TeamTable" (team_id) VALUES (%s)', ("team-1",))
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


def _owner() -> GrantOwner:
    return GrantOwner("key", _KEY)


def _intent(grants: Mapping[str, str], servers: tuple[str, ...] = ("tickets",)) -> PermissionGrantWrite:
    return PermissionGrantWrite(
        permission={"mcp_servers": list(servers)},
        grants=grants,
        reachable=frozenset(servers),
        config_profiles={"config-server": (StaticAuthProfile(id="Deploy", auth_type=MCPAuth.bearer_token),)},
    )


def _stored(url: str, owner_id: str = _KEY) -> tuple[object, ...] | None:
    with psycopg.connect(url) as db:
        return db.execute(
            'SELECT p.mcp_auth_profiles, p.mcp_auth_profiles IS NULL, p.mcp_servers FROM "LiteLLM_VerificationToken" o '
            'LEFT JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE o.token = %s',
            (owner_id,),
        ).fetchone()


def _scalars(url: str, query: str) -> tuple[object, ...]:
    with psycopg.connect(url) as db:
        return tuple(row[0] for row in db.execute(query).fetchall())


_Written: TypeAlias = (
    GrantsWritten | NothingWritten | GrantError | StoredProfileGrantError | OwnerMissing | GrantPermissionChanged
)


async def _write(
    prisma: "Prisma", intent: PermissionGrantWrite, *, lock_wait: timedelta = GRANT_LOCK_WAIT
) -> _Written | str:
    try:
        async with prisma.tx(timeout=lock_wait + GRANT_TX_MARGIN) as tx:
            await bounded_lock_wait(tx, lock_wait)
            return await write_grants_in(tx, intent, _owner())
    except Exception as error:
        if is_lock_contention(error):
            return _BUSY
        raise


@pytest.mark.asyncio
async def test_canonical_grants_are_committed_and_linked(prisma: "Prisma", database_url: str) -> None:
    result: Final = await _write(
        prisma, _intent({"tickets": "READER", "config-server": "deploy"}, ("tickets", "config-server"))
    )
    canonical: Final = {"tickets": "Reader", "config-server": "Deploy"}
    assert isinstance(result, GrantsWritten)
    assert dict(result.grants) == canonical
    assert _stored(database_url) == (canonical, False, ["tickets", "config-server"])


@pytest.mark.asyncio
async def test_an_empty_grant_map_is_stored_as_null(prisma: "Prisma", database_url: str) -> None:
    await _write(prisma, _intent({"tickets": "Writer"}))
    result: Final = await _write(prisma, _intent({}))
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
    prisma: "Prisma", database_url: str, grants: Mapping[str, str], servers: tuple[str, ...], refusal: object
) -> None:
    result: Final = await _write(prisma, _intent(grants, servers=servers))
    assert result == refusal
    assert _stored(database_url) == (None, True, None)


@pytest.mark.asyncio
async def test_a_missing_owner_is_refused(prisma: "Prisma", database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute('DELETE FROM "LiteLLM_VerificationToken"')
    result: Final = await _write(prisma, _intent({"tickets": "Reader"}))
    assert result == OwnerMissing(GrantOwner("key", _KEY))
    with psycopg.connect(database_url) as db:
        assert db.execute('SELECT count(*) FROM "LiteLLM_ObjectPermissionTable"').fetchone() == (0,)


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [{"tickets": "Writer"}, {}])
async def test_a_held_server_lock_reports_busy_and_writes_nothing(
    prisma: "Prisma", database_url: str, grants: Mapping[str, str]
) -> None:
    await _write(prisma, _intent({"tickets": "Reader"}))
    with psycopg.connect(database_url) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', ("tickets",))
        result: Final = await _write(prisma, _intent(grants), lock_wait=timedelta(milliseconds=200))
    assert result == _BUSY
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["tickets"])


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
    column, value = change
    with psycopg.connect(database_url) as removal:
        removal.execute(
            f'UPDATE "LiteLLM_MCPServerTable" SET {column} = %s::{"jsonb" if column == "additional_auth" else "text"} '
            "WHERE server_id = %s",
            (value, "tickets"),
        )
        grant: Final = asyncio.create_task(_write(prisma, _intent({"tickets": "Writer"})))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)
        removal.commit()
    assert await grant == refusal
    assert _stored(database_url) == (None, True, None)


@pytest.mark.asyncio
async def test_unreadable_stored_profiles_grant_only_the_default_credential(
    prisma: "Prisma", database_url: str
) -> None:
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute("""UPDATE "LiteLLM_MCPServerTable" SET additional_auth = '{"Reader": {}}'::jsonb""")
    refused: Final = await _write(prisma, _intent({"tickets": "Reader"}))
    granted: Final = await _write(prisma, _intent({"tickets": "DEFAULT"}))
    assert refused == UnknownProfile("tickets", "Reader")
    assert isinstance(granted, GrantsWritten)
    assert _stored(database_url) == ({"tickets": "default"}, False, ["tickets"])


def _key_update(url: str, object_permission_id: str) -> None:
    with psycopg.connect(url) as db:
        db.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_servers = %s WHERE object_permission_id = %s',
            (["config-server"], object_permission_id),
        )
        db.execute('UPDATE "LiteLLM_VerificationToken" SET key_alias = %s', ("billing",))


class _ParkAfterFirstRowLock:
    def __init__(self, tx: "Prisma") -> None:
        self.tx: Final = tx
        self.parked: Final = asyncio.Event()
        self.resume: Final = asyncio.Event()

    def __getattr__(self, name: str) -> object:
        return getattr(self.tx, name)

    async def query_raw(self, query: str, *args: object) -> object:
        rows: Final = await self.tx.query_raw(query, *args)
        if "FOR UPDATE" in query and not self.parked.is_set():
            self.parked.set()
            await self.resume.wait()
        return rows


@pytest.mark.asyncio
async def test_a_grant_waiting_on_a_key_update_commits_after_it(prisma: "Prisma", database_url: str) -> None:
    first: Final = await _write(prisma, _intent({"tickets": "Reader"}))
    assert isinstance(first, GrantsWritten)
    with psycopg.connect(database_url) as key_update:
        key_update.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_servers = %s WHERE object_permission_id = %s',
            (["config-server"], first.object_permission_id),
        )
        grant: Final = asyncio.create_task(_write(prisma, _intent({"tickets": "Writer"})))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)
        await asyncio.to_thread(
            key_update.execute, 'UPDATE "LiteLLM_VerificationToken" SET key_alias = %s', ("billing",)
        )
    written: Final = await grant
    assert isinstance(written, GrantsWritten)
    assert _stored(database_url) == ({"tickets": "Writer"}, False, ["tickets"])
    assert _scalars(database_url, 'SELECT key_alias FROM "LiteLLM_VerificationToken"') == ("billing",)


@pytest.mark.asyncio
async def test_a_key_update_waiting_on_a_grant_write_is_not_aborted(prisma: "Prisma", database_url: str) -> None:
    first: Final = await _write(prisma, _intent({"tickets": "Reader"}))
    assert isinstance(first, GrantsWritten)
    async with prisma.tx() as tx:
        parked: Final = _ParkAfterFirstRowLock(tx)
        grant: Final = asyncio.create_task(write_grants_in(parked, _intent({"tickets": "Writer"}), _owner()))  # pyright: ignore[reportArgumentType]  # the parking wrapper forwards the transaction calls the write makes
        await parked.parked.wait()
        key_update: Final = asyncio.create_task(
            asyncio.to_thread(_key_update, database_url, first.object_permission_id)
        )
        await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)
        parked.resume.set()
        written: Final = await grant
    await key_update
    assert isinstance(written, GrantsWritten)
    assert _stored(database_url) == ({"tickets": "Writer"}, False, ["config-server"])
    assert _scalars(database_url, 'SELECT key_alias FROM "LiteLLM_VerificationToken"') == ("billing",)


@pytest.mark.asyncio
async def test_a_deadlock_with_a_writer_that_locks_the_owner_first_reports_busy(
    prisma: "Prisma", database_url: str
) -> None:
    first: Final = await _write(prisma, _intent({"tickets": "Reader"}))
    assert isinstance(first, GrantsWritten)
    with psycopg.connect(database_url) as writer:
        writer.execute('UPDATE "LiteLLM_VerificationToken" SET key_alias = %s', ("billing",))
        grant: Final = asyncio.create_task(_write(prisma, _intent({"tickets": "Writer"})))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)
        await asyncio.to_thread(
            writer.execute,
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_servers = %s WHERE object_permission_id = %s',
            (["config-server"], first.object_permission_id),
        )
    assert await grant == _BUSY
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["config-server"])
    assert _scalars(database_url, 'SELECT key_alias FROM "LiteLLM_VerificationToken"') == ("billing",)


@pytest.mark.asyncio
async def test_a_grant_whose_owner_is_relinked_while_it_waits_writes_nothing(
    prisma: "Prisma", database_url: str
) -> None:
    first: Final = await _write(prisma, _intent({"tickets": "Reader"}))
    assert isinstance(first, GrantsWritten)
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute('INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id) VALUES (%s)', ("relinked",))
    async with prisma.tx() as tx:
        parked: Final = _ParkAfterFirstRowLock(tx)
        grant: Final = asyncio.create_task(write_grants_in(parked, _intent({"tickets": "Writer"}), _owner()))  # pyright: ignore[reportArgumentType]  # the parking wrapper forwards the transaction calls the write makes
        await parked.parked.wait()
        with psycopg.connect(database_url, autocommit=True) as db:
            await asyncio.to_thread(
                db.execute, 'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s', ("relinked",)
            )
        parked.resume.set()
        result: Final = await grant
    assert result == GrantPermissionChanged()
    assert _stored(database_url) == (None, True, [])
    assert _scalars(database_url, 'SELECT mcp_auth_profiles FROM "LiteLLM_ObjectPermissionTable" ORDER BY 1') == (
        {"tickets": "Reader"},
        None,
    )


@pytest.mark.asyncio
async def test_a_refusal_inside_a_caller_transaction_writes_nothing_and_the_transaction_commits_the_rest(
    prisma: "Prisma", database_url: str
) -> None:
    await _write(prisma, _intent({"tickets": "Reader"}))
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


async def _insert_and_abort(prisma: "Prisma", grants: Mapping[str, str]) -> None:
    async with prisma.tx() as tx:
        await _insert_key(tx, None)
        await write_grants_in(tx, _intent(grants), NewOwner())
        raise _CallerAborted


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [{"tickets": "READER"}, {"tickets": "Admin"}])
async def test_an_aborted_caller_transaction_keeps_no_owner_and_no_grants(
    prisma: "Prisma", database_url: str, grants: Mapping[str, str]
) -> None:
    with pytest.raises(_CallerAborted):
        await _insert_and_abort(prisma, grants)
    assert _stored(database_url, owner_id="new-key") is None
    assert _scalars(database_url, 'SELECT count(*) FROM "LiteLLM_ObjectPermissionTable"') == (0,)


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
    result: Final = await _write(
        prisma,
        PermissionGrantWrite(
            permission={"mcp_servers": ["tickets"]},
            grants={},
            reachable={"tickets"},
            config_profiles={},
            keep_stored=True,
        ),
    )
    assert result is StoredProfileGrantError.UNREADABLE


@pytest.mark.asyncio
async def test_locked_db_server_profiles_override_config_profiles(prisma: "Prisma", database_url: str) -> None:
    stale_config: Final = {"tickets": (StaticAuthProfile(id="ConfigOnly", auth_type=MCPAuth.bearer_token),)}
    refused: Final = await _write(
        prisma,
        PermissionGrantWrite(
            permission={"mcp_servers": ["tickets"]},
            grants={"tickets": "ConfigOnly"},
            reachable={"tickets"},
            config_profiles=stale_config,
        ),
    )
    assert refused == UnknownProfile("tickets", "ConfigOnly")
    assert _stored(database_url) == (None, True, None)

    accepted: Final = await _write(
        prisma,
        PermissionGrantWrite(
            permission={"mcp_servers": ["tickets"]},
            grants={"tickets": "reader"},
            reachable={"tickets"},
            config_profiles=stale_config,
        ),
    )
    assert isinstance(accepted, GrantsWritten)
    assert accepted.grants == {"tickets": "Reader"}


@pytest.mark.asyncio
async def test_noop_keep_stored_without_permission_writes_nothing(prisma: "Prisma", database_url: str) -> None:
    result: Final = await _write(
        prisma,
        PermissionGrantWrite(permission={}, grants={}, reachable=frozenset(), config_profiles={}, keep_stored=True),
    )
    assert result == NothingWritten()
    assert _stored(database_url) == (None, True, None)


@pytest.mark.asyncio
async def test_noop_keep_stored_for_a_new_owner_writes_no_permission_row(prisma: "Prisma", database_url: str) -> None:
    async with prisma.tx() as tx:
        result: Final = await write_grants_in(
            tx,
            PermissionGrantWrite(permission={}, grants={}, reachable=frozenset(), config_profiles={}, keep_stored=True),
            NewOwner(),
        )
    assert result == NothingWritten()
    assert _scalars(database_url, 'SELECT count(*) FROM "LiteLLM_ObjectPermissionTable"') == (0,)


@pytest.mark.asyncio
async def test_a_kept_grant_outside_the_new_reach_is_refused(prisma: "Prisma", database_url: str) -> None:
    await _write(prisma, _intent({"tickets": "Reader"}))
    result: Final = await _write(
        prisma,
        PermissionGrantWrite(
            permission={"mcp_servers": ["config-server"]},
            grants={},
            reachable=frozenset({"config-server"}),
            config_profiles={},
            keep_stored=True,
        ),
    )
    assert result == UnreachableServer("tickets")
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["tickets"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("statement", "refusal"),
    [
        (
            """UPDATE "LiteLLM_MCPServerTable" SET additional_auth = '[{"id":"Writer","auth_type":"bearer_token"}]'""",
            UnknownProfile("tickets", "Reader"),
        ),
        ('DELETE FROM "LiteLLM_MCPServerTable"', UnknownServer("tickets")),
        ("""UPDATE "LiteLLM_MCPServerTable" SET approval_status = 'rejected'""", UnknownServer("tickets")),
    ],
    ids=["removed-profile", "deleted-server", "rejected-server"],
)
async def test_a_reach_edit_with_an_unavailable_kept_grant_is_refused(
    prisma: "Prisma", database_url: str, statement: LiteralString, refusal: GrantError
) -> None:
    await _write(prisma, _intent({"tickets": "Reader"}))
    edit: Final = replace(_intent({}, ("tickets", "config-server")), keep_stored=True)
    with psycopg.connect(database_url) as db:
        db.execute(statement)
        result: Final = asyncio.create_task(_write(prisma, edit))
        await asyncio.to_thread(eventually, lambda: _lock_waiters(database_url), lambda waiting: waiting == 1)

    assert await result == refusal
    assert _stored(database_url) == ({"tickets": "Reader"}, False, ["tickets"])


@pytest.mark.asyncio
async def test_a_reach_edit_with_an_ambiguous_kept_grant_is_refused(prisma: "Prisma", database_url: str) -> None:
    await _write(prisma, _intent({"config-server": "Deploy"}, ("config-server",)))
    edit: Final = _intent({}, ("config-server", "tickets"))
    conflicting: Final = StaticAuthProfile(id="deploy", auth_type=MCPAuth.bearer_token)
    result: Final = await _write(
        prisma,
        replace(
            edit,
            config_profiles={"config-server": (*edit.config_profiles["config-server"], conflicting)},
            keep_stored=True,
        ),
    )

    assert result == AmbiguousProfile("config-server", "Deploy")
    assert _stored(database_url) == ({"config-server": "Deploy"}, False, ["config-server"])


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["rEaDeR", "DeFaUlT"])
async def test_a_reach_edit_preserves_the_stored_grant_spelling(
    prisma: "Prisma", database_url: str, profile: str
) -> None:
    await _write(prisma, _intent({"tickets": "Reader"}))
    stored: Final = {"tickets": profile}
    with psycopg.connect(database_url, autocommit=True) as db:
        db.execute('UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb', (json.dumps(stored),))

    result: Final = await _write(prisma, replace(_intent({}, ("tickets", "config-server")), keep_stored=True))

    assert isinstance(result, GrantsWritten)
    assert result.grants == stored
    assert _stored(database_url) == (stored, False, ["tickets", "config-server"])


@pytest.mark.asyncio
async def test_grant_only_update_with_empty_permission_updates_existing_row(
    prisma: "Prisma", database_url: str
) -> None:
    first: Final = await _write(prisma, _intent({"tickets": "Reader"}))
    assert isinstance(first, GrantsWritten)

    second: Final = await _write(
        prisma,
        PermissionGrantWrite(permission={}, grants={"tickets": "Writer"}, reachable={"tickets"}, config_profiles={}),
    )
    assert isinstance(second, GrantsWritten)
    assert second.object_permission_id == first.object_permission_id
    assert second.grants == {"tickets": "Writer"}
    assert _stored(database_url) == ({"tickets": "Writer"}, False, ["tickets"])
