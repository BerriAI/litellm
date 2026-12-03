import asyncio
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio

from litellm.proxy.db.connected_apps import ConnectedAppMembershipDenied, ConnectedAppRepository, PublicKey
from litellm.proxy.utils import PrismaClient
from tests.integration._support.database import scratch_database

if TYPE_CHECKING:
    from prisma import Prisma

_MIGRATION = (
    Path(__file__).resolve().parents[3]
    / "litellm/proxy-extras/litellm_proxy_extras/migrations/20261202000000_connected_apps/migration.sql"
)
_CLIENT = "llmca_client_" + "A" * 43


class Writer:
    def __init__(self, db: "Prisma") -> None:
        self.writer_db = db


@pytest.fixture
def database() -> Iterator[str]:
    with scratch_database("connected_apps") as dsn:
        with psycopg.connect(dsn) as conn:
            conn.execute(
                """CREATE TABLE "LiteLLM_UserTable" (user_id text PRIMARY KEY, teams text[], metadata jsonb, spend float);
                   CREATE TABLE "LiteLLM_TeamTable" (team_id text PRIMARY KEY, members_with_roles jsonb, spend float);
                   CREATE TABLE "LiteLLM_TeamMembership" (user_id text, team_id text, budget_id text, spend float,
                                                          PRIMARY KEY (user_id, team_id));"""
            )
            conn.execute(_MIGRATION.read_text(), prepare=False)
            conn.execute(
                """INSERT INTO "LiteLLM_UserTable" VALUES ('u', ARRAY['t'], '{}', 0);
                   INSERT INTO "LiteLLM_TeamTable" VALUES ('t', '[{"user_id":"u","role":"user"}]', 0);"""
            )
            assert conn.execute('SELECT count(*) FROM "LiteLLM_ConnectedAppGateway"').fetchone() == (0,)
        yield dsn


@pytest_asyncio.fixture(loop_scope="function")
async def repo(database: str) -> AsyncIterator[ConnectedAppRepository]:
    from prisma import Prisma

    db = Prisma(datasource={"url": database})
    await db.connect()
    try:
        repository = ConnectedAppRepository(cast(PrismaClient, Writer(db)))
        assert await repository.register(
            client_id=_CLIENT,
            installation_id=str(uuid4()),
            redirect_uri="https://app.example/callback",
            scopes=["identity:read"],
            team_ids=None,
            allow_personal=False,
            client_auth=PublicKey("assertion", "{}"),
            dpop=PublicKey("dpop", "{}"),
            actor_id="admin",
        )
        yield repository
    finally:
        await db.disconnect()


async def _issue(
    repo: ConnectedAppRepository,
    label: str,
    acquired: asyncio.Event | None = None,
    proceed: asyncio.Event | None = None,
) -> tuple[str, str | None]:
    async with repo.transaction(issuance=True) as tx:
        identity = await repo.lock_identity(tx, _CLIENT, "u", "t")
        if acquired is not None and proceed is not None:
            acquired.set()
            await proceed.wait()
        await tx.execute_raw(
            """INSERT INTO "LiteLLM_ConnectedAppCode"
                 (code_hash, client_id, subject_id, team_incarnation_id, scopes, redirect_uri, issuer, resource,
                  dpop_jkt, pkce_challenge, security_epoch, expires_at)
               VALUES (decode($1, 'hex'), $2, $3::text::uuid, $4::text::uuid, ARRAY['identity:read'], 'https://app.example/callback',
                       'https://gw.example', 'https://gw.example', 'dpop', 'challenge', $5::bigint, now() + interval '1 minute')""",
            sha256(("code:" + label).encode()).hexdigest(),
            _CLIENT,
            identity.subject_id,
            identity.team_incarnation_id,
            identity.security_epoch,
        )
        await tx.execute_raw(
            """INSERT INTO "LiteLLM_ConnectedAppGrant"
                 (grant_id, refresh_hash, client_id, subject_id, team_incarnation_id, scopes, issuer, resource,
                  dpop_jkt, security_epoch, expires_at, idle_expires_at)
               VALUES ($1::text::uuid, decode($2, 'hex'), $3, $4::text::uuid, $5::text::uuid, ARRAY['identity:read'],
                       'https://gw.example', 'https://gw.example', 'dpop', $6::bigint,
                       now() + interval '1 hour', now() + interval '1 hour')""",
            str(uuid4()),
            sha256(("refresh:" + label).encode()).hexdigest(),
            _CLIENT,
            identity.subject_id,
            identity.team_incarnation_id,
            identity.security_epoch,
        )
        return identity.subject_id, identity.team_incarnation_id


def _revocation(conn: psycopg.Connection[tuple[object, ...]]) -> tuple[object, ...] | None:
    return conn.execute(
        """SELECT (SELECT count(*) FROM "LiteLLM_ConnectedAppCode" WHERE invalidated_at IS NOT NULL),
                  (SELECT count(*) FROM "LiteLLM_ConnectedAppGrant" WHERE revoked_at IS NOT NULL),
                  (SELECT authorization_revision FROM "LiteLLM_ConnectedAppGateway")"""
    ).fetchone()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "remove,restore",
    [
        pytest.param(
            "UPDATE \"LiteLLM_UserTable\" SET teams = ARRAY[]::text[] WHERE user_id IN ('u', 'another')",
            "UPDATE \"LiteLLM_UserTable\" SET teams = ARRAY['t']",
            id="user-array-only",
        ),
        pytest.param(
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles = '[{"user_email":"u@example.com","role":"user"}]' """,
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles = '[{"user_id":"u","role":"user"}]' """,
            id="stable-id-roster-loss",
        ),
        pytest.param(
            "DELETE FROM \"LiteLLM_TeamMembership\" WHERE user_id = 'u'",
            "INSERT INTO \"LiteLLM_TeamMembership\" VALUES ('u', 't', NULL, 0)",
            id="optional-row-delete",
        ),
        pytest.param(
            "UPDATE \"LiteLLM_TeamMembership\" SET team_id = 'other'",
            "UPDATE \"LiteLLM_TeamMembership\" SET team_id = 't'",
            id="optional-row-key-change",
        ),
        pytest.param(
            """UPDATE "LiteLLM_UserTable" SET metadata = '{"scim_active": false}' """,
            """UPDATE "LiteLLM_UserTable" SET metadata = '{}' """,
            id="scim-disable",
        ),
    ],
)
async def test_membership_removal_is_atomic_and_rejoin_never_revives(
    database: str, repo: ConnectedAppRepository, remove: str, restore: str
) -> None:
    await _issue(repo, "without-optional-row")
    with psycopg.connect(database) as conn:
        conn.execute("INSERT INTO \"LiteLLM_TeamMembership\" VALUES ('u', 't', NULL, 0)")
        conn.commit()
        assert _revocation(conn) == (0, 0, 1)
        conn.execute(remove)
        assert _revocation(conn) == (1, 1, 2)
        conn.rollback()
        assert _revocation(conn) == (0, 0, 1)
        conn.execute(remove)
        conn.commit()
        conn.execute(restore)
    await _issue(repo, "issued-after-restore")
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_user", [True, False], ids=["user", "team"])
async def test_identity_deletion_cascades_and_new_incarnation_is_distinct(
    database: str, repo: ConnectedAppRepository, delete_user: bool
) -> None:
    prior = await _issue(repo, "before-deletion")
    with psycopg.connect(database) as conn:
        if delete_user:
            conn.execute("DELETE FROM \"LiteLLM_UserTable\" WHERE user_id = 'u'")
            conn.execute("INSERT INTO \"LiteLLM_UserTable\" VALUES ('u', ARRAY['t'], '{}', 0)")
        else:
            conn.execute("DELETE FROM \"LiteLLM_TeamTable\" WHERE team_id = 't'")
            conn.execute("""INSERT INTO "LiteLLM_TeamTable" VALUES ('t', '[{"user_id":"u","role":"user"}]', 0)""")
        assert conn.execute(
            """SELECT (SELECT count(*) FROM "LiteLLM_ConnectedAppCode"),
                      (SELECT count(*) FROM "LiteLLM_ConnectedAppGrant")"""
        ).fetchone() == (0, 0)
        tombstone = conn.execute(
            """SELECT action, subject_id::text, team_incarnation_id::text FROM "LiteLLM_ConnectedAppAudit"
               WHERE action IN ('subject_deleted', 'team_deleted')"""
        ).fetchone()
        assert tombstone == (("subject_deleted", prior[0], None) if delete_user else ("team_deleted", None, prior[1]))
    current = await _issue(repo, "after-deletion")
    assert current != prior
    assert current[1 if delete_user else 0] == prior[1 if delete_user else 0]


@pytest.mark.asyncio
async def test_spend_and_roster_reorder_do_not_change_revision(database: str, repo: ConnectedAppRepository) -> None:
    with psycopg.connect(database) as conn:
        conn.execute(
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles =
               '[{"user_id":"u","role":"user"},{"user_id":"v","role":"user"}]' """
        )
        conn.execute("INSERT INTO \"LiteLLM_TeamMembership\" VALUES ('u', 't', NULL, 0)")
        conn.commit()
        conn.execute('UPDATE "LiteLLM_UserTable" SET spend = 5')
        conn.execute('UPDATE "LiteLLM_TeamTable" SET spend = 5')
        conn.execute('UPDATE "LiteLLM_TeamMembership" SET spend = 5')
        conn.execute(
            """UPDATE "LiteLLM_TeamTable" SET members_with_roles =
               '[{"user_id":"v","role":"user"},{"user_id":"u","role":"user"}]' """
        )
        assert _revocation(conn) == (0, 0, 2)


@pytest.mark.asyncio
async def test_removal_waits_for_issuance_and_revokes_its_code_and_grant(
    database: str, repo: ConnectedAppRepository
) -> None:
    acquired, proceed = asyncio.Event(), asyncio.Event()
    async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
        tasks.create_task(_issue(repo, "racing", acquired, proceed))
        await acquired.wait()
        async with await psycopg.AsyncConnection.connect(database) as conn:
            remove = tasks.create_task(conn.execute('UPDATE "LiteLLM_UserTable" SET teams = ARRAY[]::text[]'))
            async with await psycopg.AsyncConnection.connect(database) as observer:
                while True:
                    status = await observer.execute(
                        "SELECT cardinality(pg_blocking_pids(%s))", (conn.info.backend_pid,)
                    )
                    if await status.fetchone() == (1,):
                        break
            proceed.set()
            await remove
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 1)
    with pytest.raises(ConnectedAppMembershipDenied):
        await _issue(repo, "after-removal")


@pytest.mark.asyncio
async def test_replay_is_logged_unique_namespaced_and_pruned(database: str, repo: ConnectedAppRepository) -> None:
    with psycopg.connect(database) as conn:
        row = conn.execute('SELECT instance_id::text FROM "LiteLLM_ConnectedAppGateway"').fetchone()
        assert row is not None
        gateway = str(row[0])
        assert conn.execute(
            """SELECT relpersistence FROM pg_class WHERE oid = '"LiteLLM_ConnectedAppReplayClaim"'::regclass"""
        ).fetchone() == ("p",)
    expires = datetime.now(timezone.utc) + timedelta(seconds=90)
    digest = sha256(b"test jti").digest()
    claims = await asyncio.gather(
        repo.claim_replay(gateway, "dpop", "key", digest, expires),
        repo.claim_replay(gateway, "dpop", "key", digest, expires),
    )
    assert sorted(claims) == [False, True]
    assert await repo.claim_replay(gateway, "client_assertion", "key", digest, expires)
    assert await repo.claim_replay(gateway, "dpop", "other", digest, expires)
    assert not await repo.claim_replay(gateway, "dpop", "expired", digest, expires - timedelta(minutes=5))
    with psycopg.connect(database) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute("UPDATE \"LiteLLM_ConnectedAppReplayClaim\" SET jti_digest = decode('ff', 'hex')")
        conn.rollback()
        conn.execute('UPDATE "LiteLLM_ConnectedAppReplayClaim" SET expires_at = now()')
    assert await repo.prune_replay(2) == 2
    assert await repo.prune_replay(2) == 1


@pytest.mark.asyncio
async def test_key_overlap_dpop_replacement_and_disable(database: str, repo: ConnectedAppRepository) -> None:
    await _issue(repo, "first-key")
    assert await repo.revise_key(_CLIENT, "client_auth", PublicKey("second", "{}"), "admin") == "ok"
    assert await repo.revise_key(_CLIENT, "client_auth", PublicKey("third", "{}"), "admin") == "conflict"
    assert await repo.revise_key(_CLIENT, "dpop", PublicKey("assertion", "{}"), "admin") == "conflict"
    assert await repo.revise_key(_CLIENT, "dpop", PublicKey("new-proof", "{}"), "admin") == "ok"
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 2)
        assert conn.execute(
            """SELECT jkt, retires_at IS NULL FROM "LiteLLM_ConnectedAppClientKey" ORDER BY jkt"""
        ).fetchall() == [("assertion", False), ("second", True)]
    await repo.disable(_CLIENT, "admin")
    await repo.disable(_CLIENT, "admin")
    assert await repo.revise_key(_CLIENT, "dpop", PublicKey("another", "{}"), "admin") == "not_found"
    with psycopg.connect(database) as conn:
        assert _revocation(conn) == (1, 1, 3)
        assert conn.execute('SELECT action FROM "LiteLLM_ConnectedAppAudit" ORDER BY event_id').fetchall() == [
            ("client_registered",),
            ("client_auth_key_replaced",),
            ("dpop_key_replaced",),
            ("client_disabled",),
        ]
