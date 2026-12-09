import hashlib
import re
from collections.abc import Callable
from contextlib import ExitStack
from typing import Final
from uuid import uuid4

from e2e_metadata import step
from psycopg import sql

from .containers import Containers, Replica, assert_contending, failed, until, waiting
from .database import COORDINATOR_LOCK, GATE_KEY, PRISMA_LOCK, Database
from .startup_models import Migration

COMPLETE_SQL: Final = "CREATE TABLE migration_effect (id int PRIMARY KEY); INSERT INTO migration_effect VALUES (1);"
COMPLETE: Final = Migration("20990101000000_startup_test", COMPLETE_SQL)
NEXT: Final = Migration(
    "20990102000000_next_test",
    "CREATE TABLE migration_next (id int PRIMARY KEY); INSERT INTO migration_next VALUES (2);",
)
FATAL: Final = Migration(COMPLETE.name, "DO $$ BEGIN RAISE EXCEPTION 'MIGRATION_TEST_FATAL'; END $$;")
_GATED_SQL: Final = (
    f"SELECT pg_advisory_lock({GATE_KEY}); {COMPLETE.script} SELECT pg_advisory_unlock({GATE_KEY});"
)
GATED: Final = Migration(COMPLETE.name, f"SET LOCAL lock_timeout = '10s';\n{_GATED_SQL}")
GATED_WITH_SHORT_LOCK_TIMEOUT: Final = Migration(COMPLETE.name, f"SET LOCAL lock_timeout = '2s';\n{_GATED_SQL}")
RETRY: Final = re.compile(
    "timed out waiting for a table lock|was already rolled back or completed by a concurrent migrate deploy"
)
LOCKED: Final = "Acquired the Prisma migration lock"
RECOVERING: Final = "Waiting for the v2 migration coordinator lock"
ROLLED_BACK: Final = "timed out waiting for a table lock, rolling its ledger row back and retrying"


@step("Start {count} proxy containers on the test database")
def start_replicas(
    stack: ExitStack, containers: Containers, database: Database, migrations: tuple[Migration, ...] = (), count: int = 3
) -> tuple[Replica, ...]:
    return tuple(stack.enter_context(containers.start(database, migrations)) for _ in range(count))


def _contending_until(description: str, replicas: tuple[Replica, ...], condition: Callable[[], bool]) -> None:
    def contending() -> bool:
        assert_contending(replicas)
        return condition()

    until(description, contending)


@step("Pause the first proxy container to fail a migration attempt, so another one rolls that attempt back")
def rolled_back_by_another_replica(database: Database, replicas: tuple[Replica, ...]) -> None:
    _contending_until(
        "a replica taking the Prisma migration lock",
        replicas,
        lambda: any(LOCKED in replica.logs() for replica in replicas),
    )
    owner: Final = next(replica for replica in replicas if LOCKED in replica.logs())
    others: Final = tuple(replica for replica in replicas if replica is not owner)
    with ExitStack() as pause:
        with database.lock(COORDINATOR_LOCK):
            _contending_until("that replica's failed attempt", replicas, lambda: RECOVERING in owner.logs())
            pause.enter_context(owner.paused())
        _contending_until(
            "another replica rolling back the paused replica's attempt",
            replicas,
            lambda: any(ROLLED_BACK in replica.logs() for replica in others),
        )


def _relocked_after_two_retries(replica: Replica) -> bool:
    logs: Final = replica.logs()
    retries: Final = tuple(match.end() for match in RETRY.finditer(logs))
    return len(retries) >= 2 and LOCKED in logs[retries[1] :]


@step("Keep the migration blocked until a proxy container retries twice, then hold the Prisma lock for 20s")
def blocked_through_two_retries(database: Database, replicas: tuple[Replica, ...]) -> None:
    _contending_until(
        "a replica taking the Prisma migration lock again after its second retry",
        replicas,
        lambda: any(_relocked_after_two_retries(replica) for replica in replicas),
    )
    with database.lock(PRISMA_LOCK, wait_seconds=120):
        waiting(replicas, 20)


@step("Check that the migration {migration.name} ran exactly once")
def assert_completed(database: Database, migration: Migration = COMPLETE) -> None:
    assert database.query(
        'SELECT finished_at IS NOT NULL, rolled_back_at IS NULL, applied_steps_count FROM '
        '_prisma_migrations WHERE migration_name = %s',
        (migration.name,),
    ) == ((True, True, 1),), "Expected exactly one successful SQL execution"
    assert database.query("SELECT id FROM migration_effect") == ((1,),)


@step("Check that migration {migration.name} rolled back lock timeouts and completed exactly once")
def assert_completed_after_lock_timeouts(database: Database, migration: Migration) -> None:
    rows: Final = database.query(
        "SELECT finished_at IS NOT NULL, rolled_back_at IS NOT NULL, applied_steps_count FROM "
        "_prisma_migrations WHERE migration_name = %s ORDER BY started_at",
        (migration.name,),
    )
    finished: Final = tuple(row for row in rows if row[0])
    rolled_back: Final = tuple(row for row in rows if row[1])
    assert finished == ((True, False, 1),), "Expected exactly one completed migration attempt"
    assert rolled_back and all(row == (False, True, 0) for row in rolled_back), (
        "Expected every failed migration attempt to be rolled back"
    )
    assert all(is_finished != is_rolled_back for is_finished, is_rolled_back, _ in rows), (
        "Expected every migration attempt to be either completed or rolled back"
    )
    assert database.query("SELECT id FROM migration_effect") == ((1,),)


@step("Apply the test migration by hand and record it in _prisma_migrations")
def confirmed_history(database: Database) -> str:
    database.execute(COMPLETE_SQL)
    row_id: Final = str(uuid4())
    database.execute(
        "INSERT INTO _prisma_migrations (id, migration_name, checksum, applied_steps_count) VALUES (%s, %s, %s, 1)",
        (row_id, COMPLETE.name, hashlib.sha256(COMPLETE.script.encode()).hexdigest()),
    )
    return row_id


@step("Check that the original _prisma_migrations row and its effect survived, with the row marked finished: {finished}")
def assert_original_proof(database: Database, row_id: str, finished: bool) -> None:
    assert database.query(
        'SELECT id, applied_steps_count, finished_at IS NOT NULL, rolled_back_at IS NULL FROM '
        '_prisma_migrations WHERE migration_name = %s',
        (COMPLETE.name,),
    ) == ((row_id, 1, finished, True),), "Recovery lost or replaced the original durable SQL proof"
    assert database.query("SELECT id FROM migration_effect") == ((1,),)


@step("Install a trigger that pauses the migration before it is marked finished")
def pause_completion(database: Database) -> None:
    database.execute(
        sql.SQL(
            "CREATE FUNCTION migration_pause() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
            "IF NEW.migration_name = {name} AND NEW.finished_at IS NOT NULL THEN "
            "PERFORM pg_advisory_lock({gate}); PERFORM pg_advisory_unlock({gate}); END IF; RETURN NEW; END $$; "
            'CREATE TRIGGER migration_pause BEFORE UPDATE ON _prisma_migrations FOR EACH ROW '
            'EXECUTE FUNCTION migration_pause()'
        ).format(name=sql.Literal(COMPLETE.name), gate=sql.Literal(GATE_KEY))
    )


@step(
    "Start a proxy container on the migration and kill it at its crash point, "
    "with the migration SQL committed: {after_commit}"
)
def interrupt_owner(
    containers: Containers, database: Database, after_commit: bool, *, stop_database_session: bool = True
) -> None:
    if after_commit:
        pause_completion(database)
    with database.lock():
        with containers.start(database, (COMPLETE if after_commit else GATED,)) as owner:
            until("migration at the intended crash boundary", lambda: bool(database.blocked()))
            assert database.exists("migration_effect") == after_commit
            assert database.query(
                "SELECT finished_at IS NULL FROM _prisma_migrations WHERE migration_name = %s", (COMPLETE.name,)
            ) == ((True,),)
            blocked: Final = database.blocked()
            assert len(blocked) == 1
            backend: Final = blocked[0][0]
            assert owner.state().Running
            owner.kill()
            assert owner.state().ExitCode == 137
            if stop_database_session:
                database.query("SELECT pg_terminate_backend(%s)", (backend,))
                until(
                    "terminated migration backend released",
                    lambda: not database.query("SELECT pid FROM pg_stat_activity WHERE pid = %s", (backend,)),
                )
                assert database.query(
                    "SELECT finished_at IS NULL, applied_steps_count FROM _prisma_migrations WHERE migration_name = %s",
                    (COMPLETE.name,),
                ) == ((True, int(after_commit)),)
                assert database.exists("migration_effect") == after_commit
    if not stop_database_session:
        until(
            "database backend noticed container death",
            lambda: not database.query("SELECT pid FROM pg_stat_activity WHERE pid = %s", (backend,)),
            60,
        )


@step("Wait for every proxy container to refuse an unconfirmed migration and log recovery guidance")
def unconfirmed(replicas: tuple[Replica, ...], database: Database) -> None:
    failed(replicas, "Migration completion could not be verified")
    started: Final = str(
        database.query(
            "SELECT to_char(started_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') FROM "
            '_prisma_migrations WHERE migration_name = %s',
            (COMPLETE.name,),
        )[0][0]
    )
    for replica in replicas:
        assert_guidance(replica.logs(), started)


def assert_guidance(log: str, started: str) -> None:
    for detail in (
        COMPLETE.name,
        started,
        "cannot determine whether its SQL committed",
        "_prisma_migrations",
        "migration.sql",
        "Only after verifying every migration change is present",
        "prisma migrate resolve --applied <migration_name>",
        "Only after verifying no migration changes remain",
        "prisma migrate resolve --rolled-back <migration_name>",
        "leave migration history unchanged",
        "Repeated restarts alone",
    ):
        assert detail in log, f"Missing recovery guidance: {detail}"
