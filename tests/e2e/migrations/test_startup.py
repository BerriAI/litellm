from contextlib import ExitStack
from typing import Final

import pytest

from .checks import (
    COMPLETE,
    FATAL,
    GATED,
    GATED_WITH_SHORT_LOCK_TIMEOUT,
    assert_completed,
    assert_completed_after_lock_timeouts,
    blocked_through_two_retries,
    rolled_back_by_another_replica,
    start_replicas,
)
from .containers import Containers, failed, ready, until
from .database import COORDINATOR_LOCK, PRISMA_LOCK, Database, Databases, restricted_user
from .startup_models import Migration
from e2e_metadata import Domain, Subject, meta

pytestmark: Final = [pytest.mark.e2e, pytest.mark.migration_startup]
BOOT_SECONDS: Final = 300


class TestMigrationStartup:
    @pytest.mark.parametrize("replicas,v2", ((1, True), (3, True), (1, False)))
    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_fresh_database(self, containers: Containers, databases: Databases, replicas: int, v2: bool) -> None:
        with databases.create() as database, ExitStack() as stack:
            ready(tuple(stack.enter_context(containers.start(database, v2=v2)) for _ in range(replicas)), database)
            assert database.query(
                "SELECT count(*) FROM _prisma_migrations WHERE finished_at IS NULL AND rolled_back_at IS NULL"
            ) == ((0,),)
            assert database.query("SELECT count(*) > 0 FROM _prisma_migrations") == ((True,),)

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_concurrent_upgrade(self, containers: Containers, database: Database) -> None:
        with ExitStack() as stack:
            ready(start_replicas(stack, containers, database, (COMPLETE,)), database)
            assert_completed(database)

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_waiters_retry_lock_timeouts_until_contention_clears(
        self, containers: Containers, database: Database
    ) -> None:
        with ExitStack() as stack:
            with database.lock():
                with database.lock(PRISMA_LOCK):
                    replicas: Final = start_replicas(stack, containers, database, (GATED,))
                    until(
                        "every replica waiting for the Prisma migration lock",
                        lambda: all("Waiting for the Prisma migration lock" in replica.logs() for replica in replicas),
                        BOOT_SECONDS,
                    )
                rolled_back_by_another_replica(database, replicas)
                blocked_through_two_retries(database, replicas)
            ready(replicas, database)
            assert_completed_after_lock_timeouts(database, GATED)

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_replicas_joining_mid_migration_retry_lock_timeouts_until_contention_clears(
        self, containers: Containers, database: Database
    ) -> None:
        with ExitStack() as stack:
            with database.lock():
                first: Final = start_replicas(stack, containers, database, (GATED,), count=1)
                until(
                    "the first replica's migration lock timeout",
                    lambda: "timed out waiting for a table lock" in first[0].logs(),
                )
                with database.lock(PRISMA_LOCK):
                    joiners: Final = start_replicas(stack, containers, database, (GATED,), count=2)
                    until(
                        "both joining replicas waiting for the Prisma migration lock",
                        lambda: all("Waiting for the Prisma migration lock" in replica.logs() for replica in joiners),
                        BOOT_SECONDS,
                    )
                replicas: Final = first + joiners
                blocked_through_two_retries(database, replicas)
            ready(replicas, database)
            assert_completed_after_lock_timeouts(database, GATED)

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_lock_deadline_then_restart(self, containers: Containers, database: Database) -> None:
        history: Final = database.history()
        with database.lock(PRISMA_LOCK):
            with containers.start(
                database, (COMPLETE,), environment={"LITELLM_MIGRATION_LOCK_TIMEOUT": "12"}
            ) as replica:
                until("Prisma lock contention", lambda: "Waiting for the Prisma migration lock" in replica.logs())
                failed((replica,), "Timed out waiting for another Prisma migration")
                assert database.holders(COORDINATOR_LOCK) == ()
                assert database.history() == history
                assert not database.exists("migration_effect")
        with containers.start(database, (COMPLETE,)) as restarted:
            ready((restarted,), database)
            assert_completed(database)

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_lock_timeout_exhaustion_then_restart(self, containers: Containers, database: Database) -> None:
        with database.lock():
            with containers.start(database, (GATED_WITH_SHORT_LOCK_TIMEOUT,)) as replica:
                until("owner blocked in migration SQL", lambda: bool(database.blocked()))
                failed((replica,), "attempts that made no progress")
            assert not database.exists("migration_effect")
            assert database.query(
                "SELECT count(*) FROM _prisma_migrations WHERE migration_name = %s AND finished_at IS NOT NULL",
                (GATED_WITH_SHORT_LOCK_TIMEOUT.name,),
            ) == ((0,),)
        with containers.start(database, (GATED_WITH_SHORT_LOCK_TIMEOUT,)) as restarted:
            ready((restarted,), database)
        assert_completed_after_lock_timeouts(database, GATED_WITH_SHORT_LOCK_TIMEOUT)

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_fatal_sql(self, containers: Containers, database: Database) -> None:
        with ExitStack() as stack:
            replicas: Final = start_replicas(stack, containers, database, (FATAL,))
            failed(replicas, COMPLETE.name)
            assert database.query(
                'SELECT count(*) FROM _prisma_migrations WHERE migration_name = %s AND logs LIKE '
                '%s AND finished_at IS NULL',
                (COMPLETE.name, "%MIGRATION_TEST_FATAL%"),
            ) == ((1,),)

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_duplicate_object_does_not_hide_incomplete_sql(self, containers: Containers, database: Database) -> None:
        database.execute(
            "CREATE TABLE migration_existing (id int PRIMARY KEY); INSERT INTO migration_existing VALUES (42)"
        )
        migration: Final = Migration(
            COMPLETE.name, "CREATE TABLE migration_existing (id int PRIMARY KEY); " + COMPLETE.script
        )
        with ExitStack() as stack:
            failed(start_replicas(stack, containers, database, (migration,)), COMPLETE.name)
            assert not database.exists("migration_effect")
            assert database.query("SELECT id FROM migration_existing") == ((42,),)
            assert database.query(
                "SELECT finished_at IS NULL FROM _prisma_migrations WHERE migration_name = %s", (COMPLETE.name,)
            ) == ((True,),)

    @pytest.mark.parametrize("v2", (True, False))
    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_restart_preserves_history_and_data(self, containers: Containers, database: Database, v2: bool) -> None:
        history: Final = database.history()
        before: Final = database.query('SELECT token FROM "LiteLLM_VerificationToken" ORDER BY token')
        for _ in range(2):
            with containers.start(database, v2=v2) as replica:
                ready((replica,), database)
        assert database.history() == history
        assert set(before).issubset(database.query('SELECT token FROM "LiteLLM_VerificationToken" ORDER BY token'))

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_disabled_migrations(self, containers: Containers, database: Database) -> None:
        history: Final = database.history()
        with containers.start(database, (FATAL,), disabled=True) as replica:
            ready((replica,), database)
        assert database.history() == history

    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_insufficient_privileges(self, containers: Containers, database: Database) -> None:
        history: Final = database.history()
        with restricted_user(database) as limited:
            with containers.start(limited, (COMPLETE,)) as replica:
                failed((replica,), "permission denied")
        assert database.history() == history
        assert not database.exists("migration_effect")
