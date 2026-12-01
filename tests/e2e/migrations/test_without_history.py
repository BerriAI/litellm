from contextlib import ExitStack
from dataclasses import replace
from typing import Final, Literal

import pytest
from e2e_metadata import Domain, Subject, meta

from .checks import COMPLETE, assert_completed, assert_original_proof, confirmed_history, start_replicas
from .containers import Containers, failed, ready, seeded
from .database import Database, Databases

pytestmark: Final = [pytest.mark.e2e, pytest.mark.migration_startup]


class TestDatabasesWithoutHistory:
    @pytest.mark.parametrize("empty_ledger", (False, True), ids=("missing-ledger", "empty-ledger"))
    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_tables_without_history_stop_startup_until_an_operator_baselines_them(
        self, containers: Containers, database: Database, empty_ledger: bool
    ) -> None:
        tokens: Final = database.query('SELECT token FROM "LiteLLM_VerificationToken" ORDER BY token')
        database.execute("TRUNCATE _prisma_migrations" if empty_ledger else "DROP TABLE _prisma_migrations")
        with containers.start(database) as replica:
            failed((replica,), "LiteLLM no longer baselines a database on its own")
        assert database.query('SELECT token FROM "LiteLLM_VerificationToken" ORDER BY token') == tokens
        if empty_ledger:
            assert database.query("SELECT count(*) FROM _prisma_migrations") == ((0,),)
        else:
            assert not database.exists("_prisma_migrations")

    @pytest.mark.parametrize("scenario", ("upgrade", "recovery"))
    @meta(
        Subject(
            domain=Domain.DB,
        )
    )
    def test_non_default_schema(
        self, containers: Containers, databases: Databases, scenario: Literal["upgrade", "recovery"]
    ) -> None:
        with databases.create(schema="migration tenant") as database:
            with containers.start(database) as seed:
                seeded(seed, database)
            match scenario:
                case "upgrade":
                    with ExitStack() as stack:
                        ready(start_replicas(stack, containers, database, (COMPLETE,)), database)
                    assert_completed(database)
                case "recovery":
                    original: Final = confirmed_history(database)
                    with ExitStack() as stack:
                        ready(start_replicas(stack, containers, database, (COMPLETE,)), database)
                    assert_original_proof(database, original, True)
            public: Final = replace(database, schema="public")
            assert not public.exists("_prisma_migrations")
            assert not public.exists('"LiteLLM_VerificationToken"')
