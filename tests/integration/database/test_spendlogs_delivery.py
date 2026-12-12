import asyncio
import os
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager
from datetime import timedelta
from itertools import chain, count
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.request_log_indexes import (
    REQUEST_LOG_INDEXES,
    RequestLogIndex,
    ensure_request_log_indexes,
)
from prisma import Prisma

from litellm.proxy.db.db_spend_update_writer import lock_teams
from litellm.repositories.accounting_delivery_repository import (
    AccountingDeliveryRepository,
    DeliveryBatchResult,
    DeliveryProjection,
    DrainLock,
    LedgerTransaction,
)
from litellm.repositories.spend_log_insert import spend_log_insert_statement
from tests.integration._support.database import scratch_database

_MIGRATIONS: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
_RUST_DELIVERY_INSERT: Final = (
    Path(__file__).resolve().parents[3]
    / "litellm/rust/crates/repositories/src/spend_log/queries/insert_spend_log_deliveries.sql"
)


@pytest.fixture
def delivery_database(request: pytest.FixtureRequest) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with scratch_database("spendlogs_delivery") as url, psycopg.connect(url, autocommit=True) as connection:
        if getattr(request, "param", "public") == "ledger_tenant":
            connection.execute("CREATE SCHEMA ledger_tenant")
            connection.execute("SET search_path TO ledger_tenant")
        connection.execute((_MIGRATIONS / "20261027000000_add_accounting_ledger_tables/migration.sql").read_text())
        connection.execute("""CREATE TABLE "LiteLLM_SpendLogs" (
            request_id text PRIMARY KEY, call_type text NOT NULL, spend float8 NOT NULL DEFAULT 0,
            status text,
            metadata jsonb DEFAULT '{}', "startTime" timestamp(3) NOT NULL,
            created_at timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at timestamp(3) NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        connection.execute((_MIGRATIONS / "20261103010000_spendlogs_accounting_delivery/migration.sql").read_text())
        yield connection


def _insert(
    connection: psycopg.Connection[tuple[object, ...]], rows: Sequence[Mapping[str, object]], *, ledger: bool = True
) -> None:
    from psycopg.types.json import Jsonb

    statement: Final = spend_log_insert_statement(rows)
    with connection.transaction():
        inserted: Final = {
            row[0] for row in connection.execute(statement[0].replace("$1", "%s"), (statement[1],)).fetchall()
        }
        for row in rows:
            if ledger and row["request_id"] in inserted:
                connection.execute(
                    'INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch) '
                    "VALUES (%s, %s, %s, %s)",
                    (row["request_id"], row["request_id"], Jsonb(dict(row)), row.get("call_type") == "aretrieve_batch"),
                )


def _with_payload(row: Mapping[str, object]) -> Mapping[str, object]:
    return {**row, "accounting_payload": dict(row)}


def _row(request_id: str) -> Mapping[str, object]:
    return {
        "request_id": request_id,
        "call_type": "acompletion",
        "spend": 0.5,
        "startTime": "2026-11-02T12:00:00+00:00",
        "metadata": '{"accounting_savings":{"compression":0.2}}',
    }


@pytest.mark.parametrize("call_type", ["acompletion", "aretrieve_batch"])
@pytest.mark.parametrize("mode", ["local", "url", "disabled"])
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.asyncio
async def test_delivery_first_acceptance_deduplicates_all_storage_modes(
    delivery_database, delivery_client, mode, partitioned, call_type
):
    from types import SimpleNamespace

    from litellm.repositories.spend_logs_repository import SpendLogsRepository

    if partitioned:
        delivery_database.execute('ALTER TABLE "LiteLLM_SpendLogs" RENAME TO spend_template')
        delivery_database.execute(
            'CREATE TABLE "LiteLLM_SpendLogs" (LIKE spend_template INCLUDING DEFAULTS INCLUDING CONSTRAINTS, PRIMARY KEY(request_id, "startTime")) PARTITION BY RANGE ("startTime")'
        )
        delivery_database.execute('CREATE TABLE "LiteLLM_SpendLogs_p20261102" PARTITION OF "LiteLLM_SpendLogs" DEFAULT')
        delivery_database.execute("DROP TABLE spend_template")
    repository = SpendLogsRepository(SimpleNamespace(db=delivery_client, writer_db=delivery_client))
    row = {**_with_payload({**_row("shared"), "call_type": call_type}), "accounting_log_disabled": mode == "disabled"}
    results = await asyncio.gather(
        repository.insert_with_deliveries((row,), write_spend_logs=mode != "url"),
        repository.insert_with_deliveries(
            ({**row, "startTime": "2026-11-03T12:00:00"},), write_spend_logs=mode != "url"
        ),
    )
    assert sorted(results) == [0, 1]
    assert delivery_database.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogs"').fetchone() == (int(mode == "local"),)
    assert delivery_database.execute(
        "SELECT accounting_payload->>'spend', state::text FROM \"LiteLLM_SpendLogDelivery\""
    ).fetchall() == [("0.5", "pending")]
    if partitioned:
        delivery_database.execute('DROP TABLE "LiteLLM_SpendLogs_p20261102"')
    else:
        delivery_database.execute('DELETE FROM "LiteLLM_SpendLogs"')

    async def apply(transaction, deliveries):
        await transaction.execute_raw("UPDATE totals SET spend = spend + $1::float8", float(deliveries[0].row["spend"]))

    worker = AccountingDeliveryRepository(delivery_client)
    assert (await worker.apply_pending(apply)).applied == 1
    assert (await worker.apply_pending(apply)).applied == 0
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5,)


@pytest.mark.parametrize("mode", ["local", "url", "disabled"])
@pytest.mark.asyncio
async def test_duplicate_rows_in_one_flush_keep_first_accounting_payload(delivery_database, delivery_client, mode):
    from types import SimpleNamespace

    from litellm.repositories.spend_logs_repository import SpendLogsRepository

    repository = SpendLogsRepository(SimpleNamespace(db=delivery_client, writer_db=delivery_client))
    first = {**_with_payload(_row("repeated")), "accounting_log_disabled": mode == "disabled"}
    later = {
        **_with_payload({**_row("repeated"), "spend": 9.0, "startTime": "2026-11-03T12:00:00+00:00"}),
        "accounting_log_disabled": mode == "disabled",
    }
    assert await repository.insert_with_deliveries((first, later), write_spend_logs=mode != "url") == 1
    assert delivery_database.execute('SELECT accounting_payload FROM "LiteLLM_SpendLogDelivery"').fetchone() == (
        first["accounting_payload"],
    )
    assert delivery_database.execute('SELECT spend FROM "LiteLLM_SpendLogs"').fetchall() == (
        [(first["spend"],)] if mode == "local" else []
    )


@pytest.mark.parametrize(("legacy_spend", "accepted"), [(0.5, 0), (0.0, 1)])
@pytest.mark.asyncio
async def test_batch_charged_before_the_ledger_is_not_charged_again(
    delivery_database, delivery_client, legacy_spend, accepted
):
    from types import SimpleNamespace

    from litellm.repositories.spend_logs_repository import SpendLogsRepository

    batch: Final = {**_row("batch_legacy"), "call_type": "aretrieve_batch", "status": "success"}
    _insert(delivery_database, ({**batch, "spend": legacy_spend},), ledger=False)
    repository = SpendLogsRepository(SimpleNamespace(db=delivery_client, writer_db=delivery_client))
    assert await repository.insert_with_deliveries((_with_payload({**batch, "spend": 1.0}),)) == accepted
    assert delivery_database.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery"').fetchone() == (accepted,)
    assert delivery_database.execute('SELECT spend FROM "LiteLLM_SpendLogs"').fetchall() == [(legacy_spend,)]


@pytest.mark.parametrize("table", ["LiteLLM_SpendLogs", "LiteLLM_SpendLogDelivery"])
@pytest.mark.asyncio
async def test_transaction_a_rolls_back_payload_and_log_on_failure(delivery_database, delivery_client, table):
    from types import SimpleNamespace

    from prisma.errors import PrismaError
    from psycopg import sql

    from litellm.repositories.spend_logs_repository import SpendLogsRepository

    delivery_database.execute(
        sql.SQL("ALTER TABLE {} ADD CONSTRAINT reject_poison CHECK (request_id <> 'poison')").format(
            sql.Identifier(table)
        )
    )
    repository = SpendLogsRepository(SimpleNamespace(db=delivery_client, writer_db=delivery_client))
    with pytest.raises(PrismaError):
        await repository.insert_with_deliveries(tuple(_with_payload(_row(name)) for name in ("good", "poison")))
    assert delivery_database.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery"').fetchone() == (0,)
    assert delivery_database.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogs"').fetchone() == (0,)


@pytest.mark.asyncio
async def test_worker_rolls_back_destinations_and_parks_only_isolated_failure(
    delivery_database: psycopg.Connection[tuple[object, ...]],
) -> None:
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    client: Final = Prisma(datasource={"url": url})
    delivery_database.execute("CREATE TABLE totals (spend float8 NOT NULL)")
    delivery_database.execute("INSERT INTO totals VALUES (0)")
    _insert(delivery_database, (_row("bad"), _row("good")))

    async def apply(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", sum(float(str(row.row["spend"])) for row in rows)
        )
        if any(row.row["request_id"] == "bad" for row in rows):
            raise ValueError("Invalid projected destination")

    await client.connect()
    try:
        repository: Final = AccountingDeliveryRepository(client)
        failed: Final = await repository.apply_pending(apply, max_attempts=2)
        assert failed.failed == 2
        assert failed.parked == ()
        assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.0,)
        assert delivery_database.execute(
            'SELECT DISTINCT state::text, attempts FROM "LiteLLM_SpendLogDelivery"'
        ).fetchall() == [("pending", 1)]
        delivery_database.execute('UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = CURRENT_TIMESTAMP')
        isolated: Final = await repository.apply_pending(apply, max_attempts=2)
        assert isolated.parked == ("bad",)
        applied: Final = await repository.apply_pending(apply, max_attempts=2)
        assert applied.applied == 1
        assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5,)
        assert delivery_database.execute(
            'SELECT request_id, state::text FROM "LiteLLM_SpendLogDelivery" ORDER BY request_id'
        ).fetchall() == [("bad", "parked"), ("good", "applied")]
        assert (await repository.apply_pending(apply)).applied == 0
    finally:
        await client.disconnect()


@pytest.mark.asyncio
async def test_a_locked_database_defers_new_and_retried_deliveries_for_seconds_without_spending_an_attempt(
    delivery_database, delivery_client
):
    _insert(delivery_database, (_row("new"), _row("retried")))
    delivery_database.execute("""UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 8 WHERE delivery_id = 'retried'""")

    async def apply(transaction, deliveries):
        await transaction.execute_raw("SET LOCAL lock_timeout = '50ms'")
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", sum(float(row.row["spend"]) for row in deliveries)
        )

    repository = AccountingDeliveryRepository(delivery_client)
    with psycopg.connect(
        urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    ) as locker:
        locker.execute("LOCK TABLE totals IN ACCESS EXCLUSIVE MODE")
        for _ in range(3):
            new = await repository.apply_pending(apply, max_attempts=2, retry_only=False)
            assert (new.applied, new.failed, new.deferred, new.parked, new.error) == (0, 0, 1, (), "LockTimeout")
            retried = await repository.apply_pending(apply, max_attempts=2, retry_only=True)
            assert (retried.applied, retried.failed, retried.deferred, retried.parked, retried.error) == (
                0,
                0,
                1,
                (),
                "LockTimeout",
            )
            assert delivery_database.execute(
                """SELECT bool_and(next_attempt_at <= (NOW() AT TIME ZONE 'UTC') + interval '15 seconds')
                FROM "LiteLLM_SpendLogDelivery" """
            ).fetchone() == (True,), "a lock timeout waits seconds however many attempts the delivery already spent"
            delivery_database.execute('UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = CURRENT_TIMESTAMP')
    assert delivery_database.execute(
        'SELECT delivery_id, state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery" ORDER BY delivery_id'
    ).fetchall() == [("new", "pending", 0, "LockTimeout"), ("retried", "pending", 8, "LockTimeout")]
    assert (await repository.apply_pending(apply, max_attempts=2, retry_only=False)).applied == 1
    assert (await repository.apply_pending(apply, max_attempts=2, retry_only=True)).applied == 1
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.0,)


def _team(delivery: DeliveryProjection) -> tuple[str, ...]:
    return (str(delivery.row["request_id"]).split("-")[0],)


def _teams_of(
    deliveries: tuple[DeliveryProjection, ...], lock_group: Callable[[DeliveryProjection], tuple[str, ...]] = _team
) -> tuple[str, ...]:
    return tuple(sorted(frozenset(chain.from_iterable(map(lock_group, deliveries)))))


async def _charge_teams(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
    await transaction.execute_raw("SET LOCAL lock_timeout = '50ms'")
    await lock_teams(transaction, _teams_of(deliveries))
    for delivery in deliveries:
        await transaction.execute_raw(
            "UPDATE team_totals SET spend = spend + $1::float8 WHERE team = $2",
            float(str(delivery.row["spend"])),
            _team(delivery)[0],
        )


def _team_totals(connection: psycopg.Connection[tuple[object, ...]], teams: Sequence[str]) -> None:
    connection.execute("CREATE TABLE team_totals (team text PRIMARY KEY, spend float8 NOT NULL DEFAULT 0)")
    connection.execute("INSERT INTO team_totals (team) SELECT unnest(%s::text[])", (list(teams),))


@contextmanager
def _teams_locked_elsewhere(connection: psycopg.Connection[tuple[object, ...]], teams: Sequence[str]) -> Iterator[None]:
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{connection.info.dbname}"))
    with psycopg.connect(url) as locker:
        locker.execute("SELECT pg_advisory_xact_lock(hashtext(team)) FROM unnest(%s::text[]) AS team", (list(teams),))
        yield


def _utc_now(connection: psycopg.Connection[tuple[object, ...]]) -> object:
    return connection.execute("SELECT NOW() AT TIME ZONE 'UTC'").fetchall()[0][0]


def _deliveries(connection: psycopg.Connection[tuple[object, ...]], since: object) -> list[tuple[object, ...]]:
    return connection.execute(
        """SELECT delivery_id, state::text, attempts, next_attempt_at > %s
        FROM "LiteLLM_SpendLogDelivery" ORDER BY delivery_id""",
        (since,),
    ).fetchall()


@pytest.mark.asyncio
async def test_a_lock_held_on_one_team_leaves_only_that_teams_deliveries_for_a_later_flush(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _team_totals(delivery_database, ("free", "held"))
    _insert(delivery_database, tuple(_row(name) for name in ("free-1", "held-1", "free-2", "held-2")))
    before: Final = _utc_now(delivery_database)
    repository: Final = AccountingDeliveryRepository(delivery_client)

    with _teams_locked_elsewhere(delivery_database, ("held",)):
        result: Final = await repository.apply_pending(_charge_teams, lock_group=_team)

    assert (result.applied, result.failed, result.deferred, result.parked) == (2, 0, 2, ())
    assert _deliveries(delivery_database, before) == [
        ("free-1", "applied", 0, False),
        ("free-2", "applied", 0, False),
        ("held-1", "pending", 0, True),
        ("held-2", "pending", 0, True),
    ], "the free team's deliveries apply while the held team's wait at attempt 0 for a later flush"
    assert delivery_database.execute("SELECT team, spend FROM team_totals ORDER BY team").fetchall() == [
        ("free", 1.0),
        ("held", 0.0),
    ]


@pytest.mark.asyncio
async def test_a_lock_held_on_one_team_leaves_only_that_teams_retries_waiting_seconds_at_the_same_attempt(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _team_totals(delivery_database, ("free", "held"))
    _insert(delivery_database, tuple(_row(name) for name in ("free-1", "held-1", "free-2", "held-2")))
    delivery_database.execute("""UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 8, last_error = 'RawQueryError'""")
    _schedule_all(delivery_database, "2000-01-01")
    batches: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def charge(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await batches.put(tuple(str(item.row["request_id"]) for item in deliveries))
        await _charge_teams(transaction, deliveries)

    before: Final = _utc_now(delivery_database)
    repository: Final = AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0)

    with _teams_locked_elsewhere(delivery_database, ("held",)):
        result: Final = await repository.apply_pending(
            charge, retry_only=True, retry_batch_size=4, lock_group=_team, apply_without_waiting=charge
        )

    assert (result.applied, result.failed, result.deferred, result.parked, result.error) == (2, 0, 2, (), "LockTimeout")
    assert [batches.get_nowait() for _ in range(2)] == [("free-1", "free-2", "held-1", "held-2"), ("free-1", "free-2")]
    assert batches.empty(), "the held team's retries back off without waiting on its lock again"
    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error,
            next_attempt_at BETWEEN %s AND (NOW() AT TIME ZONE 'UTC') + interval '15 seconds'
        FROM "LiteLLM_SpendLogDelivery" ORDER BY delivery_id""",
        (before,),
    ).fetchall() == [
        ("free-1", "applied", 8, None, False),
        ("free-2", "applied", 8, None, False),
        ("held-1", "pending", 8, "LockTimeout", True),
        ("held-2", "pending", 8, "LockTimeout", True),
    ], "the held team's retries wait seconds at the same attempt while the free team's apply"
    assert delivery_database.execute("SELECT team, spend FROM team_totals ORDER BY team").fetchall() == [
        ("free", 1.0),
        ("held", 0.0),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("names", "batches", "rows"),
    [
        (
            ("free-1", "held-1"),
            [("free-1", "held-1"), ("free-1",)],
            [("free-1", "applied", None, False), ("held-1", "pending", None, True)],
        ),
        (("held-1",), [("held-1",)], [("held-1", "pending", None, True)]),
    ],
    ids=["split-by-team", "one-team"],
)
async def test_a_delivery_another_worker_deferred_after_a_lock_timeout_keeps_that_workers_delay(
    delivery_database: psycopg.Connection[tuple[object, ...]],
    delivery_client: Prisma,
    names: tuple[str, ...],
    batches: list[tuple[str, ...]],
    rows: list[tuple[object, ...]],
) -> None:
    _team_totals(delivery_database, ("free", "held"))
    _insert(delivery_database, tuple(_row(name) for name in names))
    applied: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def charge(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await applied.put(tuple(str(item.row["request_id"]) for item in deliveries))
        await _charge_teams(transaction, deliveries)

    repository: Final = AccountingDeliveryRepository(
        _ChangedElsewhereBeforeSecondTransaction(
            delivery_client,
            delivery_database,
            """UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = '2999-01-01' WHERE delivery_id = 'held-1'""",
        ),
        clock=lambda: 0.0,
    )

    with _teams_locked_elsewhere(delivery_database, ("held",)):
        await repository.apply_pending(charge, lock_group=_team)

    assert [applied.get_nowait() for _ in range(applied.qsize())] == batches
    assert (
        delivery_database.execute(
            """SELECT delivery_id, state::text, last_error, next_attempt_at = '2999-01-01'
        FROM "LiteLLM_SpendLogDelivery" ORDER BY delivery_id"""
        ).fetchall()
        == rows
    ), "a delivery another worker deferred keeps that worker's delay and is not retried again"


@pytest.mark.asyncio
async def test_a_retry_that_fails_on_its_own_sql_error_still_parks_alone_while_a_held_teams_retries_wait(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _team_totals(delivery_database, ("hot", "idle"))
    _insert(delivery_database, tuple(_row(name) for name in ("hot-1", "idle-1", "idle-bad")))
    delivery_database.execute("""UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 1""")
    _schedule_all(delivery_database, "2000-01-01")

    async def charge_or_divide_by_zero(
        transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]
    ) -> None:
        await transaction.execute_raw("SET LOCAL lock_timeout = '50ms'")
        await lock_teams(transaction, _teams_of(deliveries))
        for delivery in deliveries:
            await transaction.execute_raw(
                "UPDATE team_totals SET spend = spend + $1::float8 / $3::integer WHERE team = $2",
                float(str(delivery.row["spend"])),
                _team(delivery)[0],
                0 if delivery.row["request_id"] == "idle-bad" else 1,
            )

    repository: Final = AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0)

    with _teams_locked_elsewhere(delivery_database, ("hot",)):
        result: Final = await repository.apply_pending(
            charge_or_divide_by_zero, retry_only=True, max_attempts=2, retry_batch_size=3, lock_group=_team
        )

    assert (result.applied, result.failed, result.deferred, result.parked) == (1, 1, 1, ("idle-bad",))
    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"
        ORDER BY delivery_id"""
    ).fetchall() == [
        ("hot-1", "pending", 1, "LockTimeout"),
        ("idle-1", "applied", 1, None),
        ("idle-bad", "parked", 2, "RawQueryError"),
    ], "the delivery whose own write fails is retried alone and parks, and the held team's retry only waits"
    assert delivery_database.execute("SELECT team, spend FROM team_totals ORDER BY team").fetchall() == [
        ("hot", 0.0),
        ("idle", 0.5),
    ]


def _key(delivery: DeliveryProjection) -> str:
    return str(delivery.row["request_id"]).split("-")[1]


def _team_unless_solo(delivery: DeliveryProjection) -> tuple[str, ...]:
    return () if _team(delivery) == ("solo",) else _team(delivery)


async def _lock_teams_then_charge_keys(
    transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]
) -> None:
    await transaction.execute_raw("SET LOCAL lock_timeout = '50ms'")
    await lock_teams(transaction, _teams_of(deliveries, _team_unless_solo))
    await _charge_keys(transaction, deliveries)


async def _charge_keys(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
    for delivery in deliveries:
        await transaction.execute_raw(
            "UPDATE key_totals SET spend = spend + $1::float8 WHERE key = $2",
            float(str(delivery.row["spend"])),
            _key(delivery),
        )


_KEY_B_ROW: Final = "SELECT key FROM key_totals WHERE key = 'b' FOR UPDATE"


def _retried(connection: psycopg.Connection[tuple[object, ...]], names: Sequence[str]) -> None:
    _insert(connection, tuple(_row(name) for name in names))
    connection.execute("""UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 1""")
    _schedule_all(connection, "2000-01-01")


def _new(connection: psycopg.Connection[tuple[object, ...]], names: Sequence[str]) -> None:
    _insert(connection, tuple(_row(name) for name in names))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seed", "names", "held_elsewhere", "batches", "rows", "spend"),
    [
        (
            _retried,
            ("hot-a-1", "hot-b-2", "hot-a-3"),
            _KEY_B_ROW,
            [("hot-a-1", "hot-a-3", "hot-b-2"), ("hot-a-1",), ("hot-a-3", "hot-b-2"), ("hot-a-3",), ("hot-b-2",)],
            [
                ("hot-a-1", "applied", 1, None),
                ("hot-a-3", "applied", 1, None),
                ("hot-b-2", "pending", 1, "LockTimeout"),
            ],
            [("a", 1.0), ("b", 0.0)],
        ),
        (
            _retried,
            ("solo-a-1", "solo-b-2", "solo-a-3"),
            _KEY_B_ROW,
            [("solo-a-1", "solo-a-3", "solo-b-2"), ("solo-a-1",), ("solo-a-3", "solo-b-2"), ("solo-a-3",), ("solo-b-2",)],
            [
                ("solo-a-1", "applied", 1, None),
                ("solo-a-3", "applied", 1, None),
                ("solo-b-2", "pending", 1, "LockTimeout"),
            ],
            [("a", 1.0), ("b", 0.0)],
        ),
        (
            _retried,
            ("hot-a-1", "hot-b-2", "hot-a-3"),
            "SELECT pg_advisory_xact_lock(hashtext('hot'))",
            [("hot-a-1", "hot-a-3", "hot-b-2")],
            [
                ("hot-a-1", "pending", 1, "LockTimeout"),
                ("hot-a-3", "pending", 1, "LockTimeout"),
                ("hot-b-2", "pending", 1, "LockTimeout"),
            ],
            [("a", 0.0), ("b", 0.0)],
        ),
        (
            _new,
            ("hot-a-1", "hot-b-2", "hot-a-3"),
            _KEY_B_ROW,
            [("hot-a-1", "hot-a-3", "hot-b-2")],
            [
                ("hot-a-1", "pending", 0, "LockTimeout"),
                ("hot-a-3", "pending", 0, "LockTimeout"),
                ("hot-b-2", "pending", 0, "LockTimeout"),
            ],
            [("a", 0.0), ("b", 0.0)],
        ),
        (
            _retried,
            ("cold-a-1", "hot-b-2", "hot-a-3"),
            _KEY_B_ROW,
            [("cold-a-1", "hot-a-3", "hot-b-2"), ("cold-a-1",), ("hot-a-3", "hot-b-2"), ("hot-a-3",), ("hot-b-2",)],
            [
                ("cold-a-1", "applied", 1, None),
                ("hot-a-3", "applied", 1, None),
                ("hot-b-2", "pending", 1, "LockTimeout"),
            ],
            [("a", 1.0), ("b", 0.0)],
        ),
    ],
    ids=[
        "one-key-row-on-a-team",
        "one-key-row-without-a-team",
        "the-teams-lock",
        "one-key-row-on-new-rows",
        "one-key-row-across-two-teams",
    ],
)
async def test_a_lock_timeout_holds_back_a_whole_batch_unless_it_holds_retries_and_only_a_row_was_locked(
    delivery_database: psycopg.Connection[tuple[object, ...]],
    delivery_client: Prisma,
    seed: Callable[[psycopg.Connection[tuple[object, ...]], Sequence[str]], None],
    names: tuple[str, ...],
    held_elsewhere: str,
    batches: list[tuple[str, ...]],
    rows: list[tuple[object, ...]],
    spend: list[tuple[object, ...]],
) -> None:
    delivery_database.execute("CREATE TABLE key_totals (key text PRIMARY KEY, spend float8 NOT NULL DEFAULT 0)")
    delivery_database.execute("INSERT INTO key_totals (key) VALUES ('a'), ('b')")
    seed(delivery_database, names)
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    repository: Final = AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0)
    applied: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def charge(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await applied.put(tuple(str(item.row["request_id"]) for item in deliveries))
        await _lock_teams_then_charge_keys(transaction, deliveries)

    with psycopg.connect(url) as locker:
        locker.execute(held_elsewhere)
        await repository.apply_pending(
            charge,
            batch_size=3,
            retry_batch_size=3,
            lock_group=_team_unless_solo,
        )

    assert (
        delivery_database.execute(
            """SELECT delivery_id, state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"
        ORDER BY delivery_id"""
        ).fetchall()
        == rows
    ), "one locked row holds back only itself among retries and never costs a new row an attempt"
    assert [applied.get_nowait() for _ in range(applied.qsize())] == batches, "a batch that waits whole waits once"
    assert delivery_database.execute("SELECT key, spend FROM key_totals ORDER BY key").fetchall() == spend


@pytest.mark.asyncio
async def test_a_locked_key_row_still_lets_the_teams_other_retries_apply_while_another_pod_keeps_taking_its_lock(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    delivery_database.execute("CREATE TABLE key_totals (key text PRIMARY KEY, spend float8 NOT NULL DEFAULT 0)")
    delivery_database.execute("INSERT INTO key_totals (key) VALUES ('a'), ('b')")
    _retried(delivery_database, ("hot-a-1", "hot-b-2", "hot-a-3"))
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    repository: Final = AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0)
    team_locked: Final = threading.Event()

    async def charge(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw("SET LOCAL lock_timeout = '1s'")
        await lock_teams(transaction, ("hot",))
        team_locked.set()
        await _charge_keys(transaction, deliveries)

    def another_pod_takes_the_team_lock_for_a_moment() -> None:
        assert team_locked.wait(timeout=30)
        with psycopg.connect(url) as other_pod:
            other_pod.execute("SELECT pg_advisory_xact_lock(hashtext('hot'))")
            time.sleep(0.3)

    with psycopg.connect(url) as locker:
        locker.execute(_KEY_B_ROW)
        other_pod: Final = asyncio.create_task(asyncio.to_thread(another_pod_takes_the_team_lock_for_a_moment))
        await repository.apply_pending(charge, batch_size=3, retry_batch_size=3, lock_group=_team)
        await other_pod

    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"
        ORDER BY delivery_id"""
    ).fetchall() == [
        ("hot-a-1", "applied", 1, None),
        ("hot-a-3", "applied", 1, None),
        ("hot-b-2", "pending", 1, "LockTimeout"),
    ], "the team lock another pod takes after the batch rolls back is not the lock the batch timed out on"
    assert delivery_database.execute("SELECT key, spend FROM key_totals ORDER BY key").fetchall() == [
        ("a", 1.0),
        ("b", 0.0),
    ]


@pytest.mark.asyncio
async def test_retries_under_a_held_team_lock_are_halved_once_the_other_teams_batch_meets_a_locked_key_row(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    delivery_database.execute("CREATE TABLE key_totals (key text PRIMARY KEY, spend float8 NOT NULL DEFAULT 0)")
    delivery_database.execute("INSERT INTO key_totals (key) VALUES ('a'), ('c')")
    _retried(delivery_database, ("alpha-a-1", "alpha-c-2", "beta-c-3", "gamma-c-4"))
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    lock_waits: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()
    tried_together: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()
    repository: Final = AccountingDeliveryRepository(delivery_client, clock=lambda: float(lock_waits.qsize()))

    async def charge(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        try:
            await _lock_teams_then_charge_keys(transaction, deliveries)
        except Exception:
            lock_waits.put_nowait(tuple(str(item.row["request_id"]) for item in deliveries))
            raise

    async def charge_without_waiting(
        transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]
    ) -> None:
        tried_together.put_nowait(tuple(str(item.row["request_id"]) for item in deliveries))
        await _lock_teams_then_charge_keys(transaction, deliveries)

    with _teams_locked_elsewhere(delivery_database, ("beta",)), psycopg.connect(url) as locker:
        locker.execute("SELECT key FROM key_totals WHERE key = 'a' FOR UPDATE")
        await repository.apply_pending(
            charge, retry_batch_size=4, lock_group=_team, apply_without_waiting=charge_without_waiting
        )

    assert [tried_together.get_nowait() for _ in range(tried_together.qsize())] == [
        ("alpha-a-1", "alpha-c-2", "gamma-c-4")
    ]
    assert [lock_waits.get_nowait() for _ in range(lock_waits.qsize())] == [
        ("alpha-a-1", "alpha-c-2", "beta-c-3", "gamma-c-4"),
        ("alpha-a-1",),
    ], "the batch tried without waiting costs no lock wait"
    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error, next_attempt_at > (NOW() AT TIME ZONE 'UTC')
        FROM "LiteLLM_SpendLogDelivery" ORDER BY delivery_id"""
    ).fetchall() == [
        ("alpha-a-1", "pending", 1, "LockTimeout", True),
        ("alpha-c-2", "applied", 1, None, False),
        ("beta-c-3", "pending", 1, "LockTimeout", True),
        ("gamma-c-4", "applied", 1, None, False),
    ]
    assert delivery_database.execute("SELECT key, spend FROM key_totals ORDER BY key").fetchall() == [
        ("a", 0.0),
        ("c", 1.0),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seconds_per_wait", "waits", "backed_off", "applied"),
    [
        (1.0, 6, ("alpha-a-1", "alpha-a-2", "alpha-a-3", "alpha-c-4", "beta-b-5"), ()),
        (5.0, 2, ("alpha-a-1", "alpha-a-2", "alpha-a-3", "alpha-c-4", "beta-b-5"), ()),
    ],
    ids=["one-second-lock-timeout", "five-second-lock-timeout"],
)
async def test_a_retry_batch_that_hits_locked_key_rows_is_halved_and_stops_waiting_at_the_deadline(
    delivery_database: psycopg.Connection[tuple[object, ...]],
    delivery_client: Prisma,
    seconds_per_wait: float,
    waits: int,
    backed_off: tuple[str, ...],
    applied: tuple[str, ...],
) -> None:
    delivery_database.execute("CREATE TABLE key_totals (key text PRIMARY KEY, spend float8 NOT NULL DEFAULT 0)")
    delivery_database.execute("INSERT INTO key_totals (key) VALUES ('a'), ('b'), ('c')")
    names: Final = (
        *("alpha-a-1", "alpha-a-2", "alpha-a-3", "alpha-c-4"),
        *("beta-b-5", "beta-b-6", "beta-b-7", "beta-b-8", "beta-b-9"),
        "gamma-c-10",
    )
    _retried(delivery_database, names)
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    lock_waits: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()
    repository: Final = AccountingDeliveryRepository(
        delivery_client, clock=lambda: seconds_per_wait * lock_waits.qsize()
    )

    async def charge(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        try:
            await _lock_teams_then_charge_keys(transaction, deliveries)
        except Exception:
            lock_waits.put_nowait(tuple(str(item.row["request_id"]) for item in deliveries))
            raise

    with psycopg.connect(url) as locker:
        locker.execute("SELECT key FROM key_totals WHERE key IN ('a', 'b') FOR UPDATE")
        await repository.apply_pending(charge, batch_size=10, retry_batch_size=10, lock_group=_team)

    assert lock_waits.qsize() == waits, "the halving pass waits on no lock past its deadline"
    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error, next_attempt_at > (NOW() AT TIME ZONE 'UTC')
        FROM "LiteLLM_SpendLogDelivery" ORDER BY delivery_id"""
    ).fetchall() == [
        (
            name,
            "applied" if name in applied else "pending",
            1,
            "LockTimeout" if name in backed_off else None,
            name in backed_off,
        )
        for name in names
    ], "a half that waited backs off whole once time is up, and rows the pass never reached stay due for the next flush"
    assert delivery_database.execute("SELECT key, spend FROM key_totals ORDER BY key").fetchall() == [
        ("a", 0.0),
        ("b", 0.0),
        ("c", 0.5 * len(applied)),
    ]


@pytest.mark.asyncio
async def test_a_deferred_batch_steps_aside_so_newer_deliveries_apply_on_the_next_call(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _team_totals(delivery_database, ("free", "held"))
    _insert(delivery_database, tuple(_row(name) for name in ("held-1", "held-2", "free-1")))
    delivery_database.execute(
        """UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = (NOW() AT TIME ZONE 'UTC') - interval '1 minute'
        WHERE delivery_id LIKE 'held-%'"""
    )
    repository: Final = AccountingDeliveryRepository(delivery_client)

    with _teams_locked_elsewhere(delivery_database, ("held",)):
        first: Final = await repository.apply_pending(_charge_teams, batch_size=2, lock_group=_team)
        second: Final = await repository.apply_pending(_charge_teams, batch_size=2, lock_group=_team)

    assert (first.applied, first.deferred) == (0, 2)
    assert (second.applied, second.deferred) == (1, 0)
    assert delivery_database.execute("SELECT team, spend FROM team_totals ORDER BY team").fetchall() == [
        ("free", 0.5),
        ("held", 0.0),
    ]


@pytest.mark.asyncio
async def test_after_two_locked_teams_the_rest_of_the_batch_waits_untried_at_the_head_of_the_queue(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _team_totals(delivery_database, ("t1", "t2", "t3", "t4"))
    _insert(delivery_database, tuple(_row(f"{team}-1") for team in ("t1", "t2", "t3", "t4")))
    before: Final = _utc_now(delivery_database)
    repository: Final = AccountingDeliveryRepository(delivery_client)

    with _teams_locked_elsewhere(delivery_database, ("t1", "t2", "t3")):
        first: Final = await repository.apply_pending(_charge_teams, lock_group=_team)
        assert (first.applied, first.failed, first.deferred) == (0, 0, 4)
        assert _deliveries(delivery_database, before) == [
            ("t1-1", "pending", 0, True),
            ("t2-1", "pending", 0, True),
            ("t3-1", "pending", 0, False),
            ("t4-1", "pending", 0, False),
        ], "only the two teams that timed out step aside, and the untried rest stay due"
        second: Final = await repository.apply_pending(_charge_teams, lock_group=_team)

    assert (second.applied, second.deferred) == (1, 1)
    assert _deliveries(delivery_database, before) == [
        ("t1-1", "pending", 0, True),
        ("t2-1", "pending", 0, True),
        ("t3-1", "pending", 0, True),
        ("t4-1", "applied", 0, False),
    ]


@pytest.mark.asyncio
async def test_an_unreachable_database_reported_as_a_data_error_never_parks_a_delivery(
    delivery_database, delivery_client
):
    from prisma.errors import DataError

    _insert(delivery_database, (_row("valid"),))

    async def unreachable(transaction, deliveries):
        raise DataError(data={"user_facing_error": {"message": "Can't reach database server at `db`:`5432`"}})

    repository = AccountingDeliveryRepository(delivery_client)
    for _ in range(3):
        assert (await repository.apply_pending(unreachable, max_attempts=2)).parked == ()
        delivery_database.execute('UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = CURRENT_TIMESTAMP')
    assert delivery_database.execute('SELECT state::text, attempts FROM "LiteLLM_SpendLogDelivery"').fetchall() == [
        ("pending", 3)
    ]


class _ChangedElsewhereBeforeSecondTransaction:
    def __init__(
        self,
        client: Prisma,
        database: psycopg.Connection[tuple[object, ...]],
        statement: str,
        timeout: timedelta = timedelta(minutes=1),
    ) -> None:
        self._client: Final = client
        self._database: Final = database
        self._statement: Final = statement
        self._timeout: Final = timeout
        self._transactions: Final = count(1)

    def tx(self, *, timeout: timedelta) -> AbstractAsyncContextManager[Prisma]:
        if next(self._transactions) == 2:
            self._database.execute(self._statement)
        return self._client.tx(timeout=min(timeout, self._timeout))


@pytest.mark.asyncio
async def test_a_failed_full_batch_is_scheduled_for_retry_within_one_short_transaction(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    batch: Final = 5000
    _insert(delivery_database, tuple(_row(f"request-{index}") for index in range(batch)))
    delivery_database.execute("""UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 3 WHERE delivery_id = 'request-0'""")

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        raise ConnectionError("database went away")

    repository: Final = AccountingDeliveryRepository(
        _ChangedElsewhereBeforeSecondTransaction(
            delivery_client,
            delivery_database,
            """UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 7 WHERE delivery_id = 'request-1'""",
            timedelta(seconds=2),
        )
    )
    before_failure: Final = delivery_database.execute("SELECT NOW() AT TIME ZONE 'UTC'").fetchall()[0][0]
    result: Final = await repository.apply_pending(apply, batch_size=batch, retry_only=False)

    assert (result.failed, result.parked, result.error) == (batch - 1, (), "ConnectionError")
    assert delivery_database.execute(
        """SELECT state::text, attempts, last_error, bool_and(next_attempt_at > %s), count(*)
        FROM "LiteLLM_SpendLogDelivery" GROUP BY 1, 2, 3 ORDER BY attempts""",
        (before_failure,),
    ).fetchall() == [
        ("pending", 1, "ConnectionError", True, batch - 2),
        ("pending", 3, None, False, 1),
        ("pending", 7, None, False, 1),
    ], "every claimed delivery backs off once, and one another worker already retried is left alone"


@pytest_asyncio.fixture(loop_scope="function")
async def delivery_client(delivery_database: psycopg.Connection[tuple[object, ...]]) -> AsyncIterator[Prisma]:
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    client: Final = Prisma(datasource={"url": url})
    delivery_database.execute("CREATE TABLE totals (spend float8 NOT NULL)")
    delivery_database.execute("INSERT INTO totals VALUES (0)")
    await client.connect()
    try:
        yield client
    finally:
        await client.disconnect()


_RETRY_INDEX_NAME: Final = "LiteLLM_SpendLogDelivery_retry_due_idx"
_RETRY_INDEXES: Final = tuple(index for index in REQUEST_LOG_INDEXES if index.name == _RETRY_INDEX_NAME)


_BATCH_INDEXES: Final = tuple(
    index for index in REQUEST_LOG_INDEXES if index.name == "LiteLLM_SpendLogDelivery_batch_idx"
)
_FRESH_INDEXES: Final = tuple(
    index for index in REQUEST_LOG_INDEXES if index.name == "LiteLLM_SpendLogDelivery_fresh_due_idx"
)


def _ensure_indexes(connection: psycopg.Connection[tuple[object, ...]], indexes: tuple[RequestLogIndex, ...]) -> bool:
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{connection.info.dbname}"))
    schema: Final = connection.execute("SELECT current_schema()").fetchone()
    assert schema is not None
    return ensure_request_log_indexes(url, str(schema[0]), indexes=indexes)


def _ensure_retry_index(connection: psycopg.Connection[tuple[object, ...]]) -> bool:
    return _ensure_indexes(connection, _RETRY_INDEXES)


def _partial_retry_indexes(connection: psycopg.Connection[tuple[object, ...]]) -> tuple[tuple[object, ...], ...]:
    return tuple(
        connection.execute(
            "SELECT c.relname, x.indexrelid::int FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid "
            "WHERE x.indrelid = '\"LiteLLM_SpendLogDelivery\"'::regclass AND x.indpred IS NOT NULL"
        ).fetchall()
    )


@pytest.mark.parametrize("attempts", [0, 1], ids=["fresh", "retry"])
@pytest.mark.asyncio
async def test_two_drains_at_once_claim_different_rows_and_charge_each_once(
    delivery_database: psycopg.Connection[tuple[object, ...]],
    delivery_client: Prisma,
    attempts: int,
) -> None:
    _insert(delivery_database, (_row("first"), _row("second")))
    delivery_database.execute('UPDATE "LiteLLM_SpendLogDelivery" SET attempts = %s', (attempts,))
    entered: Final[asyncio.Queue[str]] = asyncio.Queue()
    release: Final = asyncio.Event()

    async def apply(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        assert len(rows) == 1
        await entered.put(str(rows[0].row["request_id"]))
        await release.wait()
        await charge(transaction, rows)

    async def charge(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw("UPDATE totals SET spend = spend + $1::float8", float(str(rows[0].row["spend"])))

    repository: Final = AccountingDeliveryRepository(delivery_client)
    first: Final = asyncio.create_task(repository.apply_pending(apply, batch_size=1))
    try:
        await asyncio.wait_for(entered.get(), timeout=10)
        other: Final = await asyncio.wait_for(repository.apply_pending(charge, batch_size=1), timeout=10)
        assert other.applied == 1
    finally:
        release.set()
        result: Final = await first
    assert result.applied == 1
    assert (await repository.apply_pending(charge, batch_size=1)).applied == 0
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.0,)
    assert delivery_database.execute(
        "SELECT COUNT(*) FROM \"LiteLLM_SpendLogDelivery\" WHERE state = 'applied'"
    ).fetchone() == (2,)


async def _charge_total(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
    await transaction.execute_raw(
        "UPDATE totals SET spend = spend + $1::float8", sum(float(str(delivery.row["spend"])) for delivery in rows)
    )


def _draining(client: Prisma, holder: str) -> AccountingDeliveryRepository:
    """One flush of the pod ``holder``, which takes the drain lock with its first batch."""
    return AccountingDeliveryRepository(client, drain_lock=DrainLock(holder, timedelta(seconds=60)))


def _drain_lock(connection: psycopg.Connection[tuple[object, ...]]) -> tuple[object, ...] | None:
    return connection.execute(
        """SELECT pod_id, ROUND(EXTRACT(EPOCH FROM ttl - last_updated)), ttl > (NOW() AT TIME ZONE 'UTC')
        FROM "LiteLLM_CronJob" WHERE cronjob_id = 'accounting_delivery'"""
    ).fetchone()


def _expire_drain_lock(connection: psycopg.Connection[tuple[object, ...]]) -> None:
    connection.execute("""UPDATE "LiteLLM_CronJob" SET ttl = (NOW() AT TIME ZONE 'UTC') - interval '1 second'""")


@pytest.mark.asyncio
async def test_one_pod_drains_at_a_time_and_the_next_pod_drains_as_soon_as_the_first_ends_its_flush(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    delivery_database.execute((_MIGRATIONS / "20250329084805_new_cron_job_table/migration.sql").read_text())
    first: Final = _draining(delivery_client, "first")
    _insert(delivery_database, (_row("a"), _row("b"), _row("c")))

    assert (await first.apply_pending(_charge_total, batch_size=1)).applied == 1
    assert _drain_lock(delivery_database) == ("first", 60, True)
    assert await _draining(delivery_client, "second").apply_pending(_charge_total) == DeliveryBatchResult()
    delivery_database.execute("""UPDATE "LiteLLM_CronJob" SET ttl = (NOW() AT TIME ZONE 'UTC') + interval '1 second'""")
    assert (await first.apply_pending(_charge_total, batch_size=1)).applied == 1
    assert _drain_lock(delivery_database) == ("first", 1, True), "a flush never extends the lock it took"

    assert await _draining(delivery_client, "first").apply_pending(_charge_total) == DeliveryBatchResult(), (
        "a second flush of the pod that holds the lock does not drain alongside the first"
    )
    assert _drain_lock(delivery_database) == ("first", 1, True), "and does not extend the lock"
    await _draining(delivery_client, "second").release_drain_lock()
    assert _drain_lock(delivery_database) == ("first", 1, True), "only the holder can end the lock"
    await first.release_drain_lock()
    assert (await _draining(delivery_client, "second").apply_pending(_charge_total)).applied == 1
    assert _drain_lock(delivery_database) == ("second", 60, True)
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.5,)


@pytest.mark.asyncio
async def test_a_pod_stuck_in_a_drain_past_its_lock_does_not_stop_the_next_pod_and_its_rows_are_charged_once(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    delivery_database.execute((_MIGRATIONS / "20250329084805_new_cron_job_table/migration.sql").read_text())
    _insert(delivery_database, (_row("first"), _row("second")))
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def stall(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        entered.set()
        await release.wait()
        await _charge_total(transaction, rows)

    stuck: Final = _draining(delivery_client, "stuck")
    slow: Final = asyncio.create_task(stuck.apply_pending(stall))
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        assert await _draining(delivery_client, "next").apply_pending(_charge_total) == DeliveryBatchResult()
        _expire_drain_lock(delivery_database)
        _insert(delivery_database, (_row("third"),))
        following: Final = _draining(delivery_client, "next")
        assert (await asyncio.wait_for(following.apply_pending(_charge_total), timeout=10)).applied == 1
        assert _drain_lock(delivery_database) == ("next", 60, True)
    finally:
        release.set()
        outlived: Final = await slow
    assert outlived.applied == 2
    await stuck.release_drain_lock()
    assert _drain_lock(delivery_database) == ("next", 60, True), "a flush that outlived its lock leaves the new one"
    assert (await following.apply_pending(_charge_total)).applied == 0
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.5,)


@pytest.mark.asyncio
async def test_a_flush_that_outlived_its_lock_does_not_end_the_lock_a_later_flush_of_the_same_pod_took(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    delivery_database.execute((_MIGRATIONS / "20250329084805_new_cron_job_table/migration.sql").read_text())
    _insert(delivery_database, (_row("a"), _row("b")))
    outlived: Final = _draining(delivery_client, "pod")
    assert (await outlived.apply_pending(_charge_total, batch_size=1)).applied == 1
    _expire_drain_lock(delivery_database)
    later: Final = _draining(delivery_client, "pod")
    assert (await later.apply_pending(_charge_total, batch_size=1)).applied == 1

    await outlived.release_drain_lock()

    assert _drain_lock(delivery_database) == ("pod", 60, True)
    await later.release_drain_lock()
    assert _drain_lock(delivery_database) == ("pod", 0, False), "the flush that took the lock still ends it"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drain_deadline", "transactions", "applied"),
    [(None, 5, 3), (100.0, 1, 0)],
    ids=["time-left-in-the-flush", "flush-past-its-deadline"],
)
async def test_a_failed_retry_batch_opens_no_further_ledger_transaction_once_its_flush_is_past_the_drain_deadline(
    delivery_database: psycopg.Connection[tuple[object, ...]],
    delivery_client: Prisma,
    drain_deadline: float | None,
    transactions: int,
    applied: int,
) -> None:
    delivery_database.execute((_MIGRATIONS / "20250329084805_new_cron_job_table/migration.sql").read_text())
    _retried(delivery_database, ("a", "b", "bad", "c"))
    opened: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def charge(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        names: Final = tuple(str(row.row["request_id"]) for row in rows)
        opened.put_nowait(names)
        if "bad" in names:
            raise RuntimeError("this delivery cannot be charged")
        await _charge_total(transaction, rows)

    repository: Final = AccountingDeliveryRepository(
        delivery_client,
        clock=lambda: 100.0,
        drain_lock=DrainLock("slow", timedelta(seconds=60)),
        drain_deadline=drain_deadline,
    )
    result: Final = await repository.apply_pending(charge, batch_size=4, retry_batch_size=4)

    assert (opened.qsize(), result.applied) == (transactions, applied)
    assert delivery_database.execute(
        """SELECT count(*) FILTER (WHERE state = 'applied'), count(*) FILTER (WHERE state = 'pending'), max(attempts)
        FROM "LiteLLM_SpendLogDelivery" WHERE true"""
    ).fetchone() == (applied, 4 - applied, 2 if applied else 1), (
        "past the deadline the whole batch waits for a later flush and no delivery is charged an attempt"
    )
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5 * applied,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lock_seconds", "applied", "attempts", "spend"),
    [(60, 1, 0, 0.5), (7, 0, 1, 0.0)],
    ids=["batch-ends-inside-the-lock", "batch-would-outlast-the-lock"],
)
async def test_a_batch_that_would_still_be_running_when_its_drain_lock_expires_is_rolled_back_whole_and_retried(
    delivery_database: psycopg.Connection[tuple[object, ...]],
    delivery_client: Prisma,
    lock_seconds: int,
    applied: int,
    attempts: int,
    spend: float,
) -> None:
    delivery_database.execute((_MIGRATIONS / "20250329084805_new_cron_job_table/migration.sql").read_text())
    _insert(delivery_database, (_row("slow"),))

    async def charge_slowly(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw("SELECT pg_sleep(3)")
        await _charge_total(transaction, rows)

    repository: Final = AccountingDeliveryRepository(
        delivery_client, drain_lock=DrainLock("slow", timedelta(seconds=lock_seconds))
    )
    result: Final = await repository.apply_pending(charge_slowly)

    assert result.applied == applied
    assert delivery_database.execute(
        """SELECT state::text, attempts FROM "LiteLLM_SpendLogDelivery" WHERE delivery_id = 'slow'"""
    ).fetchone() == ("applied" if applied else "pending", attempts)
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (spend,)


@pytest.mark.asyncio
async def test_retries_are_claimed_one_at_a_time_before_fresh_work_and_each_lane_keeps_its_order(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    due: Final = {
        "retry-b": (2, "2026-01-01 00:00:01"),
        "retry-a": (2, "2026-01-01 00:00:02"),
        "fresh-b": (0, "2026-01-01 00:00:03"),
        "negative": (-1, "2026-01-01 00:00:03"),
        "fresh-a": (0, "2026-01-01 00:00:04"),
        "retry-later": (1, "2999-01-01 00:00:00"),
    }
    _insert(delivery_database, tuple(_row(request_id) for request_id in due))
    for request_id, (attempts, next_attempt_at) in due.items():
        delivery_database.execute(
            'UPDATE "LiteLLM_SpendLogDelivery" SET attempts = %s, next_attempt_at = %s WHERE delivery_id = %s',
            (attempts, next_attempt_at, request_id),
        )
    claimed: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def apply(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        claimed.put_nowait(tuple(str(row.row["request_id"]) for row in rows))

    repository: Final = AccountingDeliveryRepository(delivery_client)
    await repository.apply_pending(apply, batch_size=2)
    assert claimed.get_nowait() == ("retry-b",)
    await repository.apply_pending(apply, batch_size=2, retry_only=False)
    assert claimed.get_nowait() == ("fresh-b", "negative")
    await repository.apply_pending(apply, batch_size=2, retry_only=True)
    assert claimed.get_nowait() == ("retry-a",)
    assert (await repository.apply_pending(apply, batch_size=2, retry_only=True)).applied == 0
    assert claimed.empty()
    await repository.apply_pending(apply, batch_size=2)
    assert claimed.get_nowait() == ("fresh-a",)
    assert delivery_database.execute(
        "SELECT delivery_id FROM \"LiteLLM_SpendLogDelivery\" WHERE state = 'pending'"
    ).fetchall() == [("retry-later",)]


@pytest.mark.parametrize("delivery_database", ["public", "ledger_tenant"], indirect=True)
def test_a_hand_built_due_retry_index_is_adopted_in_its_own_schema_and_a_rerun_builds_nothing(
    delivery_database: psycopg.Connection[tuple[object, ...]],
) -> None:
    delivery_database.execute(
        'CREATE INDEX retry_due_by_hand ON "LiteLLM_SpendLogDelivery" (next_attempt_at, delivery_id) '
        "WHERE state = 'pending' AND attempts > 0"
    )
    ((_, hand_built),) = _partial_retry_indexes(delivery_database)

    assert _ensure_retry_index(delivery_database) is True
    assert _partial_retry_indexes(delivery_database) == ((_RETRY_INDEX_NAME, hand_built),)
    assert _ensure_retry_index(delivery_database) is True
    assert _partial_retry_indexes(delivery_database) == ((_RETRY_INDEX_NAME, hand_built),)


@pytest.mark.parametrize("plan_cache_mode", ["force_generic_plan", "force_custom_plan"])
@pytest.mark.parametrize("delivery_database", ["public", "ledger_tenant"], indirect=True)
@pytest.mark.parametrize("due_retries", [0, 2])
def test_a_retry_claim_reads_only_due_retries_behind_a_large_fresh_backlog(
    delivery_database: psycopg.Connection[tuple[object, ...]], plan_cache_mode: str, due_retries: int
) -> None:
    from litellm.repositories.accounting_delivery_repository import _CLAIM_RETRY

    delivery_database.execute(
        'INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch, next_attempt_at) '
        "SELECT 'fresh-' || n, 'fresh-' || n, jsonb_build_object('payload', repeat(md5(n::text), 32)), false, "
        "TIMESTAMP '2026-01-01' FROM generate_series(1, 20000) AS n"
    )
    assert _ensure_retry_index(delivery_database) is True
    delivery_database.execute('ANALYZE "LiteLLM_SpendLogDelivery"')
    table_pages: Final = delivery_database.execute(
        "SELECT relpages FROM pg_class WHERE oid = '\"LiteLLM_SpendLogDelivery\"'::regclass"
    ).fetchone()
    assert table_pages is not None and table_pages[0] > 1000
    delivery_database.execute(f"SET plan_cache_mode = {plan_cache_mode}")
    delivery_database.execute(f"PREPARE retry_claim(integer) AS {_CLAIM_RETRY}")

    delivery_database.execute(
        'UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 1 WHERE delivery_id = ANY(%s::text[])',
        ([f"fresh-{n}" for n in range(1, due_retries + 1)],),
    )
    explained: Final = delivery_database.execute(
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) EXECUTE retry_claim(1)"
    ).fetchone()
    assert explained is not None
    plan: Final = explained[0][0]["Plan"]
    assert plan["Actual Rows"] == min(due_retries, 1), plan
    assert plan["Shared Hit Blocks"] + plan["Shared Read Blocks"] < table_pages[0] / 20, plan


@pytest.mark.parametrize("plan_cache_mode", ["force_generic_plan", "force_custom_plan"])
@pytest.mark.parametrize("delivery_database", ["public", "ledger_tenant"], indirect=True)
@pytest.mark.parametrize("fresh_rows", [0, 2])
def test_a_fresh_claim_reads_only_fresh_rows_behind_a_large_due_retry_backlog(
    delivery_database: psycopg.Connection[tuple[object, ...]], plan_cache_mode: str, fresh_rows: int
) -> None:
    from litellm.repositories.accounting_delivery_repository import _CLAIM_FRESH

    delivery_database.execute(
        'INSERT INTO "LiteLLM_SpendLogDelivery" '
        "(delivery_id, request_id, accounting_payload, is_batch, attempts, next_attempt_at) "
        "SELECT 'retry-' || n, 'retry-' || n, jsonb_build_object('payload', repeat(md5(n::text), 32)), false, 1, "
        "TIMESTAMP '2026-01-01' FROM generate_series(1, 20000) AS n"
    )
    assert _FRESH_INDEXES, "the fresh claim index is in the list the proxy builds"
    assert _ensure_indexes(delivery_database, _FRESH_INDEXES) is True
    delivery_database.execute('ANALYZE "LiteLLM_SpendLogDelivery"')
    table_pages: Final = delivery_database.execute(
        "SELECT relpages FROM pg_class WHERE oid = '\"LiteLLM_SpendLogDelivery\"'::regclass"
    ).fetchone()
    assert table_pages is not None and table_pages[0] > 1000
    delivery_database.execute(f"SET plan_cache_mode = {plan_cache_mode}")
    delivery_database.execute(f"PREPARE fresh_claim(integer) AS {_CLAIM_FRESH}")

    delivery_database.execute(
        'UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 0, next_attempt_at = TIMESTAMP \'2026-01-02\' '
        "WHERE delivery_id = ANY(%s::text[])",
        ([f"retry-{n}" for n in range(1, fresh_rows + 1)],),
    )
    explained: Final = delivery_database.execute(
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) EXECUTE fresh_claim(1)"
    ).fetchone()
    assert explained is not None
    plan: Final = explained[0][0]["Plan"]
    assert plan["Actual Rows"] == min(fresh_rows, 1), plan
    assert plan["Shared Hit Blocks"] + plan["Shared Read Blocks"] < table_pages[0] / 20, plan


@pytest.mark.parametrize("delivery_database", ["public", "ledger_tenant"], indirect=True)
@pytest.mark.parametrize("batch_rows", [0, 40])
def test_the_storage_report_counts_batch_rows_without_reading_a_large_non_batch_table(
    delivery_database: psycopg.Connection[tuple[object, ...]], batch_rows: int
) -> None:
    from litellm.repositories.accounting_delivery_repository import _STORAGE

    delivery_database.execute(
        'INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch) '
        "SELECT 'row-' || n, 'row-' || n, jsonb_build_object('payload', repeat(md5(n::text), 32)), "
        "n %% 500 = 0 AND n <= %s FROM generate_series(1, 20000) AS n",
        (batch_rows * 500,),
    )
    assert _BATCH_INDEXES, "the batch index is in the list the proxy builds"
    assert _ensure_indexes(delivery_database, _BATCH_INDEXES) is True
    delivery_database.execute('ANALYZE "LiteLLM_SpendLogDelivery"')
    table_pages: Final = delivery_database.execute(
        "SELECT relpages FROM pg_class WHERE oid = '\"LiteLLM_SpendLogDelivery\"'::regclass"
    ).fetchone()
    assert table_pages is not None and table_pages[0] > 1000

    counted: Final = delivery_database.execute(_STORAGE).fetchone()
    assert counted is not None and counted[0] == batch_rows
    explained: Final = delivery_database.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {_STORAGE}").fetchone()
    assert explained is not None
    plan: Final = explained[0][0]["Plan"]
    assert plan["Shared Hit Blocks"] + plan["Shared Read Blocks"] < table_pages[0] / 20, plan


@pytest.mark.asyncio
async def test_a_delivery_the_rust_writer_stores_is_due_on_a_database_behind_utc(
    delivery_database: psycopg.Connection[tuple[object, ...]],
) -> None:
    from psycopg.types.json import Jsonb

    name: Final = delivery_database.info.dbname
    delivery_database.execute(f"ALTER DATABASE \"{name}\" SET timezone = 'America/Los_Angeles'")
    delivery_database.execute("CREATE TABLE totals (spend float8 NOT NULL)")
    delivery_database.execute("INSERT INTO totals VALUES (0)")
    delivery_database.execute("SET TimeZone = 'UTC'")
    _insert(delivery_database, (_row("utc"),), ledger=False)
    delivery_database.execute(
        _RUST_DELIVERY_INSERT.read_text().replace("$1", "%s"),
        (
            Jsonb(
                [
                    {
                        "delivery_id": "utc",
                        "request_id": "utc",
                        "accounting_payload": dict(_row("utc")),
                        "is_batch": False,
                    }
                ]
            ),
        ),
    )

    async def apply(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw("UPDATE totals SET spend = spend + $1::float8", float(str(rows[0].row["spend"])))

    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{name}"))
    client: Final = Prisma(datasource={"url": url})
    await client.connect()
    try:
        assert (await client.query_raw("SHOW TimeZone"))[0]["TimeZone"] == "America/Los_Angeles"
        result: Final = await AccountingDeliveryRepository(client).apply_pending(apply)
    finally:
        await client.disconnect()
    assert result.applied == 1
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5,)


@pytest.mark.asyncio
async def test_cancelled_worker_rolls_back_and_restart_applies_once(
    delivery_database: psycopg.Connection[tuple[object, ...]],
    delivery_client: Prisma,
) -> None:
    _insert(delivery_database, (_row("restart"),))
    wrote: Final = asyncio.Event()
    hold: Final = asyncio.Event()

    async def interrupted(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw("UPDATE totals SET spend = spend + $1::float8", float(str(rows[0].row["spend"])))
        wrote.set()
        await hold.wait()

    repository: Final = AccountingDeliveryRepository(delivery_client)
    task: Final = asyncio.create_task(repository.apply_pending(interrupted))
    await asyncio.wait_for(wrote.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.0,)
    assert delivery_database.execute('SELECT state::text, attempts FROM "LiteLLM_SpendLogDelivery"').fetchone() == (
        "pending",
        0,
    )

    async def complete(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw("UPDATE totals SET spend = spend + $1::float8", float(str(rows[0].row["spend"])))

    assert (await repository.apply_pending(complete)).applied == 1
    assert (await repository.apply_pending(complete)).applied == 0
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5,)


@pytest.mark.asyncio
async def test_worker_applies_accounting_after_spend_logs_are_deleted(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _insert(delivery_database, (_row("removed"),))
    delivery_database.execute('DELETE FROM "LiteLLM_SpendLogs"')

    async def apply(transaction: LedgerTransaction, rows: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw("UPDATE totals SET spend = spend + $1::float8", float(str(rows[0].row["spend"])))

    repository: Final = AccountingDeliveryRepository(delivery_client)
    assert (await repository.apply_pending(apply)).applied == 1
    assert (await repository.apply_pending(apply)).applied == 0
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5,)


@pytest.mark.asyncio
async def test_receipt_cleanup_keeps_pending_and_parked_rows_and_reports_lag(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _insert(delivery_database, tuple(_row(state) for state in ("pending", "parked", "applied")))
    delivery_database.execute(
        'UPDATE "LiteLLM_SpendLogDelivery" '
        'SET state = request_id::"AccountingDeliveryState", '
        "created_at = CURRENT_TIMESTAMP - INTERVAL '40 days', "
        "applied_at = CURRENT_TIMESTAMP - INTERVAL '40 days'"
    )
    repository = AccountingDeliveryRepository(delivery_client)
    assert await repository.cleanup_applied() == 1
    backlog = await repository.backlog()
    assert backlog.pending_count == 1
    assert backlog.parked_count == 1
    assert backlog.oldest_pending_seconds >= 40 * 86400
    assert delivery_database.execute(
        'SELECT request_id FROM "LiteLLM_SpendLogDelivery" ORDER BY request_id'
    ).fetchall() == [("parked",), ("pending",)]


@pytest.mark.asyncio
async def test_backlog_reads_only_unapplied_deliveries_however_many_receipts_are_retained(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    from litellm.repositories.accounting_delivery_repository import _BACKLOG

    delivery_database.execute(
        'INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch, state, applied_at) '
        "SELECT 'applied-' || n, 'applied-' || n, jsonb_build_object('payload', repeat(md5(n::text), 32)), "
        "n % 10 = 0, 'applied', CURRENT_TIMESTAMP FROM generate_series(1, 20000) AS n"
    )
    _insert(delivery_database, tuple(_row(state) for state in ("pending", "parked")))
    delivery_database.execute(
        'UPDATE "LiteLLM_SpendLogDelivery" SET state = request_id::"AccountingDeliveryState" '
        "WHERE request_id IN ('pending', 'parked')"
    )
    delivery_database.execute('ANALYZE "LiteLLM_SpendLogDelivery"')
    explained = delivery_database.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {_BACKLOG}").fetchone()
    assert explained is not None
    plan = explained[0][0]["Plan"]
    table_pages = delivery_database.execute(
        "SELECT relpages FROM pg_class WHERE oid = '\"LiteLLM_SpendLogDelivery\"'::regclass"
    ).fetchone()
    assert table_pages is not None and table_pages[0] > 1000
    assert plan["Shared Hit Blocks"] + plan["Shared Read Blocks"] < table_pages[0] / 20

    backlog = await AccountingDeliveryRepository(delivery_client).backlog()
    assert (backlog.pending_count, backlog.parked_count) == (1, 1)


@pytest.mark.parametrize("delivery_database", ["public", "ledger_tenant"], indirect=True)
@pytest.mark.parametrize("state", [None, "pending", "parked", "applied"])
def test_delivery_migration_replay_preserves_ledger_receipts(delivery_database, state):
    if state is not None:
        _insert(delivery_database, (_row("replay"),))
        delivery_database.execute(
            'UPDATE "LiteLLM_SpendLogDelivery" SET state=%s, attempts=3, last_error=%s',
            (state, "retained failure"),
        )
    before = delivery_database.execute('SELECT * FROM "LiteLLM_SpendLogDelivery"').fetchall()
    migration = (_MIGRATIONS / "20261103010000_spendlogs_accounting_delivery/migration.sql").read_text()
    delivery_database.execute(migration)
    delivery_database.execute(migration)
    assert delivery_database.execute('SELECT * FROM "LiteLLM_SpendLogDelivery"').fetchall() == before
    assert delivery_database.execute('SELECT count(*) FROM "LiteLLM_SpendLogs"').fetchone() == (int(state is not None),)


@pytest.mark.parametrize("state", ["pending", "parked"])
def test_delivery_migration_preserves_unused_old_receipts(state):
    with scratch_database("spendlogs_old_delivery") as url, psycopg.connect(url, autocommit=True) as connection:
        connection.execute((_MIGRATIONS / "20261027000000_add_accounting_ledger_tables/migration.sql").read_text())
        connection.execute('CREATE TABLE "LiteLLM_SpendLogs" (request_id text PRIMARY KEY)')
        connection.execute(
            'INSERT INTO "LiteLLM_AccountingDelivery" (event_id, target, version, state) VALUES (%s, %s, 1, %s)',
            ("old-event", "LiteLLM_UserTable", state),
        )
        connection.execute((_MIGRATIONS / "20261103010000_spendlogs_accounting_delivery/migration.sql").read_text())
        assert connection.execute('SELECT event_id, state::text FROM "LiteLLM_AccountingDelivery"').fetchall() == [
            ("old-event", state)
        ]
        assert connection.execute('SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery"').fetchone() == (0,)


@pytest.mark.parametrize(
    ("payload", "huge_state"),
    [
        (
            "jsonb_set(accounting_payload, '{metadata}', ('{\"tokens_saved\": ' || repeat('9', 401) || '}')::jsonb)",
            "applied",
        ),
        (
            "jsonb_set(accounting_payload, '{metadata}', ('{\"tokens_saved\": ' || repeat('9', 5000) || '}')::jsonb)",
            "parked",
        ),
        ("'[]'::jsonb", "parked"),
    ],
    ids=["beyond_float", "beyond_python_int_parse", "not_an_object"],
)
@pytest.mark.asyncio
async def test_a_payload_the_engine_cannot_decode_never_blocks_other_deliveries(
    delivery_database, delivery_client, payload, huge_state
):
    _insert(delivery_database, (_row("huge"), _row("good")))
    delivery_database.execute(
        f'UPDATE "LiteLLM_SpendLogDelivery" SET accounting_payload = {payload} WHERE request_id = $$huge$$'
    )

    async def apply(transaction, deliveries):
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", sum(float(row.row["spend"]) for row in deliveries)
        )

    repository = AccountingDeliveryRepository(delivery_client)
    results = [await repository.apply_pending(apply, max_attempts=1) for _ in range(3)]
    _insert(delivery_database, (_row("later"),))
    results.append(await repository.apply_pending(apply, max_attempts=1))

    applied: Final = 3 if huge_state == "applied" else 2
    assert sum(result.applied for result in results) == applied
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5 * applied,)
    assert delivery_database.execute(
        'SELECT request_id, state::text FROM "LiteLLM_SpendLogDelivery" ORDER BY request_id'
    ).fetchall() == [("good", "applied"), ("huge", huge_state), ("later", "applied")]


@pytest.mark.asyncio
async def test_retention_keeps_batch_receipts_indefinitely(delivery_database, delivery_client):
    _insert(delivery_database, (_row("normal"), {**_row("batch"), "call_type": "aretrieve_batch"}))
    delivery_database.execute(
        "UPDATE \"LiteLLM_SpendLogDelivery\" SET state='applied', applied_at=CURRENT_TIMESTAMP - INTERVAL '400 days'"
    )
    repository = AccountingDeliveryRepository(delivery_client)
    assert await repository.cleanup_applied() == 1
    assert await repository.cleanup_applied() == 0
    assert delivery_database.execute('SELECT request_id FROM "LiteLLM_SpendLogDelivery"').fetchall() == [("batch",)]
    storage = await repository.storage()
    assert storage.batch_count == 1
    assert storage.table_bytes > 0


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.asyncio
async def test_ledger_batch_retrieves_charge_once_in_every_logging_mode(
    delivery_database, delivery_client, monkeypatch, disabled
):
    from types import SimpleNamespace

    from litellm.proxy import proxy_server
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.utils import jsonify_object

    completed = {
        **_row("batch_completed"),
        "call_type": "aretrieve_batch",
        "status": "success",
        "spend": 0.5,
        "metadata": '{"status":"success","private":"request detail"}',
        "accounting_payload": {
            "request_id": "batch_completed",
            "call_type": "aretrieve_batch",
            "status": "success",
            "spend": 0.5,
            "metadata": {"accounting_savings": {"compression": 0.2}},
        },
    }
    monkeypatch.setattr(proxy_server, "general_settings", {"spend_logs_metadata_fields": {"include": ["status"]}})
    client = SimpleNamespace(db=delivery_client, writer_db=delivery_client, jsonify_object=jsonify_object)
    writer = DBSpendUpdateWriter()
    first = await writer._claim_settle_once_cost_row(
        payload=completed, prisma_client=client, disable_spend_logs=disabled
    )
    again = await writer._claim_settle_once_cost_row(
        payload={**completed, "startTime": "2026-11-05T12:00:00+00:00"},
        prisma_client=client,
        disable_spend_logs=disabled,
    )
    assert (first, again) == (True, False)
    assert delivery_database.execute('SELECT spend, metadata FROM "LiteLLM_SpendLogs"').fetchall() == (
        [] if disabled else [(0.5, {"status": "success"})]
    )
    assert delivery_database.execute(
        'SELECT delivery_id, accounting_payload FROM "LiteLLM_SpendLogDelivery"'
    ).fetchall() == [("batch_completed", completed["accounting_payload"])]


@pytest.mark.parametrize("setting", ["retention_days", "batch_size"])
@pytest.mark.asyncio
async def test_invalid_cleanup_settings_preserve_receipts(delivery_database, delivery_client, setting):
    _insert(delivery_database, (_row("protected"),))
    with pytest.raises(ValueError, match="positive"):
        await AccountingDeliveryRepository(delivery_client).cleanup_applied(**{setting: 0})
    assert delivery_database.execute('SELECT request_id, state::text FROM "LiteLLM_SpendLogDelivery"').fetchall() == [
        ("protected", "pending")
    ]


@pytest.mark.parametrize("setting", ["max_attempts", "batch_size", "retry_batch_size"])
@pytest.mark.asyncio
async def test_invalid_worker_settings_preserve_pending_work(delivery_database, delivery_client, setting):
    from unittest.mock import AsyncMock

    _insert(delivery_database, (_row("protected"),))
    apply = AsyncMock()
    with pytest.raises(ValueError, match="positive"):
        await AccountingDeliveryRepository(delivery_client).apply_pending(apply, **{setting: 0})
    apply.assert_not_awaited()
    assert delivery_database.execute(
        'SELECT request_id, state::text, attempts FROM "LiteLLM_SpendLogDelivery"'
    ).fetchall() == [("protected", "pending", 0)]


def _schedule_all(connection: psycopg.Connection[tuple[object, ...]], at: str) -> None:
    connection.execute(
        """UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = %s::timestamp WHERE state = 'pending'""", (at,)
    )


@pytest.mark.asyncio
async def test_a_failed_batch_of_retries_applies_the_others_and_backs_off_only_the_delivery_that_raised(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _retried(delivery_database, ("r1", "r2", "r3"))

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", sum(float(str(item.row["spend"])) for item in deliveries)
        )
        if any(item.row["request_id"] == "r2" for item in deliveries):
            raise RuntimeError("the apply callback failed for one delivery")

    result: Final = await AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0).apply_pending(
        apply, retry_only=True, max_attempts=2, retry_batch_size=3
    )

    assert (result.applied, result.failed, result.parked) == (2, 1, ())
    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"
        ORDER BY delivery_id"""
    ).fetchall() == [
        ("r1", "applied", 1, None),
        ("r2", "pending", 2, "RuntimeError"),
        ("r3", "applied", 1, None),
    ], "a transient failure backs off only its own delivery and never parks it"
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.0,)


@pytest.mark.asyncio
async def test_a_failed_batch_of_retries_is_halved_until_the_bad_delivery_parks_alone_and_the_rest_apply(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    names: Final = tuple(f"r{index:02d}" for index in range(64))
    _insert(delivery_database, tuple(_row(name) for name in names))
    delivery_database.execute("""UPDATE "LiteLLM_SpendLogDelivery" SET attempts = 4""")
    _schedule_all(delivery_database, "2000-01-01")
    batches: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await batches.put(tuple(str(item.row["request_id"]) for item in deliveries))
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", sum(float(str(item.row["spend"])) for item in deliveries)
        )
        if any(item.row["request_id"] == "r37" for item in deliveries):
            raise ValueError("Invalid projected destination")

    result: Final = await AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0).apply_pending(
        apply, retry_only=True, retry_batch_size=len(names)
    )

    assert (result.applied, result.failed, result.deferred, result.parked) == (63, 1, 0, ("r37",))
    assert delivery_database.execute(
        """SELECT state::text, attempts, COUNT(*) FROM "LiteLLM_SpendLogDelivery" GROUP BY 1, 2 ORDER BY 1"""
    ).fetchall() == [("applied", 4, 63), ("parked", 5, 1)]
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5 * 63,)
    tried: Final = [batches.get_nowait() for _ in range(batches.qsize())]
    assert len(tried) == 1 + 2 * 6, "each of the six halvings costs two transactions after the batch that failed"
    assert [len(batch) for batch in tried if "r37" in batch] == [64, 32, 16, 8, 4, 2, 1]


@pytest.mark.asyncio
async def test_a_batch_of_retries_that_meets_an_unreachable_database_retries_one_delivery_alone_and_stops(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    from prisma.errors import DataError

    _retried(delivery_database, ("r1", "r2", "r3", "r4"))
    batches: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def unreachable(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await batches.put(tuple(str(item.row["request_id"]) for item in deliveries))
        raise DataError(data={"user_facing_error": {"message": "Can't reach database server at `db`:`5432`"}})

    result: Final = await AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0).apply_pending(
        unreachable, retry_only=True, retry_batch_size=4
    )

    assert (result.applied, result.failed, result.deferred, result.parked) == (0, 1, 3, ())
    assert [batches.get_nowait() for _ in range(batches.qsize())] == [("r1", "r2", "r3", "r4"), ("r1",)], (
        "one delivery failing alone the same way shows the database is down, so the batch is not halved"
    )
    assert delivery_database.execute(
        """SELECT state::text, attempts, next_attempt_at > (NOW() AT TIME ZONE 'UTC'), COUNT(*)
        FROM "LiteLLM_SpendLogDelivery" GROUP BY 1, 2, 3 ORDER BY 2"""
    ).fetchall() == [("pending", 1, False, 3), ("pending", 2, True, 1)]


@pytest.mark.asyncio
async def test_healthy_retries_apply_together_in_one_batch(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _retried(delivery_database, ("r1", "r2", "r3"))
    batches: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        await batches.put(tuple(str(item.row["request_id"]) for item in deliveries))
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", sum(float(str(item.row["spend"])) for item in deliveries)
        )

    result: Final = await AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0).apply_pending(
        apply, retry_only=True, retry_batch_size=3
    )

    assert (result.applied, result.failed, result.deferred) == (3, 0, 0)
    assert batches.get_nowait() == ("r1", "r2", "r3")
    assert batches.empty(), "the whole retry batch applies in a single transaction"
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.5,)
    assert delivery_database.execute(
        """SELECT state::text, attempts, COUNT(*) FROM "LiteLLM_SpendLogDelivery" GROUP BY 1, 2"""
    ).fetchall() == [("applied", 1, 3)]


@pytest.mark.asyncio
async def test_a_retry_another_worker_deferred_after_the_batch_failed_keeps_that_delay(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _retried(delivery_database, ("r1", "r2", "r3"))

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        if len(deliveries) > 1:
            raise RuntimeError("the batch failed")
        if deliveries[0].row["request_id"] == "r1":
            delivery_database.execute(
                """UPDATE "LiteLLM_SpendLogDelivery" SET next_attempt_at = TIMESTAMP '2999-01-01'
                WHERE delivery_id = 'r3'"""
            )
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", float(str(deliveries[0].row["spend"]))
        )

    result: Final = await AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0).apply_pending(
        apply, retry_only=True, retry_batch_size=3
    )

    assert (result.applied, result.failed) == (2, 0)
    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, next_attempt_at = TIMESTAMP '2999-01-01'
        FROM "LiteLLM_SpendLogDelivery" ORDER BY delivery_id"""
    ).fetchall() == [
        ("r1", "applied", 1, False),
        ("r2", "applied", 1, False),
        ("r3", "pending", 1, True),
    ], "the halving pass leaves a delivery another worker deferred without an attempt until its delay ends"
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.0,)


@pytest.mark.asyncio
async def test_a_retry_pass_cancelled_partway_keeps_finished_retries_and_leaves_the_rest_untouched(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _retried(delivery_database, ("r1", "r2", "r3"))
    wrote: Final = asyncio.Event()
    hold: Final = asyncio.Event()

    async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
        if len(deliveries) > 1:
            raise RuntimeError("the batch failed")
        await transaction.execute_raw(
            "UPDATE totals SET spend = spend + $1::float8", float(str(deliveries[0].row["spend"]))
        )
        if deliveries[0].row["request_id"] == "r2":
            wrote.set()
            await hold.wait()

    repository: Final = AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0)
    task: Final = asyncio.create_task(repository.apply_pending(apply, retry_only=True, retry_batch_size=3))
    try:
        await asyncio.wait_for(wrote.wait(), timeout=30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        task.cancel()
        hold.set()
        await asyncio.gather(task, return_exceptions=True)

    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"
        ORDER BY delivery_id"""
    ).fetchall() == [
        ("r1", "applied", 1, None),
        ("r2", "pending", 1, None),
        ("r3", "pending", 1, None),
    ], "the retry already applied stays applied once and the cancelled and untried ones keep their attempts"
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (0.5,)


@pytest.mark.asyncio
async def test_a_retry_pass_skips_a_delivery_another_transaction_holds_and_a_later_flush_applies_it(
    delivery_database: psycopg.Connection[tuple[object, ...]], delivery_client: Prisma
) -> None:
    _retried(delivery_database, ("r1", "r2", "r3"))
    batches: Final[asyncio.Queue[tuple[str, ...]]] = asyncio.Queue()
    batch_failed: Final = asyncio.Event()
    url: Final = urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{delivery_database.info.dbname}"))
    repository: Final = AccountingDeliveryRepository(delivery_client, clock=lambda: 0.0)

    with psycopg.connect(url) as competitor:
        competitor.execute("SET LOCAL lock_timeout = '5s'")

        async def apply(transaction: LedgerTransaction, deliveries: tuple[DeliveryProjection, ...]) -> None:
            delivery_ids: Final = tuple(str(item.row["request_id"]) for item in deliveries)
            await batches.put(delivery_ids)
            if not batch_failed.is_set():
                batch_failed.set()
                raise RuntimeError("the batch failed")
            if delivery_ids == ("r1",):
                competitor.execute(
                    """SELECT delivery_id FROM "LiteLLM_SpendLogDelivery" WHERE delivery_id = 'r2' FOR UPDATE"""
                )
            spend: Final = sum(float(str(item.row["spend"])) for item in deliveries)
            await transaction.execute_raw("UPDATE totals SET spend = spend + $1::float8", spend)

        try:
            first: Final = await repository.apply_pending(apply, retry_only=True, retry_batch_size=3)
        finally:
            competitor.rollback()

    assert (first.applied, first.failed, first.deferred, first.error) == (2, 0, 1, "ClaimLost")
    assert [batches.get_nowait() for _ in range(3)] == [("r1", "r2", "r3"), ("r1",), ("r3",)]
    assert batches.empty(), "the half holding r2 applies without the delivery another transaction held"
    assert delivery_database.execute(
        """SELECT delivery_id, state::text, attempts, last_error FROM "LiteLLM_SpendLogDelivery"
        ORDER BY delivery_id"""
    ).fetchall() == [("r1", "applied", 1, None), ("r2", "pending", 1, None), ("r3", "applied", 1, None)]

    second: Final = await repository.apply_pending(apply, retry_only=True, retry_batch_size=3)

    assert (second.applied, second.failed) == (1, 0)
    assert batches.get_nowait() == ("r2",)
    assert batches.empty(), "the untouched retry applies on the next flush"
    assert delivery_database.execute("SELECT spend FROM totals").fetchone() == (1.5,)
    assert delivery_database.execute(
        """SELECT state::text, attempts, COUNT(*) FROM "LiteLLM_SpendLogDelivery" GROUP BY 1, 2"""
    ).fetchall() == [("applied", 1, 3)]
