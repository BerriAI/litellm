import asyncio
import logging
import os
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import psycopg
import pytest
from integration._support.database import private_schema, read_rows
from psycopg import sql

from litellm.proxy.db.db_transaction_queue.spend_log_cleanup import SpendLogCleanup
from litellm.repositories import rows as database_rows
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_database, recorded_database_events


async def test_delete_batch_survives_witnessed_lock_past_transaction_default(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)
    schema: Final = f"integration_{uuid.uuid4().hex}"
    url: Final = os.environ["DATABASE_URL"]
    parsed: Final = urlsplit(url)
    scoped_url: Final = urlunsplit(
        parsed._replace(query=urlencode({**dict(parse_qsl(parsed.query)), "schema": schema}))
    )
    table: Final = sql.Identifier(schema, "LiteLLM_SpendLogs")
    now: Final = datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff_date: Final = now - timedelta(days=30)
    with psycopg.connect(url, autocommit=True) as setup:
        setup.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            setup.execute(sql.SQL('CREATE TABLE {} (request_id text, "startTime" timestamp NOT NULL)').format(table))
            setup.execute(
                sql.SQL("INSERT INTO {} VALUES (%s, %s), (%s, %s), (%s, %s), (%s, %s)").format(table),
                (
                    "expired-1",
                    now - timedelta(days=60),
                    "expired-2",
                    now - timedelta(days=60),
                    "expired-3",
                    now - timedelta(days=60),
                    "fresh",
                    now,
                ),
            )
            async with connected_proxy_database(scoped_url, writer_connections=1) as client:
                cleanup: Final = SpendLogCleanup(general_settings={"maximum_spend_logs_retention_period": "30d"})
                with psycopg.connect(url) as blocker:
                    blocker.execute(sql.SQL("LOCK TABLE {} IN SHARE ROW EXCLUSIVE MODE").format(table))
                    blocker_pid: Final = blocker.info.backend_pid
                    operation: Final = asyncio.create_task(
                        cleanup._delete_old_rows_batched(
                            client,
                            cutoff_date=cutoff_date,
                            table_name="LiteLLM_SpendLogs",
                            deadline=time.monotonic() + 30,
                        )
                    )
                    wait_deadline: Final = time.monotonic() + 3
                    try:
                        while True:
                            witnesses: Final = read_rows(
                                "SELECT a.pid, extract(epoch FROM "
                                "clock_timestamp()-a.query_start)::double precision AS age "
                                "FROM pg_stat_activity a WHERE %s = ANY(pg_blocking_pids(a.pid)) "
                                "AND a.wait_event_type = 'Lock' AND a.query LIKE '%%DELETE FROM%%'",
                                (blocker_pid,),
                                database_url=url,
                            )
                            if witnesses:
                                break
                            assert time.monotonic() < wait_deadline, "Cleanup DELETE never reached the held lock"
                            await asyncio.sleep(0.02)
                        assert len(witnesses) == 1
                        held_at: Final = time.monotonic()
                        age: Final = float(witnesses[0]["age"])
                        await asyncio.sleep(max(0, 5.6 - age))
                        held_seconds: Final = age + time.monotonic() - held_at
                        assert held_seconds >= 5.5, f"Lock released before the transaction boundary: {held_seconds}"
                        assert not operation.done(), "Cleanup DELETE completed while its required lock was held"
                    except BaseException:
                        operation.cancel()
                        await asyncio.gather(operation, return_exceptions=True)
                        raise
                    finally:
                        blocker.rollback()
                    result: Final = await asyncio.wait_for(operation, timeout=5)
                assert result.rows_deleted == 3
                assert not any("cleanup batch failed" in record.message for record in caplog.records)
                assert read_rows(
                    f"SELECT request_id FROM {table.as_string(setup)} ORDER BY request_id",
                    (),
                    database_url=url,
                ) == [{"request_id": "fresh"}]
        finally:
            setup.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


async def test_size_rule_deletes_the_oldest_rows_until_under_the_target_and_does_not_refire_after_vacuum(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Deleting rows never shrinks the table file, so the size pass must stop on live bytes, not on
    pg_total_relation_size, taking the oldest rows first and keeping the tool index on the same cutoff. Once
    VACUUM has turned the deleted rows into free space the catalog no longer shows them as dead, and the
    files still measure the same; the next check must read what the last run freed from its saved count and
    leave the table alone instead of calling the whole file live again.
    """
    caplog.set_level(logging.INFO, logger="LiteLLM Proxy")
    schema: Final = f"integration_{uuid.uuid4().hex}"
    url: Final = os.environ["DATABASE_URL"]
    parsed: Final = urlsplit(url)
    scoped_url: Final = urlunsplit(
        parsed._replace(query=urlencode({**dict(parse_qsl(parsed.query)), "schema": schema}))
    )
    logs: Final = sql.Identifier(schema, "LiteLLM_SpendLogs")
    index: Final = sql.Identifier(schema, "LiteLLM_SpendLogToolIndex")
    config: Final = sql.Identifier(schema, "LiteLLM_Config")
    seeded: Final = 6000
    now: Final = datetime.now(timezone.utc).replace(tzinfo=None)
    stats_sql: Final = (
        "SELECT sum(n_live_tup)::int AS live, sum(n_dead_tup)::int AS dead, sum(n_tup_ins)::int AS inserted "
        "FROM pg_stat_user_tables "
        "WHERE schemaname = %s AND relname IN ('LiteLLM_SpendLogs', 'LiteLLM_SpendLogToolIndex')"
    )
    with psycopg.connect(url, autocommit=True) as setup:
        setup.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            setup.execute(
                sql.SQL(
                    'CREATE TABLE {} (request_id text, "startTime" timestamp NOT NULL, payload text, '
                    'PRIMARY KEY (request_id, "startTime")) '
                    "WITH (autovacuum_enabled = false, toast.autovacuum_enabled = false)"
                ).format(logs)
            )
            setup.execute(
                sql.SQL(
                    "CREATE TABLE {} (request_id text, tool_name text, start_time timestamp NOT NULL, "
                    "PRIMARY KEY (request_id, tool_name)) "
                    "WITH (autovacuum_enabled = false, toast.autovacuum_enabled = false)"
                ).format(index)
            )
            setup.execute(sql.SQL("CREATE TABLE {} (param_name text PRIMARY KEY, param_value jsonb)").format(config))
            setup.execute(
                sql.SQL(
                    "INSERT INTO {} SELECT 'req-' || lpad(i::text, 6, '0'), %s - (%s - i) * interval '1 minute', "
                    "repeat('x', 1000) FROM generate_series(1, %s) AS i"
                ).format(logs),
                (now, seeded, seeded),
            )
            setup.execute(
                sql.SQL(
                    "INSERT INTO {} SELECT request_id, 'tool', \"startTime\" FROM {} WHERE right(request_id, 1) = '0'"
                ).format(index, logs)
            )
            index_rows: Final = seeded // 10
            inserts_deadline: Final = time.monotonic() + 10
            while True:
                # a backend only ships its pending row counters when it runs another command, so give the
                # seeding connection one; the size rule rolls its count forward from n_tup_ins, which must
                # show the seed inserts before ANALYZE sets the live estimate or the two add up to double
                setup.execute("SELECT 1")
                (inserts,) = read_rows(stats_sql, (schema,))
                if inserts["inserted"] == seeded + index_rows:
                    break
                assert time.monotonic() < inserts_deadline, f"row statistics never saw the seed inserts: {inserts}"
                await asyncio.sleep(0.1)
            setup.execute(sql.SQL("ANALYZE {}").format(logs))
            setup.execute(sql.SQL("ANALYZE {}").format(index))
            stats_deadline: Final = time.monotonic() + 10
            while True:
                setup.execute("SELECT 1")
                (stats,) = read_rows(stats_sql, (schema,))
                if stats["live"] == seeded + index_rows:
                    break
                assert time.monotonic() < stats_deadline, f"row statistics never caught up with ANALYZE: {stats}"
                await asyncio.sleep(0.1)
            (allocated,) = read_rows(
                "SELECT (pg_total_relation_size(%s::regclass) + pg_total_relation_size(%s::regclass))::bigint "
                "AS allocated",
                (logs.as_string(setup), index.as_string(setup)),
            )
            allocated_before: Final = int(str(allocated["allocated"]))
            assert allocated_before > 0

            cleanup: Final = SpendLogCleanup(
                general_settings={
                    # trigger below what is there, clean down to half of it
                    "maximum_spend_logs_size": str(allocated_before * 3 // 4),
                    "maximum_spend_logs_cleanup_target_size": str(allocated_before // 2),
                    "maximum_spend_logs_cleanup_batch_size": 100,
                }
            )

            async def size_check() -> None:
                async with connected_proxy_database(scoped_url, writer_connections=1) as client:
                    await cleanup.cleanup_spend_logs_by_size(client)

            await size_check()

            remaining: Final = read_rows(
                f'SELECT request_id FROM {logs.as_string(setup)} ORDER BY "startTime"',
                (),
            )
            # half the bytes is half the rows: the oldest 3000 spend logs and their 300 index rows go, counted
            # from the deletes themselves, so the stats collector's lag cannot make the run overshoot. A page the
            # files grew by between this measurement and the run's probe costs at most one more batch
            assert 2900 <= len(remaining) <= 3000, f"{len(remaining)} spend logs remain, expected 3000 less one batch"
            assert remaining[0]["request_id"] == f"req-{seeded - len(remaining) + 1:06d}"
            assert remaining[-1]["request_id"] == f"req-{seeded:06d}"
            (orphans,) = read_rows(
                f"SELECT count(*)::int AS n FROM {index.as_string(setup)} i "
                f"WHERE NOT EXISTS (SELECT 1 FROM {logs.as_string(setup)} l WHERE l.request_id = i.request_id)",
                (),
            )
            assert orphans["n"] == 0
            (kept_index,) = read_rows(f"SELECT count(*)::int AS n FROM {index.as_string(setup)}", ())
            assert kept_index["n"] == len(remaining) // 10
            summary: Final = next(
                record.getMessage()
                for record in caplog.records
                if "Spend log cleanup run finished" in record.getMessage()
            )
            assert "target_reached=true" in summary
            assert f"allocated_before={allocated_before}" in summary
            # the file did not shrink: that is the whole reason the reclaimable count exists
            assert f"allocated_after={allocated_before}" in summary
            assert "VACUUM FULL or pg_repack" in summary

            deletes_deadline: Final = time.monotonic() + 10
            while True:
                (after_deletes,) = read_rows(stats_sql, (schema,))
                if after_deletes["dead"] == 3300:
                    break
                assert time.monotonic() < deletes_deadline, f"row statistics never saw the deletes: {after_deletes}"
                await asyncio.sleep(0.1)
            setup.execute(sql.SQL("VACUUM (ANALYZE) {}").format(logs))
            setup.execute(sql.SQL("VACUUM (ANALYZE) {}").format(index))
            vacuum_deadline: Final = time.monotonic() + 10
            while True:
                (after_vacuum,) = read_rows(stats_sql, (schema,))
                if after_vacuum["dead"] == 0:
                    break
                assert time.monotonic() < vacuum_deadline, f"row statistics never caught up with VACUUM: {after_vacuum}"
                await asyncio.sleep(0.1)
            caplog.clear()

            await size_check()

            (still_there,) = read_rows(f"SELECT count(*)::int AS n FROM {logs.as_string(setup)}", ())
            assert still_there["n"] == len(remaining), (
                "the second check deleted rows the first one had already brought under the limit"
            )
            assert any("is under maximum_spend_logs_size" in record.getMessage() for record in caplog.records)
        finally:
            setup.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize(
    ("target", "ids", "column"),
    (
        ("LiteLLM_SpendLogs", ("request_id",), "startTime"),
        ("LiteLLM_SpendLogToolIndex", ("request_id", "tool_name"), "start_time"),
        ("LiteLLM_SpendLogGuardrailIndex", ("request_id", "guardrail_id"), "start_time"),
        ("LiteLLM_AutoRouterSession", ("api_key", "session_id", "router_name"), "last_turn_at"),
        ("LiteLLM_AutoRouterUserSession", ("user_id", "api_key", "session_id", "router_name"), "last_turn_at"),
        ("LiteLLM_AutoRouterDailySpend", ("api_key", "user_id", "router_name", "router_type"), "date"),
        ("LiteLLM_HealthCheckTable", ("health_check_id",), "checked_at"),
        ("LiteLLM_DailyTagSpend", ("id",), "date"),
    ),
)
async def test_expiration_caps_both_operations_and_preserves_the_exact_cutoff(
    target: str, ids: tuple[str, ...], column: str
) -> None:
    from litellm.repositories.rows import RetentionRowsRepository

    with private_schema() as (setup, schema, url):
        table: Final = sql.Identifier(schema, target)
        day: Final = column == "date"
        key_fields: Final = sql.SQL(", ").join(sql.SQL("{} text").format(sql.Identifier(key)) for key in ids)
        setup.execute(
            sql.SQL("CREATE TABLE {} ({},{} {}, marker integer)").format(
                table, key_fields, sql.Identifier(column), sql.SQL("text") if day else sql.SQL("timestamp")
            )
        )
        instant: Final = datetime(2026, 1, 2, 0, 0, 0, 987000)
        cutoff: Final = (
            instant.date().isoformat()
            if day
            else instant.replace(tzinfo=timezone.utc, microsecond=987654).astimezone(
                timezone(timedelta(hours=5, minutes=30))
            )
        )
        seed: Final = sql.SQL("INSERT INTO {} VALUES ({})").format(
            table, sql.SQL(",").join(sql.Placeholder() for _ in range(len(ids) + 2))
        )
        varied_key: Final = {
            "LiteLLM_SpendLogs": None,
            "LiteLLM_SpendLogToolIndex": "tool_name",
            "LiteLLM_SpendLogGuardrailIndex": "guardrail_id",
            "LiteLLM_AutoRouterDailySpend": None,
        }.get(target, ids[0])
        for delta in (-2, -1, 0, 1):
            timestamp: Final = (
                (instant + timedelta(days=delta)).date().isoformat() if day else instant + timedelta(milliseconds=delta)
            )
            identity: Final = tuple(f"row-{delta}" if key == varied_key else "shared" for key in ids)
            setup.execute(seed, (*identity, timestamp, delta))
        async with connected_proxy_database(url, writer_connections=1) as client:
            rows: Final = RetentionRowsRepository(client)
            assert await rows.count_expired(target, cutoff, 1) == 1
            assert await rows.count_expired(target, cutoff, 10) == 2
            assert await rows.delete_expired(target, cutoff, 1) == 1
            assert await rows.count_expired(target, cutoff, 10) == 1
            assert await rows.delete_expired(target, cutoff, 10) == 1
            assert await rows.delete_expired(target, cutoff, 10) == 0
        assert setup.execute(sql.SQL("SELECT marker FROM {} ORDER BY 1").format(table)).fetchall() == [(0,), (1,)]


async def test_each_retention_operation_reports_its_table_and_size_counts_both_tables() -> None:
    from litellm.proxy.db.db_transaction_queue.spend_logs_partition_manager import SpendLogsPartitionManager
    from litellm.repositories.rows import RetentionRowsRepository

    with private_schema("LiteLLM_SpendLogs", "LiteLLM_SpendLogToolIndex") as (setup, schema, url):
        logs: Final = sql.Identifier(schema, "LiteLLM_SpendLogs")
        tools: Final = sql.Identifier(schema, "LiteLLM_SpendLogToolIndex")
        async with connected_proxy_database(url, writer_connections=1) as client:
            cleaner: Final = SpendLogCleanup(general_settings={})
            deadline: Final = time.monotonic() + 30
            with recorded_database_events() as events:
                assert not await SpendLogsPartitionManager().is_partitioned(client, lambda: 2000)
                assert (
                    await cleaner._execute_delete_batch(
                        client, datetime.now(timezone.utc), "LiteLLM_SpendLogs", deadline
                    )
                    == 0
                )
                await RetentionRowsRepository(client).analyze()
                probe: Final = await cleaner._probe_storage(client, deadline)
            assert probe is not None
            size: Final = setup.execute(
                "SELECT pg_total_relation_size(%s::regclass) + pg_total_relation_size(%s::regclass)",
                (logs.as_string(), tools.as_string()),
            ).fetchone()
            assert size == (probe.allocated_bytes,)
            assert events.spans("cleanup_expired_rows") == ("postgres.delete LiteLLM_SpendLogs",)
            assert events.spans("check_spend_log_partitioning") == ("postgres.select LiteLLM_SpendLogs",)


@pytest.fixture(scope="module")
def deadlines_db() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_session_and_grace_expiration_agree_with_draft_visibility_between_milliseconds(deadlines_db: str) -> None:
    from litellm.proxy.mcp_server.db import MCPApprovalStatus

    due: Final = datetime(2025, 3, 4, 0, 0, 0, 999000, tzinfo=timezone.utc)
    after: Final = (due + timedelta(microseconds=1)).astimezone(timezone(timedelta(hours=5, minutes=30)))
    stamp: Final = due.replace(tzinfo=None)
    draft: Final = MCPApprovalStatus.draft.value
    with psycopg.connect(deadlines_db, autocommit=True) as db:
        db.execute(
            """INSERT INTO "LiteLLM_VerificationToken" (token,team_id,expires) VALUES ('session','ui',%s)""",
            (stamp,),
        )
        db.execute(
            """INSERT INTO "LiteLLM_DeprecatedVerificationToken" (id,token,active_token_id,revoke_at)
               VALUES ('grace','retired','session',%s)""",
            (stamp,),
        )
        db.execute(
            """INSERT INTO "LiteLLM_MCPServerTable" (server_id,approval_status,updated_at) VALUES ('draft',%s,%s)""",
            (draft, stamp),
        )
        async with connected_proxy_database(deadlines_db) as client:
            keys: Final = database_rows.KeyLookupRowsRepository(client)
            grace: Final = database_rows.DeprecatedVerificationTokenRowsRepository(client)
            servers: Final = database_rows.McpServerRowsRepository(client)
            assert not await keys.records_by_team_id_and_expires_lt_take("ui", due, 1)
            assert await grace.delete_rows_by_revoke_at_lt(due) == 0
            assert await servers.recent_draft("draft", draft, due)
            expired: Final = await keys.records_by_team_id_and_expires_lt_take("ui", after, 1)
            assert [key.token for key in expired] == ["session"]
            assert await grace.delete_rows_by_revoke_at_lt(after) == 1
            assert not await servers.recent_draft("draft", draft, after)


@pytest.mark.asyncio
async def test_only_overdue_responses_and_batches_can_change_status_between_milliseconds(deadlines_db: str) -> None:
    due: Final = datetime(2025, 3, 4, 12, 0, 0, 120000, tzinfo=timezone.utc)
    after: Final = due + timedelta(microseconds=999)
    with psycopg.connect(deadlines_db, autocommit=True) as db:
        for label, shift in (("earlier", 0), ("later", 1)):
            stamp: Final = due.replace(tzinfo=None) + timedelta(milliseconds=shift)
            for kind in ("response", "batch"):
                name: Final = f"{kind}-{label}"
                db.execute(
                    """INSERT INTO "LiteLLM_ManagedObjectTable"
                       (id,unified_object_id,model_object_id,file_object,file_purpose,status,created_at,updated_at)
                       VALUES (%s,%s,%s,'{}',%s,'in_progress',%s,%s)""",
                    (name, name, name, kind, stamp, stamp),
                )
        async with connected_proxy_database(deadlines_db) as client:
            objects: Final = database_rows.ManagedObjectRowsRepository(client)
            assert await objects.expire_stale_responses(due, 2) == 0
            assert await objects.expire_stale_responses(after, 2) == 1
            for batch, cutoff, count in (
                ("batch-later", after, 0),
                ("batch-earlier", due, 0),
                ("batch-earlier", after, 1),
            ):
                assert (
                    await objects.advance_batch_if_unchanged(batch, "in_progress", cutoff, "{}", "failed", None)
                    == count
                )
        assert db.execute("""SELECT id,status FROM "LiteLLM_ManagedObjectTable" ORDER BY id""").fetchall() == [
            ("batch-earlier", "failed"),
            ("batch-later", "in_progress"),
            ("response-earlier", "stale_expired"),
            ("response-later", "in_progress"),
        ]


@pytest.mark.asyncio
async def test_retirement_and_spend_pruning_keep_rows_at_the_cutoff_until_time_advances(deadlines_db: str) -> None:
    from litellm.proxy.db.baseline_accounting import BaselineAccountingStore

    due: Final = datetime(2025, 3, 4, 12, tzinfo=timezone.utc)
    stamp: Final = due.replace(tzinfo=None)
    day: Final = due.date().isoformat()
    with psycopg.connect(deadlines_db, autocommit=True) as db:
        db.execute(
            """INSERT INTO "LiteLLM_AutoRouterBaselineComparison"
               (scope,api_key,session_id,router_name,initial_equivalent,updated_at)
               VALUES ('scope','owner','session','router',true,%s)""",
            (stamp,),
        )
        db.execute(
            """INSERT INTO "LiteLLM_AutoRouterBaselineObservation" (request_id,scope,started_at,revision,data)
               VALUES ('request','scope',0,1,'{}')"""
        )
        db.execute(
            """INSERT INTO "LiteLLM_DailyTeamSpend" (id,date,api_key,model,updated_at)
               VALUES ('spend',%s,'owner','deployment',%s)""",
            (day, stamp),
        )
        async with connected_proxy_database(deadlines_db) as client:
            store: Final = BaselineAccountingStore.for_client(client)
            spend: Final = database_rows.DailyTeamSpendRowsRepository(client)
            for cutoff, retired in ((due, False), (due + timedelta(microseconds=1), True)):
                await store.retire_before(cutoff, 1, 5000)
                deleted: Final = await spend.prune_unpriced_deployments(day, "owner", cutoff, ("deployment",))
                assert deleted == int(retired)
                assert db.execute(
                    """SELECT retired, EXISTS (SELECT 1 FROM "LiteLLM_AutoRouterBaselineObservation")
                       FROM "LiteLLM_AutoRouterBaselineComparison" """
                ).fetchone() == (retired, not retired)
