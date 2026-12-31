import hashlib
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import Final

import psycopg
import pytest
from litellm_proxy_extras import migration_data_checks, migration_dry_run, request_log_indexes
from litellm_proxy_extras.migration_lock import (
    DB_PUSH_LOCK_KEY,
    MIGRATION_LOCK_KEY,
    MIGRATION_SESSION_PREFIX,
    migration_environment,
    migration_lock,
    tagged_environment,
)
from litellm_proxy_extras.migration_recovery import (
    recover_completed_migration,
    roll_back_interrupted_additive_migration,
    roll_back_killed_migration,
    roll_back_replayable_failed_migration,
)
from litellm_proxy_extras.request_log_indexes import (
    END_USER_RESTRICTED_PREDICATE,
    REQUEST_LOG_INDEXES,
    IndexBuild,
    RequestLogIndex,
    build_index_on_partitioned_table,
    ensure_request_log_indexes,
)
from litellm_proxy_extras.utils import ProxyExtrasDBManager
from psycopg import sql
from psycopg.abc import Params, QueryNoTemplate
from psycopg.conninfo import make_conninfo
from psycopg.rows import class_row

from litellm.constants import SPEND_LOG_PARTITION_PRECREATE_AHEAD
from litellm.proxy.db.db_transaction_queue.spend_logs_partition_manager import upcoming_partitions
from tests.integration._support.process import kill_process_group

pytestmark = pytest.mark.timeout(900)

requires_db: Final = pytest.mark.skipif(
    "DATABASE_URL" not in os.environ,
    reason="requires a postgres database (DATABASE_URL)",
)

REPO: Final = Path(__file__).resolve().parents[4]
PACKAGE: Final = REPO / "litellm" / "proxy-extras" / "litellm_proxy_extras"
PARTITION_SCRIPT: Final = REPO / "litellm/scripts" / "db" / "partition_spend_logs.sql"
UNPARTITION_SCRIPT: Final = PARTITION_SCRIPT.with_name("unpartition_spend_logs.sql")
END_USER_RESTRICTED_QUERY: Final = (
    REPO / "litellm/rust/crates/repositories/src/end_user/queries/find_restricted_end_user_ids.sql"
).read_text()
API_KEY_INDEX_MIGRATION: Final = "20260823000000_add_spend_logs_api_key_starttime_index"
CALL_ID_INDEX_MIGRATION: Final = "20260831120001_spend_logs_litellm_call_id_index"
TOOL_INDEX_MIGRATION: Final = "20260226120000_add_spend_log_tool_index"
AGENT_IDENTITY_MIGRATION: Final = "20260921190000_agent_identity"
KILLED_MIGRATION: Final = "20991231000000_killed_at_the_deploy_time_limit"
ROLES_MIGRATION: Final = "20261218120000_roles"
ROLES_SCRIPT: Final = PACKAGE / "migrations" / ROLES_MIGRATION / "migration.sql"
ROLES_CHECKSUM: Final = hashlib.sha256(ROLES_SCRIPT.read_bytes()).hexdigest()
MEMORY_OWNER_DELETION_MIGRATION: Final = "20261221010000_memory_owner_deletion"
API_KEY_INDEX: Final = "LiteLLM_SpendLogs_api_key_startTime_idx"
CALL_ID_INDEX: Final = "LiteLLM_SpendLogs_litellm_call_id_idx"
SPEND_LOG_INDEXES: Final = tuple(index for index in REQUEST_LOG_INDEXES if index.table == "LiteLLM_SpendLogs")
ERROR_INDEX_SUFFIX: Final = "error_code_startTime_idx"
ERROR_INDEX: Final = f"LiteLLM_SpendLogs_{ERROR_INDEX_SUFFIX}"
START_TIME_INDEX: Final = "LiteLLM_SpendLogs_startTime_idx"
PARTITIONED_PARENT_ERROR: Final = 'cannot create index on partitioned table "LiteLLM_SpendLogs" concurrently'
ORIGINAL_MIGRATION_SQL: Final = MappingProxyType(
    {
        "20250510142544_add_session_id_index_spend_logs": (
            'CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLogs_session_id_idx" ON "LiteLLM_SpendLogs"("session_id");\n'
        ),
        TOOL_INDEX_MIGRATION: (
            "-- CreateTable\n"
            'CREATE TABLE IF NOT EXISTS "LiteLLM_SpendLogToolIndex" (\n'
            '    "request_id" TEXT NOT NULL,\n'
            '    "tool_name" TEXT NOT NULL,\n'
            '    "start_time" TIMESTAMP(3) NOT NULL,\n'
            "\n"
            '    CONSTRAINT "LiteLLM_SpendLogToolIndex_pkey" PRIMARY KEY ("request_id","tool_name")\n'
            ");\n\n"
            "-- CreateIndex\n"
            'CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLogToolIndex_tool_name_start_time_idx" '
            'ON "LiteLLM_SpendLogToolIndex"("tool_name", "start_time");\n'
        ),
        "20260228100000_add_spend_logs_composite_index": (
            'CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLogs_startTime_request_id_idx" '
            'ON "LiteLLM_SpendLogs"("startTime", "request_id");\n'
        ),
        "20260724000000_add_spend_log_tool_index_start_time_idx": (
            'CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLogToolIndex_start_time_idx" '
            'ON "LiteLLM_SpendLogToolIndex"("start_time");\n'
        ),
        API_KEY_INDEX_MIGRATION: (
            "-- CreateIndex\n"
            'CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLogs_api_key_startTime_idx" '
            'ON "LiteLLM_SpendLogs"("api_key", "startTime");\n'
        ),
        CALL_ID_INDEX_MIGRATION: (
            "-- CreateIndex\n"
            'CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_SpendLogs_litellm_call_id_idx" '
            'ON "LiteLLM_SpendLogs"("litellm_call_id");\n'
        ),
    }
)
CALL_ID_INDEX_DEFINITION: Final = next(index for index in REQUEST_LOG_INDEXES if index.name == CALL_ID_INDEX)
ERROR_INDEX_DEFINITION: Final = next(index for index in REQUEST_LOG_INDEXES if index.name == ERROR_INDEX)
END_USER_INDEX: Final = next(index for index in REQUEST_LOG_INDEXES if index.table == "LiteLLM_EndUserTable")
USER_INDEX: Final = "LiteLLM_SpendLogs_user_startTime_idx"
USER_INDEX_DEFINITION: Final = next(index for index in REQUEST_LOG_INDEXES if index.name == USER_INDEX)
RELEASES: Final = pytest.mark.parametrize(
    "release", (API_KEY_INDEX_MIGRATION, CALL_ID_INDEX_MIGRATION), ids=("v1.102.1", "v1.103.0")
)
PARTITIONS: Final = MappingProxyType(
    {
        "LiteLLM_SpendLogs_p2026_08": ("2026-08-01", "2026-09-01"),
        "LiteLLM_SpendLogs_p2026_09": ("2026-09-01", "2026-10-01"),
    }
)
DEFAULT_PARTITION: Final = "LiteLLM_SpendLogs_pdefault"
RUNBOOK_DAY: Final = date(2026, 1, 15)
RUNBOOK_TODAY: Final = "today CONSTANT date := (now() AT TIME ZONE 'UTC')::date;"
RUNBOOK_INTERVAL: Final = "partition_interval CONSTANT text := 'day';"
ROWS_PER_PARTITION: Final = 200
SEEDED_ROWS: Final = 50
RESOLVERS: Final = pytest.mark.parametrize("use_v2_resolver", (True, False), ids=("v2", "v1"))


def _base_url() -> str:
    return os.environ["DATABASE_URL"].split("?")[0]


def _migrate_deploy(database_url: str, schema: Path) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)],
        capture_output=True,
        text=True,
        env={**os.environ, "DATABASE_URL": database_url},
    )


def _release_layout(prisma_dir: Path, before: str) -> Path:
    """The shipped migrations older than `before`, with index migrations written the way
    the releases that shipped them did: the Prisma layout of a proxy on that release."""
    (prisma_dir / "migrations").mkdir(parents=True)
    shutil.copy(PACKAGE / "schema.prisma", prisma_dir / "schema.prisma")
    for migration in sorted((PACKAGE / "migrations").iterdir()):
        if migration.is_dir() and migration.name < before:
            shutil.copytree(migration, prisma_dir / "migrations" / migration.name)
    for name, original in ORIGINAL_MIGRATION_SQL.items():
        if (prisma_dir / "migrations" / name).is_dir():
            (prisma_dir / "migrations" / name / "migration.sql").write_text(original)
    return prisma_dir / "schema.prisma"


def _deploy_release(database_url: str, prisma_dir: Path, before: str) -> None:
    deployed: Final = _migrate_deploy(database_url, _release_layout(prisma_dir, before))
    assert deployed.returncode == 0, deployed.stderr


def _insert_spend_log(
    conn: "psycopg.Connection[tuple[object, ...]]", request_id: str, day: str, table: str = "LiteLLM_SpendLogs"
) -> None:
    conn.execute(
        sql.SQL(
            'INSERT INTO {} ("request_id", "call_type", "startTime", "endTime", "api_key") VALUES (%s, %s, %s, %s, %s)'
        ).format(sql.Identifier(table)),
        (request_id, "acompletion", day, day, f"key-{request_id[-1]}"),
    )


def _runbook_on(day: date, interval: str = "day") -> bytes:
    script: Final = PARTITION_SCRIPT.read_text()
    assert RUNBOOK_TODAY in script and RUNBOOK_INTERVAL in script, "the runbook no longer sets today and the interval"
    return (
        script.replace(RUNBOOK_TODAY, f"today CONSTANT date := '{day}';")
        .replace(RUNBOOK_INTERVAL, f"partition_interval CONSTANT text := '{interval}';")
        .encode()
    )


def _partition_spend_logs(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(_runbook_on(RUNBOOK_DAY))
        for partition, (start, stop) in PARTITIONS.items():
            conn.execute(
                sql.SQL('CREATE TABLE {} PARTITION OF "LiteLLM_SpendLogs" FOR VALUES FROM ({}) TO ({})').format(
                    sql.Identifier(partition), sql.Literal(start), sql.Literal(stop)
                )
            )
            for row in range(ROWS_PER_PARTITION):
                _insert_spend_log(conn, f"{partition}-{row}", start)
        for row in range(ROWS_PER_PARTITION):
            _insert_spend_log(conn, f"default-{row}", "2020-01-01")


@pytest.fixture
def release() -> str:
    """The first migration a database has not applied yet; the v1.103.0 shape unless a test parametrizes it."""
    return CALL_ID_INDEX_MIGRATION


@pytest.fixture
def scratch_database(release: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[str]:
    """A deployment stopped before `release`, with DATABASE_URL pointed at it so
    ProxyExtrasDBManager upgrades it like a booting proxy."""
    admin_url: Final = _base_url()
    name: Final = f"spend_logs_index_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    database_url: Final = f"{admin_url.rsplit('/', 1)[0]}/{name}"
    try:
        _deploy_release(database_url, tmp_path / "prisma", release)
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute(
                'ALTER TABLE "LiteLLM_EndUserTable" ADD COLUMN IF NOT EXISTS models TEXT[] DEFAULT ARRAY[]::TEXT[]'
            )
        monkeypatch.delenv("DIRECT_URL", raising=False)
        monkeypatch.setenv("DATABASE_URL", database_url)
        yield database_url
    finally:
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def partitioned_database(scratch_database: str) -> str:
    _partition_spend_logs(scratch_database)
    return scratch_database


def _fail_the_call_id_migration_like_the_shipped_release(database_url: str, tmp_path: Path) -> None:
    """Boot the original v1.103.0 layout once: its CONCURRENTLY statement fails on the
    partitioned parent and leaves the call_id ledger row unfinished."""
    failed: Final = _migrate_deploy(database_url, _release_layout(tmp_path / "v1.103.0", "99999999999999"))
    assert failed.returncode != 0 and PARTITIONED_PARENT_ERROR in failed.stderr, failed.stderr
    assert _ledger(database_url)[CALL_ID_INDEX_MIGRATION] == (False, False)


def _leave_the_tool_index_migration_unfinished(database_url: str, checksum: str) -> None:
    original: Final = ORIGINAL_MIGRATION_SQL[TOOL_INDEX_MIGRATION]
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("DELETE FROM _prisma_migrations WHERE migration_name = %s", (TOOL_INDEX_MIGRATION,))
        conn.execute('DROP TABLE "LiteLLM_SpendLogToolIndex"')
        conn.execute(original)
        conn.execute(
            "INSERT INTO _prisma_migrations "
            "(id, checksum, migration_name, logs, started_at, applied_steps_count) "
            "VALUES (%s, %s, %s, '', current_timestamp, 1)",
            (str(uuid.uuid4()), checksum, TOOL_INDEX_MIGRATION),
        )


def _recover_tool_index_migration(database_url: str) -> bool:
    migration: Final = PACKAGE / "migrations" / TOOL_INDEX_MIGRATION / "migration.sql"
    with migration_lock(database_url) as coordinator:
        return recover_completed_migration(coordinator, "public", migration)


@dataclass(frozen=True, slots=True)
class _IndexRow:
    name: str
    valid: bool


@dataclass(frozen=True, slots=True)
class _AttachedRow:
    table: str
    index: str


@dataclass(frozen=True, slots=True)
class _LedgerRow:
    name: str
    finished: bool
    rolled_back: bool


@dataclass(frozen=True, slots=True)
class _OidRow:
    name: str
    oid: int


def _index_validity(database_url: str, suffix: str) -> Mapping[str, bool]:
    """index name -> indisvalid for every index ending in `suffix` on the SpendLogs parent or one of its partitions."""
    with psycopg.connect(database_url) as conn, conn.cursor(row_factory=class_row(_IndexRow)) as cursor:
        rows: Final = cursor.execute(
            "SELECT c.relname AS name, i.indisvalid AS valid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname LIKE %s AND (i.indrelid = to_regclass('\"LiteLLM_SpendLogs\"') OR i.indrelid IN "
            "(SELECT inhrelid FROM pg_inherits WHERE inhparent = to_regclass('\"LiteLLM_SpendLogs\"'))) "
            "ORDER BY c.relname",
            (f"%{suffix}",),
        ).fetchall()
    return MappingProxyType({row.name: row.valid for row in rows})


def _attached_children(database_url: str, parent_index: str) -> frozenset[tuple[str, str]]:
    """(partition, child index) pairs attached under the parent index."""
    with psycopg.connect(database_url) as conn, conn.cursor(row_factory=class_row(_AttachedRow)) as cursor:
        rows: Final = cursor.execute(
            'SELECT t.relname AS "table", c.relname AS index FROM pg_inherits i '
            "JOIN pg_class c ON c.oid = i.inhrelid JOIN pg_index x ON x.indexrelid = c.oid "
            "JOIN pg_class t ON t.oid = x.indrelid "
            "WHERE i.inhparent = to_regclass(%s)",
            (f'"{parent_index}"',),
        ).fetchall()
    return frozenset((row.table, row.index) for row in rows)


@dataclass(frozen=True, slots=True)
class _TableRow:
    name: str


def _indexed_table(database_url: str, index: str) -> "str | None":
    with psycopg.connect(database_url) as conn, conn.cursor(row_factory=class_row(_TableRow)) as cursor:
        row: Final = cursor.execute(
            "SELECT t.relname AS name FROM pg_index x JOIN pg_class t ON t.oid = x.indrelid "
            "WHERE x.indexrelid = to_regclass(%s)",
            (f'"{index}"',),
        ).fetchone()
    return None if row is None else row.name


def _ledger(database_url: str) -> Mapping[str, tuple[bool, bool]]:
    """migration name -> (finished, rolled back) for the newest ledger row of each migration."""
    with psycopg.connect(database_url) as conn, conn.cursor(row_factory=class_row(_LedgerRow)) as cursor:
        rows: Final = cursor.execute(
            "SELECT DISTINCT ON (migration_name) migration_name AS name, finished_at IS NOT NULL AS finished, "
            "rolled_back_at IS NOT NULL AS rolled_back FROM _prisma_migrations ORDER BY migration_name, started_at DESC"
        ).fetchall()
    return MappingProxyType({row.name: (row.finished, row.rolled_back) for row in rows})


def _index_oids(database_url: str, table: str = "LiteLLM_SpendLogs") -> Mapping[str, int]:
    """Index OIDs on a table and its partitions. Rebuilding an index changes its OID."""
    with psycopg.connect(database_url) as conn, conn.cursor(row_factory=class_row(_OidRow)) as cursor:
        rows: Final = cursor.execute(
            "SELECT c.relname AS name, c.oid::int AS oid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE i.indrelid = to_regclass(%s) OR i.indrelid IN "
            "(SELECT inhrelid FROM pg_inherits WHERE inhparent = to_regclass(%s))",
            (f'"{table}"', f'"{table}"'),
        ).fetchall()
    return MappingProxyType({row.name: row.oid for row in rows})


@dataclass(frozen=True, slots=True)
class _PredicateRow:
    predicate: "str | None"


def _index_predicate(database_url: str, index: str) -> "str | None":
    with psycopg.connect(database_url) as conn, conn.cursor(row_factory=class_row(_PredicateRow)) as cursor:
        row: Final = cursor.execute(
            "SELECT pg_get_expr(indpred, indrelid) AS predicate FROM pg_index WHERE indexrelid = to_regclass(%s)",
            (f'"{index}"',),
        ).fetchone()
    assert row is not None, index
    return row.predicate


def _migration_job(use_v2_resolver: bool) -> bool:
    return ProxyExtrasDBManager.run_migration_job(use_migrate=True, use_v2_resolver=use_v2_resolver)


def _assert_no_pending_migrations(database_url: str) -> None:
    status: Final = _migrate_deploy(database_url, PACKAGE / "schema.prisma")
    assert status.returncode == 0 and "No pending migrations" in status.stdout, status.stdout + status.stderr


def _assert_every_ledger_row_is_finished(database_url: str) -> Mapping[str, tuple[bool, bool]]:
    ledger: Final = _ledger(database_url)
    assert ledger[API_KEY_INDEX_MIGRATION] == (True, False) and ledger[CALL_ID_INDEX_MIGRATION] == (True, False)
    assert all(finished and not rolled_back for finished, rolled_back in ledger.values()), ledger
    return ledger


def _expected_children(partitions: tuple[str, ...], suffix: str) -> frozenset[tuple[str, str]]:
    return frozenset((partition, f"{partition}_{suffix}") for partition in partitions)


def _runbook_partitions() -> tuple[str, ...]:
    return tuple(name for name, _, _ in upcoming_partitions(RUNBOOK_DAY, "day", SPEND_LOG_PARTITION_PRECREATE_AHEAD))


def _assert_index_covers_every_partition(database_url: str, parent_index: str, suffix: str) -> None:
    partitions: Final = (*PARTITIONS, DEFAULT_PARTITION, *_runbook_partitions())
    assert _index_validity(database_url, suffix) == {parent_index: True} | {f"{p}_{suffix}": True for p in partitions}
    assert _attached_children(database_url, parent_index) == _expected_children(partitions, suffix)


@requires_db
@RESOLVERS
@RELEASES
def test_a_partitioned_spend_logs_upgrade_builds_every_index_per_partition_and_a_rerun_is_idempotent(
    partitioned_database: str, use_v2_resolver: bool
) -> None:
    assert _migration_job(use_v2_resolver) is True

    _assert_index_covers_every_partition(partitioned_database, API_KEY_INDEX, "api_key_startTime_idx")
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")
    _assert_index_covers_every_partition(partitioned_database, ERROR_INDEX, "error_code_startTime_idx")
    ledger: Final = _assert_every_ledger_row_is_finished(partitioned_database)
    _assert_no_pending_migrations(partitioned_database)
    oids: Final = _index_oids(partitioned_database)

    with psycopg.connect(partitioned_database, autocommit=True) as conn:
        conn.execute(
            'CREATE TABLE "LiteLLM_SpendLogs_p2026_10" PARTITION OF "LiteLLM_SpendLogs" '
            "FOR VALUES FROM ('2026-10-01') TO ('2026-11-01')"
        )
    inherited: Final = {
        index: "LiteLLM_SpendLogs_p2026_10" in {table for table, _ in _attached_children(partitioned_database, index)}
        for index in (API_KEY_INDEX, CALL_ID_INDEX, ERROR_INDEX)
    }
    assert all(inherited.values()), inherited

    assert _migration_job(use_v2_resolver) is True
    assert _ledger(partitioned_database) == ledger
    assert {name: oid for name, oid in _index_oids(partitioned_database).items() if name in oids} == oids


@requires_db
@RESOLVERS
@RELEASES
def test_a_plain_spend_logs_upgrade_builds_every_index_and_a_second_job_run_rebuilds_nothing(
    scratch_database: str, use_v2_resolver: bool
) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        for row in range(ROWS_PER_PARTITION):
            _insert_spend_log(conn, f"flat-{row}", "2026-09-01")

    assert _migration_job(use_v2_resolver) is True

    assert _index_validity(scratch_database, "api_key_startTime_idx") == {API_KEY_INDEX: True}
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}
    assert _index_validity(scratch_database, "error_code_startTime_idx") == {ERROR_INDEX: True}
    _assert_every_ledger_row_is_finished(scratch_database)
    _assert_no_pending_migrations(scratch_database)
    oids: Final = _index_oids(scratch_database)

    assert _migration_job(use_v2_resolver) is True
    assert _index_oids(scratch_database) == oids


@requires_db
@RESOLVERS
def test_a_database_that_applied_the_original_migration_files_sees_no_pending_migrations_and_no_rebuild(
    scratch_database: str, use_v2_resolver: bool, tmp_path: Path
) -> None:
    """A plain table upgraded on v1.103.0 applied both original files. The inert files in
    this build must neither re-run nor fail those rows, and the migration job must keep the
    indexes the migrations built."""
    deployed: Final = _migrate_deploy(scratch_database, _release_layout(tmp_path / "v1.103.0", "99999999999999"))
    assert deployed.returncode == 0, deployed.stderr
    before: Final = _ledger(scratch_database)
    assert before[API_KEY_INDEX_MIGRATION] == (True, False) and before[CALL_ID_INDEX_MIGRATION] == (True, False)
    oids: Final = _index_oids(scratch_database)
    assert {API_KEY_INDEX, CALL_ID_INDEX} <= set(oids)

    _assert_no_pending_migrations(scratch_database)
    assert _migration_job(use_v2_resolver) is True

    assert _ledger(scratch_database) == before
    after: Final = _index_oids(scratch_database)
    assert {name: oid for name, oid in after.items() if name in oids} == oids
    assert {index.name for index in SPEND_LOG_INDEXES} <= set(after)


@requires_db
@RESOLVERS
def test_a_failed_call_id_ledger_row_from_a_v1_103_boot_is_rolled_back_and_the_inert_file_applied(
    partitioned_database: str, use_v2_resolver: bool, tmp_path: Path
) -> None:
    _fail_the_call_id_migration_like_the_shipped_release(partitioned_database, tmp_path)

    assert _migration_job(use_v2_resolver) is True

    _assert_every_ledger_row_is_finished(partitioned_database)
    _assert_index_covers_every_partition(partitioned_database, API_KEY_INDEX, "api_key_startTime_idx")
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")
    _assert_no_pending_migrations(partitioned_database)
    with psycopg.connect(partitioned_database) as conn:
        rows: Final = conn.execute(
            "SELECT finished_at IS NOT NULL, rolled_back_at IS NOT NULL FROM _prisma_migrations "
            "WHERE migration_name = %s ORDER BY started_at",
            (CALL_ID_INDEX_MIGRATION,),
        ).fetchall()
    assert rows == [(False, True), (True, False)], rows


@requires_db
@pytest.mark.parametrize(
    "checksum,use_v2_migration_job,expected",
    (
        (hashlib.sha256(ORIGINAL_MIGRATION_SQL[TOOL_INDEX_MIGRATION].encode()).hexdigest(), True, True),
        (hashlib.sha256(b"unrelated checksum").hexdigest(), False, False),
    ),
    ids=("shipped-checksum", "unrelated-checksum"),
)
def test_tool_index_recovery_accepts_only_the_shipped_checksum(
    scratch_database: str, checksum: str, use_v2_migration_job: bool, expected: bool
) -> None:
    _leave_the_tool_index_migration_unfinished(scratch_database, checksum)

    recovered: Final = _migration_job(True) if use_v2_migration_job else _recover_tool_index_migration(scratch_database)

    assert recovered is expected
    with psycopg.connect(scratch_database) as conn:
        row: Final = conn.execute(
            "SELECT checksum, finished_at IS NOT NULL FROM _prisma_migrations WHERE migration_name = %s",
            (TOOL_INDEX_MIGRATION,),
        ).fetchone()
    assert row == (checksum, expected)


def _fail_the_tool_index_migration(database_url: str, checksum: str) -> None:
    """The ledger row an interrupted blocking CREATE INDEX leaves: nothing applied, the table rolled back with it."""
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("DELETE FROM _prisma_migrations WHERE migration_name = %s", (TOOL_INDEX_MIGRATION,))
        conn.execute('DROP TABLE "LiteLLM_SpendLogToolIndex"')
        conn.execute(
            "INSERT INTO _prisma_migrations "
            "(id, checksum, migration_name, logs, started_at, applied_steps_count) "
            "VALUES (%s, %s, %s, 'canceling statement due to user request', current_timestamp, 0)",
            (str(uuid.uuid4()), checksum, TOOL_INDEX_MIGRATION),
        )


@requires_db
def test_a_failed_tool_index_run_of_the_shipped_file_is_rolled_back_and_its_indexes_built_by_the_job(
    scratch_database: str,
) -> None:
    _fail_the_tool_index_migration(
        scratch_database, hashlib.sha256(ORIGINAL_MIGRATION_SQL[TOOL_INDEX_MIGRATION].encode()).hexdigest()
    )

    assert _migration_job(True) is True

    _assert_no_pending_migrations(scratch_database)
    with psycopg.connect(scratch_database) as conn:
        rows: Final = conn.execute(
            "SELECT finished_at IS NOT NULL, rolled_back_at IS NOT NULL FROM _prisma_migrations "
            "WHERE migration_name = %s ORDER BY started_at",
            (TOOL_INDEX_MIGRATION,),
        ).fetchall()
        indexes: Final = conn.execute(
            "SELECT c.relname, i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE i.indrelid = '\"LiteLLM_SpendLogToolIndex\"'::regclass AND NOT i.indisprimary ORDER BY 1"
        ).fetchall()
    assert rows == [(False, True), (True, False)], rows
    assert indexes == [
        ("LiteLLM_SpendLogToolIndex_start_time_idx", True),
        ("LiteLLM_SpendLogToolIndex_tool_name_start_time_idx", True),
    ], indexes


@requires_db
def test_a_failed_tool_index_row_with_an_unknown_checksum_is_left_for_the_operator(scratch_database: str) -> None:
    _fail_the_tool_index_migration(scratch_database, hashlib.sha256(b"unrelated checksum").hexdigest())

    with migration_lock(scratch_database) as coordinator:
        assert (
            roll_back_replayable_failed_migration(
                coordinator, "public", PACKAGE / "migrations" / TOOL_INDEX_MIGRATION / "migration.sql"
            )
            is False
        )

    assert _ledger(scratch_database)[TOOL_INDEX_MIGRATION] == (False, False)


@requires_db
def test_a_failed_row_whose_migration_still_runs_sql_in_this_build_is_left_for_the_operator(
    partitioned_database: str, tmp_path: Path
) -> None:
    _fail_the_call_id_migration_like_the_shipped_release(partitioned_database, tmp_path)
    still_building: Final = tmp_path / "edited" / CALL_ID_INDEX_MIGRATION / "migration.sql"
    still_building.parent.mkdir(parents=True)
    still_building.write_text(ORIGINAL_MIGRATION_SQL[CALL_ID_INDEX_MIGRATION])

    with migration_lock(partitioned_database) as coordinator:
        assert roll_back_replayable_failed_migration(coordinator, "public", still_building) is False

    assert _ledger(partitioned_database)[CALL_ID_INDEX_MIGRATION] == (False, False)


@requires_db
def test_a_migration_without_a_failed_row_is_not_touched(partitioned_database: str) -> None:
    inert: Final = PACKAGE / "migrations" / CALL_ID_INDEX_MIGRATION / "migration.sql"
    before: Final = _ledger(partitioned_database)

    with migration_lock(partitioned_database) as coordinator:
        assert roll_back_replayable_failed_migration(coordinator, "public", inert) is False

    assert _ledger(partitioned_database) == before


def _ledger_rows(database_url: str, migration: str) -> list[tuple[bool, bool]]:
    """(finished, rolled back) for every ledger row of one migration, oldest first."""
    with psycopg.connect(database_url) as conn, conn.cursor(row_factory=class_row(_LedgerRow)) as cursor:
        rows: Final = cursor.execute(
            "SELECT migration_name AS name, finished_at IS NOT NULL AS finished, "
            "rolled_back_at IS NOT NULL AS rolled_back FROM _prisma_migrations "
            "WHERE migration_name = %s ORDER BY started_at",
            (migration,),
        ).fetchall()
    return [(row.finished, row.rolled_back) for row in rows]


def _spend_logs_columns(database_url: str) -> frozenset[str]:
    with psycopg.connect(database_url) as conn:
        rows: Final = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'LiteLLM_SpendLogs'"
        ).fetchall()
    return frozenset(str(row[0]) for row in rows)


def _sessions_named(database_url: str, pattern: str) -> list[tuple[str, str | None]]:
    """(application name, what it waits on) for every session of this database whose name matches."""
    with psycopg.connect(database_url) as conn:
        rows: Final = conn.execute(
            "SELECT application_name, wait_event_type FROM pg_stat_activity "
            "WHERE datname = current_database() AND application_name LIKE %s",
            (pattern,),
        ).fetchall()
    return [(str(name), None if waits_on is None else str(waits_on)) for name, waits_on in rows]


def _wait_until(condition: Callable[[], bool], what: str, seconds: float = 180.0) -> None:
    deadline: Final = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail(f"timed out after {seconds}s waiting until {what}")
        time.sleep(0.2)


def _start_a_ledger_row(
    connection: "psycopg.Connection[tuple[object, ...]]", logs: str | None, applied_steps: int, age: str
) -> None:
    connection.execute(
        "INSERT INTO _prisma_migrations (id, checksum, migration_name, logs, started_at, applied_steps_count) "
        "VALUES (%s, 'checksum', %s, %s, current_timestamp - %s::interval, %s)",
        (str(uuid.uuid4()), KILLED_MIGRATION, logs, age, applied_steps),
    )


@requires_db
def test_a_migration_killed_at_the_deploy_time_limit_is_rolled_back_and_applied_once_the_table_lock_is_free(
    scratch_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _migration_job(True) is True
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute("DELETE FROM _prisma_migrations WHERE migration_name = %s", (AGENT_IDENTITY_MIGRATION,))
        conn.execute('ALTER TABLE "LiteLLM_SpendLogs" DROP COLUMN billing_agent_id')
    monkeypatch.setenv("LITELLM_PRISMA_MIGRATE_DEPLOY_TIMEOUT", "20")
    reader: Final = _pin_a_snapshot_on(scratch_database, "LiteLLM_SpendLogs")

    def release_the_table_once_the_killed_run_is_rolled_back() -> None:
        try:
            _wait_until(
                lambda: _ledger_rows(scratch_database, AGENT_IDENTITY_MIGRATION) == [(False, True)],
                "the migration killed at the time limit is marked rolled back",
            )
        finally:
            reader.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        released: Final = pool.submit(release_the_table_once_the_killed_run_is_rolled_back)
        finished: Final = _migration_job(True)
        released.result()

    assert finished is True
    assert _ledger_rows(scratch_database, AGENT_IDENTITY_MIGRATION) == [(False, True), (True, False)]
    assert "billing_agent_id" in _spend_logs_columns(scratch_database)
    assert _sessions_named(scratch_database, "litellm-migrate-%") == []
    _assert_no_pending_migrations(scratch_database)


@requires_db
def test_the_session_a_killed_deploy_left_waiting_on_a_lock_is_ended_before_its_row_is_rolled_back(
    scratch_database: str,
) -> None:
    session_name: Final = f"litellm-migrate-{uuid.uuid4().hex[:16]}"
    attempt_started: Final = time.monotonic()
    reader: Final = _pin_a_snapshot_on(scratch_database, "LiteLLM_SpendLogs")
    left_behind: Final = psycopg.connect(scratch_database, autocommit=True, application_name=session_name)
    _start_a_ledger_row(left_behind, logs=None, applied_steps=0, age="0 seconds")

    with ThreadPoolExecutor(max_workers=1) as pool:
        migration: Final = pool.submit(
            left_behind.execute,
            'CREATE TABLE "left_behind" (id INT); ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN "left_behind" TEXT',
        )
        _wait_until(
            lambda: _sessions_named(scratch_database, session_name) == [(session_name, "Lock")],
            "the migration waits on the table lock",
        )

        rolled_back: Final = roll_back_killed_migration(scratch_database, "public", session_name, attempt_started)

        reader.close()
        with pytest.raises(psycopg.OperationalError):
            migration.result()

    assert rolled_back == (KILLED_MIGRATION,)
    assert _sessions_named(scratch_database, session_name) == []
    assert "left_behind" not in _spend_logs_columns(scratch_database)
    with psycopg.connect(scratch_database) as conn:
        assert conn.execute("SELECT to_regclass('left_behind')").fetchone() == (None,)
    assert _ledger_rows(scratch_database, KILLED_MIGRATION) == [(False, True)]


@requires_db
@pytest.mark.parametrize(
    ("logs", "applied_steps", "age"),
    (("ERROR: boom", 0, "0 seconds"), (None, 1, "0 seconds"), (None, 0, "1 hour")),
    ids=("failed-with-logs", "applied-a-step", "started-before-this-attempt"),
)
def test_an_unfinished_row_the_killed_deploy_did_not_leave_is_kept_for_the_operator(
    scratch_database: str, logs: str | None, applied_steps: int, age: str
) -> None:
    session_name: Final = f"litellm-migrate-{uuid.uuid4().hex[:16]}"
    reader: Final = _pin_a_snapshot_on(scratch_database, "LiteLLM_SpendLogs")
    left_behind: Final = psycopg.connect(scratch_database, autocommit=True, application_name=session_name)
    _start_a_ledger_row(left_behind, logs, applied_steps, age)

    with ThreadPoolExecutor(max_workers=1) as pool:
        migration: Final = pool.submit(
            left_behind.execute, 'ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN "left_behind" TEXT'
        )
        _wait_until(
            lambda: _sessions_named(scratch_database, session_name) == [(session_name, "Lock")],
            "the migration waits on the table lock",
        )

        rolled_back: Final = roll_back_killed_migration(
            scratch_database, "public", session_name, time.monotonic() - 60.0
        )

        reader.close()
        with pytest.raises(psycopg.OperationalError):
            migration.result()

    assert rolled_back == ()
    assert _ledger_rows(scratch_database, KILLED_MIGRATION) == [(False, False)]


def _role_tables_exist(database_url: str) -> bool:
    with psycopg.connect(database_url) as conn:
        row: Final = conn.execute(
            "SELECT to_regclass('\"LiteLLM_Role\"') IS NOT NULL AND to_regclass('\"LiteLLM_RoleAssignment\"') IS NOT NULL"
        ).fetchone()
    return row == (True,)


def _hold_a_users_write(database_url: str) -> "psycopg.Connection[tuple[object, ...]]":
    writer: Final = psycopg.connect(database_url)
    writer.execute('UPDATE "LiteLLM_UserTable" SET user_alias = user_alias')
    return writer


def _kill_a_boot_whose_roles_migration_waits_on_the_users_table(database_url: str) -> str:
    """SIGKILL `prisma migrate deploy`, run with the environment a booting proxy gives it, while the roles migration
    waits on the users table lock, the way a probe or a rollout kills a migrating proxy. Returns its session name."""
    session_name: Final = f"{MIGRATION_SESSION_PREFIX}{secrets.token_hex(8)}"
    environment: Final = tagged_environment(
        migration_environment({**os.environ, "DATABASE_URL": database_url}), session_name
    )
    deploy: Final = subprocess.Popen(
        [sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(PACKAGE / "schema.prisma")],
        env=dict(environment),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        _wait_until(
            lambda: (session_name, "Lock") in _sessions_named(database_url, session_name),
            "the roles migration waits on the users table lock",
        )
    finally:
        kill_process_group(deploy)
    assert _ledger_rows(database_url, ROLES_MIGRATION) == [(False, False)]
    return session_name


@requires_db
@pytest.mark.parametrize("release", (ROLES_MIGRATION,))
def test_a_boot_killed_while_the_roles_migration_waits_on_the_users_table_is_applied_by_the_next_boot(
    scratch_database: str,
) -> None:
    writer: Final = _hold_a_users_write(scratch_database)
    _kill_a_boot_whose_roles_migration_waits_on_the_users_table(scratch_database)

    def release_the_users_table_once_the_killed_row_is_rolled_back() -> None:
        try:
            _wait_until(
                lambda: _ledger_rows(scratch_database, ROLES_MIGRATION)[:1] == [(False, True)],
                "the killed run's history row is marked rolled back",
            )
        finally:
            writer.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        released: Final = pool.submit(release_the_users_table_once_the_killed_row_is_rolled_back)
        finished: Final = _migration_job(True)
        released.result()

    assert finished is True
    assert _ledger_rows(scratch_database, ROLES_MIGRATION) == [(False, True), (True, False)]
    assert _role_tables_exist(scratch_database)
    _assert_no_pending_migrations(scratch_database)


@requires_db
@pytest.mark.parametrize("release", (ROLES_MIGRATION,))
def test_a_roles_migration_the_killed_boot_left_behind_committed_is_finished_by_the_next_boot(
    scratch_database: str,
) -> None:
    writer: Final = _hold_a_users_write(scratch_database)
    left_behind: Final = _kill_a_boot_whose_roles_migration_waits_on_the_users_table(scratch_database)
    writer.close()
    _wait_until(
        lambda: _sessions_named(scratch_database, left_behind) == [],
        "the session the killed boot left behind commits the migration",
    )
    assert _role_tables_exist(scratch_database)

    assert _migration_job(True) is True

    assert _ledger_rows(scratch_database, ROLES_MIGRATION) == [(False, True), (True, False)]
    assert _role_tables_exist(scratch_database)
    _assert_no_pending_migrations(scratch_database)


def _start_an_interrupted_row(
    connection: "psycopg.Connection[tuple[object, ...]]",
    migration: str,
    logs: str | None,
    applied_steps: int,
    checksum: str,
) -> None:
    connection.execute(
        "INSERT INTO _prisma_migrations (id, checksum, migration_name, logs, started_at, applied_steps_count) "
        "VALUES (%s, %s, %s, %s, current_timestamp, %s)",
        (str(uuid.uuid4()), checksum, migration, logs, applied_steps),
    )


@requires_db
@pytest.mark.parametrize("release", (ROLES_MIGRATION,))
def test_the_session_a_killed_boot_left_waiting_on_a_lock_is_ended_before_the_roles_row_is_rolled_back(
    scratch_database: str,
) -> None:
    session_name: Final = f"{MIGRATION_SESSION_PREFIX}{secrets.token_hex(8)}"
    writer: Final = _hold_a_users_write(scratch_database)
    left_behind: Final = psycopg.connect(scratch_database, autocommit=True, application_name=session_name)
    _start_an_interrupted_row(left_behind, ROLES_MIGRATION, None, 0, ROLES_CHECKSUM)

    with ThreadPoolExecutor(max_workers=1) as pool:
        migration: Final = pool.submit(
            left_behind.execute, 'ALTER TABLE "LiteLLM_UserTable" ADD COLUMN "left_behind" TEXT'
        )
        _wait_until(
            lambda: _sessions_named(scratch_database, session_name) == [(session_name, "Lock")],
            "the left-behind migration waits on the users table lock",
        )

        with migration_lock(scratch_database) as coordinator:
            rolled_back: Final = roll_back_interrupted_additive_migration(
                coordinator, scratch_database, "public", ROLES_SCRIPT
            )

        writer.close()
        with pytest.raises(psycopg.OperationalError):
            migration.result()

    assert rolled_back is True
    assert _sessions_named(scratch_database, session_name) == []
    with psycopg.connect(scratch_database) as conn:
        columns: Final = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'LiteLLM_UserTable'"
        ).fetchall()
    assert ("left_behind",) not in columns
    assert _ledger_rows(scratch_database, ROLES_MIGRATION) == [(False, True)]


@requires_db
@pytest.mark.parametrize("release", (ROLES_MIGRATION,))
@pytest.mark.parametrize(
    ("migration", "logs", "applied_steps", "checksum"),
    (
        (ROLES_MIGRATION, "ERROR: boom", 0, ROLES_CHECKSUM),
        (ROLES_MIGRATION, None, 1, ROLES_CHECKSUM),
        (ROLES_MIGRATION, None, 0, hashlib.sha256(b"another file").hexdigest()),
        (
            MEMORY_OWNER_DELETION_MIGRATION,
            None,
            0,
            hashlib.sha256(
                (PACKAGE / "migrations" / MEMORY_OWNER_DELETION_MIGRATION / "migration.sql").read_bytes()
            ).hexdigest(),
        ),
    ),
    ids=("failed-with-logs", "applied-a-step", "another-files-run", "not-additive"),
)
def test_an_interrupted_row_this_build_cannot_safely_replay_is_kept_for_the_operator(
    scratch_database: str, migration: str, logs: str | None, applied_steps: int, checksum: str
) -> None:
    session_name: Final = f"{MIGRATION_SESSION_PREFIX}{secrets.token_hex(8)}"
    writer: Final = _hold_a_users_write(scratch_database)
    left_behind: Final = psycopg.connect(scratch_database, autocommit=True, application_name=session_name)
    _start_an_interrupted_row(left_behind, migration, logs, applied_steps, checksum)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting: Final = pool.submit(
            left_behind.execute, 'ALTER TABLE "LiteLLM_UserTable" ADD COLUMN "left_behind" TEXT'
        )
        _wait_until(
            lambda: _sessions_named(scratch_database, session_name) == [(session_name, "Lock")],
            "the left-behind migration waits on the users table lock",
        )

        with migration_lock(scratch_database) as coordinator:
            rolled_back: Final = roll_back_interrupted_additive_migration(
                coordinator, scratch_database, "public", PACKAGE / "migrations" / migration / "migration.sql"
            )
        still_waiting: Final = _sessions_named(scratch_database, session_name)

        writer.close()
        waiting.result()
    left_behind.close()

    assert rolled_back is False
    assert still_waiting == [(session_name, "Lock")]
    assert _ledger_rows(scratch_database, migration) == [(False, False)]


def _backend_pid(connection: "psycopg.Connection[tuple[object, ...]]") -> int:
    row: Final = connection.execute("SELECT pg_backend_pid()").fetchone()
    assert row is not None and isinstance(row[0], int), row
    return row[0]


def _pin_a_snapshot_on(database_url: str, table: str) -> "psycopg.Connection[tuple[object, ...]]":
    pin: Final = psycopg.connect(database_url)
    pin.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    pin.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table)))
    return pin


def _leave_an_invalid_index(database_url: str, name: str, table: str, column: str) -> None:
    with _pin_a_snapshot_on(database_url, table):
        with psycopg.connect(database_url, autocommit=True) as builder:
            builder.execute("SET statement_timeout = '1s'")
            with pytest.raises(psycopg.errors.QueryCanceled):
                builder.execute(
                    sql.SQL("CREATE INDEX CONCURRENTLY {} ON {} ({})").format(
                        sql.Identifier(name), sql.Identifier(table), sql.Identifier(column)
                    )
                )


@requires_db
def test_an_invalid_index_of_the_managed_name_on_a_plain_table_is_rebuilt(scratch_database: str) -> None:
    _leave_an_invalid_index(scratch_database, CALL_ID_INDEX, "LiteLLM_SpendLogs", "litellm_call_id")
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: False}

    assert ensure_request_log_indexes(scratch_database, "public") is True

    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}


def _rebuild_as_another_replica(database_url: str, name: str, table: str, column: str) -> int:
    """Drop and rebuild the index from a second connection, as a replica that won the
    race would, and return the oid of the index it built."""
    with psycopg.connect(database_url, autocommit=True) as other_replica:
        other_replica.execute(sql.SQL("DROP INDEX {}").format(sql.Identifier(name)))
        other_replica.execute(
            sql.SQL("CREATE INDEX {} ON {} ({})").format(
                sql.Identifier(name), sql.Identifier(table), sql.Identifier(column)
            )
        )
    return _index_oids(database_url, table)[name]


def _connecting_with_another_replica_acting_first(
    statement: str, other_replica: Callable[[QueryNoTemplate], None]
) -> Callable[[str], "psycopg.Connection[tuple[object, ...]]"]:
    """A connect function whose cursors let `other_replica` act, once, right before the
    first statement containing `statement` runs: the interleaving two replicas booting
    together can produce, made deterministic."""
    raced: Final = threading.Event()

    class _RacedCursor(psycopg.Cursor[tuple[object, ...]]):
        def execute(  # pyright: ignore[reportIncompatibleMethodOverride]  # the builder never runs a Template query
            self,
            query: QueryNoTemplate,
            params: "Params | None" = None,
            *,
            prepare: "bool | None" = None,
            binary: "bool | None" = None,
        ) -> "_RacedCursor":
            text: Final = query.as_string(self.connection) if isinstance(query, sql.Composable) else query
            if isinstance(text, str) and statement in text and not raced.is_set():
                raced.set()
                other_replica(query)
            return super().execute(query, params, prepare=prepare, binary=binary)

    def connect(database_url: str) -> "psycopg.Connection[tuple[object, ...]]":
        return psycopg.connect(database_url, autocommit=True, cursor_factory=_RacedCursor)

    return connect


@requires_db
def test_an_index_another_replica_made_valid_before_the_lock_was_taken_is_kept(scratch_database: str) -> None:
    """Two replicas boot against the same invalid index. The one that takes the lock
    second must read the catalog again under it, or it drops the valid index the first
    one just finished and starts the whole build over."""
    _leave_an_invalid_index(scratch_database, CALL_ID_INDEX, "LiteLLM_SpendLogs", "litellm_call_id")
    theirs: Final[queue.SimpleQueue[int]] = queue.SimpleQueue()
    connect: Final = _connecting_with_another_replica_acting_first(
        "pg_try_advisory_lock",
        lambda _: theirs.put(
            _rebuild_as_another_replica(scratch_database, CALL_ID_INDEX, "LiteLLM_SpendLogs", "litellm_call_id")
        ),
    )

    assert ensure_request_log_indexes(scratch_database, "public", (CALL_ID_INDEX_DEFINITION,), connect) is True

    assert _index_oids(scratch_database)[CALL_ID_INDEX] == theirs.get_nowait()
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}


@requires_db
def test_a_child_index_another_replica_attached_first_is_not_attached_twice(partitioned_database: str) -> None:
    """A replica that reaches the attach step after another one attached the same child
    relies on ATTACH PARTITION being a no-op for an index already under that parent
    (PostgreSQL 14 ALTER INDEX, ATExecAttachPartitionIdx, checked 2026-10-01); this test
    is where that would surface if a future version or a code change made it an error."""

    def attach_as_another_replica(statement: QueryNoTemplate) -> None:
        with psycopg.connect(partitioned_database, autocommit=True) as other_replica:
            other_replica.execute(statement)

    connect: Final = _connecting_with_another_replica_acting_first("ATTACH PARTITION", attach_as_another_replica)

    assert ensure_request_log_indexes(partitioned_database, "public", (CALL_ID_INDEX_DEFINITION,), connect) is True

    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


@requires_db
def test_an_invalid_child_index_left_by_an_interrupted_build_is_rebuilt_and_attached(
    partitioned_database: str,
) -> None:
    partition: Final = "LiteLLM_SpendLogs_p2026_08"
    child: Final = f"{partition}_litellm_call_id_idx"
    _leave_an_invalid_index(partitioned_database, child, partition, "litellm_call_id")
    assert _index_validity(partitioned_database, "litellm_call_id_idx") == {child: False}

    assert ensure_request_log_indexes(partitioned_database, "public") is True

    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


@requires_db
@pytest.mark.parametrize("partition_first", (False, True), ids=("partition", "unpartition"))
@pytest.mark.parametrize("reports_on_path", (False, True), ids=("off-search-path", "on-search-path"))
def test_spend_runbooks_repoint_views_and_allow_old_table_drop(
    scratch_database: str, partition_first: bool, reports_on_path: bool
) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        if partition_first:
            conn.execute(PARTITION_SCRIPT.read_bytes())
        conn.execute("CREATE SCHEMA reports")
        invoker: Final = ", security_invoker=true" if conn.info.server_version >= 150000 else ""
        conn.execute(
            sql.SQL(
                "CREATE VIEW reports.direct WITH (security_barrier=true{}) AS "
                'SELECT request_id, \'"LiteLLM_SpendLogs_legacy" "LiteLLM_SpendLogs_partitioned"\' AS label '
                'FROM public."LiteLLM_SpendLogs" AS "LiteLLM_SpendLogs_legacy" WITH LOCAL CHECK OPTION'
            ).format(sql.SQL(invoker))
        )
        conn.execute("CREATE VIEW reports.nested AS SELECT * FROM reports.direct")
        if reports_on_path:
            conn.execute("SET search_path TO public, reports")
        _insert_spend_log(conn, "before", "2026-08-01")
        before_options: Final = conn.execute(
            "SELECT reloptions FROM pg_class WHERE oid = 'reports.direct'::regclass"
        ).fetchone()
        script: Final = (
            PARTITION_SCRIPT.with_name("unpartition_spend_logs.sql") if partition_first else PARTITION_SCRIPT
        )
        conn.execute(script.read_bytes())
        assert (
            conn.execute("SELECT reloptions FROM pg_class WHERE oid = 'reports.direct'::regclass").fetchone()
            == before_options
        )
        _insert_spend_log(conn, "after", "2026-08-01")
        label: Final = '"LiteLLM_SpendLogs_legacy" "LiteLLM_SpendLogs_partitioned"'
        expected: Final = [("after", label), ("before", label)] if partition_first else [("after", label)]
        assert conn.execute("SELECT * FROM reports.direct ORDER BY request_id").fetchall() == expected
        assert conn.execute("SELECT * FROM reports.nested ORDER BY request_id").fetchall() == expected
        if not partition_first:
            conn.execute('DROP TABLE "LiteLLM_SpendLogs_legacy"')
        assert conn.execute(
            "SELECT relkind FROM pg_class WHERE oid = '\"LiteLLM_SpendLogs\"'::regclass"
        ).fetchone() == ("r" if partition_first else "p",)


@requires_db
@pytest.mark.parametrize("partition_first", (False, True), ids=("partition", "unpartition"))
def test_spend_runbooks_reject_materialized_views_without_changing_the_table(
    scratch_database: str, partition_first: bool
) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        if partition_first:
            conn.execute(PARTITION_SCRIPT.read_bytes())
        conn.execute('CREATE MATERIALIZED VIEW spend_snapshot AS SELECT request_id FROM "LiteLLM_SpendLogs"')
        original: Final = conn.execute("SELECT '\"LiteLLM_SpendLogs\"'::regclass::oid").fetchone()
        script: Final = (
            PARTITION_SCRIPT.with_name("unpartition_spend_logs.sql") if partition_first else PARTITION_SCRIPT
        )
        old_table: Final = "LiteLLM_SpendLogs_partitioned" if partition_first else "LiteLLM_SpendLogs_legacy"
        conn.execute(sql.SQL("CREATE TABLE {} (id INT)").format(sql.Identifier(old_table)))
        with pytest.raises(psycopg.errors.RaiseException, match="Materialized view spend_snapshot"):
            conn.execute(script.read_bytes())
        conn.execute("ROLLBACK")
        assert conn.execute("SELECT '\"LiteLLM_SpendLogs\"'::regclass::oid").fetchone() == original
        _insert_spend_log(conn, "still-writable", "2026-08-01")
        conn.execute("REFRESH MATERIALIZED VIEW spend_snapshot")
        assert conn.execute("SELECT * FROM spend_snapshot").fetchall() == [("still-writable",)]


@requires_db
@pytest.mark.parametrize("partition_first", (False, True), ids=("partition", "unpartition"))
@pytest.mark.parametrize(
    "configure_rls",
    (
        'ALTER TABLE "LiteLLM_SpendLogs" ENABLE ROW LEVEL SECURITY',
        'ALTER TABLE "LiteLLM_SpendLogs" FORCE ROW LEVEL SECURITY',
        'CREATE POLICY spend_policy ON "LiteLLM_SpendLogs" USING (true)',
    ),
    ids=("enabled", "forced", "policy-only"),
)
def test_spend_runbooks_reject_row_security_before_swapping(
    scratch_database: str, partition_first: bool, configure_rls: str
) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        if partition_first:
            conn.execute(PARTITION_SCRIPT.read_bytes())
        conn.execute(configure_rls)
        original: Final = conn.execute("SELECT '\"LiteLLM_SpendLogs\"'::regclass::oid").fetchone()
        script: Final = (
            PARTITION_SCRIPT.with_name("unpartition_spend_logs.sql") if partition_first else PARTITION_SCRIPT
        )
        old_table: Final = "LiteLLM_SpendLogs_partitioned" if partition_first else "LiteLLM_SpendLogs_legacy"
        conn.execute(sql.SQL("CREATE TABLE {} (id INT)").format(sql.Identifier(old_table)))
        with pytest.raises(psycopg.errors.RaiseException, match="LiteLLM_SpendLogs has row-level security") as error:
            conn.execute(script.read_bytes())
        conn.execute("ROLLBACK")
        assert "restore them on the replacement table" in (error.value.diag.message_hint or "")
        assert conn.execute("SELECT '\"LiteLLM_SpendLogs\"'::regclass::oid").fetchone() == original


@requires_db
def test_partition_runbook_rejects_views_that_rely_on_the_old_primary_key(scratch_database: str) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(
            'CREATE VIEW grouped_spend AS SELECT request_id, spend FROM "LiteLLM_SpendLogs" GROUP BY request_id'
        )
        conn.execute('CREATE TABLE "LiteLLM_SpendLogs_legacy" (id INT)')
        with pytest.raises(psycopg.errors.RaiseException, match="View grouped_spend depends on the current") as error:
            conn.execute(PARTITION_SCRIPT.read_bytes())
        conn.execute("ROLLBACK")
        assert error.value.diag.message_hint == (
            "Rewrite the view to explicitly group or aggregate non-grouped spend log columns before partitioning."
        )

        conn.execute(
            "CREATE OR REPLACE VIEW grouped_spend AS SELECT request_id, spend "
            'FROM "LiteLLM_SpendLogs" GROUP BY request_id, spend'
        )
        conn.execute('DROP TABLE "LiteLLM_SpendLogs_legacy"')
        conn.execute(PARTITION_SCRIPT.read_bytes())
        _insert_spend_log(conn, "after", "2026-08-01")
        assert conn.execute("SELECT request_id FROM grouped_spend").fetchall() == [("after",)]


@requires_db
@pytest.mark.parametrize("partition_first", (False, True), ids=("partition", "unpartition"))
def test_spend_runbooks_report_view_lock_contention_without_deadlocking(
    scratch_database: str, partition_first: bool
) -> None:
    with (
        psycopg.connect(scratch_database, autocommit=True) as runner,
        psycopg.connect(scratch_database, autocommit=True) as reader,
        psycopg.connect(scratch_database, autocommit=True) as observer,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        if partition_first:
            runner.execute(PARTITION_SCRIPT.read_bytes())
        runner.execute('CREATE VIEW spend_report AS SELECT request_id FROM "LiteLLM_SpendLogs"')
        reader.execute("SET statement_timeout = '10s'")
        runner.execute("BEGIN")
        runner.execute('LOCK TABLE "LiteLLM_SpendLogs" IN ACCESS EXCLUSIVE MODE')
        try:
            pending: Final = pool.submit(reader.execute, "SELECT * FROM spend_report")
            for _ in range(100):
                if observer.execute("SELECT pg_blocking_pids(%s)", (reader.info.backend_pid,)).fetchone() == (
                    [runner.info.backend_pid],
                ):
                    break
                time.sleep(0.05)
            else:
                pytest.fail("The reader did not wait for the spend table lock")
            assert observer.execute(
                "SELECT mode FROM pg_locks WHERE pid = %s AND relation = 'spend_report'::regclass AND granted",
                (reader.info.backend_pid,),
            ).fetchall() == [("AccessShareLock",)]
            script: Final = (
                PARTITION_SCRIPT.with_name("unpartition_spend_logs.sql") if partition_first else PARTITION_SCRIPT
            )
            with pytest.raises(
                psycopg.errors.LockNotAvailable, match=r"Could not rebind spend log view public\.spend_report"
            ):
                runner.execute(script.read_bytes())
        finally:
            runner.execute("ROLLBACK")
        assert pending.result(timeout=5).fetchall() == []
        runner.execute(script.read_bytes())
        _insert_spend_log(runner, "after", "2026-08-01")
        assert reader.execute("SELECT * FROM spend_report").fetchall() == [("after",)]


@requires_db
def test_partitioning_a_table_the_index_job_already_covered_moves_its_indexes_aside(scratch_database: str) -> None:
    """The runbook renames the indexes off the legacy table so the partitioned table can take their names.
    An index the job built that the runbook leaves on the legacy table keeps its name there, so every later
    job run reports it as on another table and never builds it on the partitions."""
    assert ensure_request_log_indexes(scratch_database, "public") is True
    assert {_indexed_table(scratch_database, index.name) for index in SPEND_LOG_INDEXES} == {"LiteLLM_SpendLogs"}

    _partition_spend_logs(scratch_database)

    assert ensure_request_log_indexes(scratch_database, "public") is True
    for index in SPEND_LOG_INDEXES:
        _assert_index_covers_every_partition(
            scratch_database, index.name, index.name.removeprefix("LiteLLM_SpendLogs_")
        )


@requires_db
def test_unpartitioning_restores_every_index_the_partition_runbook_builds(partitioned_database: str) -> None:
    """The rollback renames the partitioned table's indexes aside before it creates the plain table's. An index
    the partition runbook builds but the rollback misses stays off the plain table until a later boot rebuilds it,
    and one it creates without renaming aside first is skipped and then dropped with the partitioned table."""
    partition_indexes: Final = frozenset(
        re.findall(r'CREATE INDEX IF NOT EXISTS "([^"]+)"', PARTITION_SCRIPT.read_text())
    )
    assert ensure_request_log_indexes(partitioned_database, "public") is True

    with psycopg.connect(partitioned_database, autocommit=True) as conn:
        conn.execute(UNPARTITION_SCRIPT.read_bytes())

    assert {name: _indexed_table(partitioned_database, name) for name in partition_indexes} == dict.fromkeys(
        partition_indexes, "LiteLLM_SpendLogs"
    )
    assert ensure_request_log_indexes(partitioned_database, "public") is True


@requires_db
def test_an_index_of_that_name_on_another_table_is_left_alone_and_reported(partitioned_database: str) -> None:
    with psycopg.connect(partitioned_database, autocommit=True) as conn:
        conn.execute(f'CREATE INDEX "{CALL_ID_INDEX}" ON "LiteLLM_ErrorLogs" ("request_id")')

    assert ensure_request_log_indexes(partitioned_database, "public") is False

    assert _index_validity(partitioned_database, "litellm_call_id_idx") == {}
    assert _indexed_table(partitioned_database, CALL_ID_INDEX) == "LiteLLM_ErrorLogs"
    _assert_index_covers_every_partition(partitioned_database, API_KEY_INDEX, "api_key_startTime_idx")


@requires_db
def test_an_invalid_index_of_a_child_name_on_another_table_is_not_dropped(partitioned_database: str) -> None:
    child: Final = f"{_runbook_partitions()[0]}_litellm_call_id_idx"
    _leave_an_invalid_index(partitioned_database, child, "LiteLLM_ErrorLogs", "request_id")

    assert ensure_request_log_indexes(partitioned_database, "public") is False

    assert _indexed_table(partitioned_database, child) == "LiteLLM_ErrorLogs"
    assert _attached_children(partitioned_database, CALL_ID_INDEX) == frozenset()


@requires_db
def test_a_process_holding_the_migration_lock_makes_the_build_wait_for_the_next_job_run(scratch_database: str) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as other_replica:
        other_replica.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        assert ensure_request_log_indexes(scratch_database, "public") is False
        assert _index_validity(scratch_database, "litellm_call_id_idx") == {}

    assert ensure_request_log_indexes(scratch_database, "public") is True
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}


@requires_db
@RESOLVERS
def test_a_migration_job_that_could_not_build_the_indexes_reports_failure_and_succeeds_when_rerun(
    scratch_database: str, use_v2_resolver: bool
) -> None:
    """The migration job waits for the build and exits by run_migration_job's result; a job
    that exits 0 with the indexes missing would leave the table unindexed until the next
    deploy or until a serving proxy's background build gets to them."""
    with psycopg.connect(scratch_database, autocommit=True) as other_replica:
        other_replica.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        assert _migration_job(use_v2_resolver) is False
        _assert_every_ledger_row_is_finished(scratch_database)
        assert _index_validity(scratch_database, "litellm_call_id_idx") == {}

    assert _migration_job(use_v2_resolver) is True
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}
    assert _index_validity(scratch_database, "api_key_startTime_idx") == {API_KEY_INDEX: True}


@requires_db
@RESOLVERS
def test_the_serving_proxy_setup_applies_the_inert_migrations_and_builds_no_index(
    partitioned_database: str, use_v2_resolver: bool
) -> None:
    """setup_database alone applies the inert files and builds nothing, so a serving proxy's
    readiness is never held up by an index build; the build it starts afterwards, or the
    migration job, is what puts the indexes in place."""
    api_key_index_before: Final = _index_validity(partitioned_database, "api_key_startTime_idx")
    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=use_v2_resolver) is True

    _assert_every_ledger_row_is_finished(partitioned_database)
    _assert_no_pending_migrations(partitioned_database)
    assert _index_validity(partitioned_database, "litellm_call_id_idx") == {}
    assert _index_validity(partitioned_database, "api_key_startTime_idx") == api_key_index_before

    assert _migration_job(use_v2_resolver) is True
    _assert_index_covers_every_partition(partitioned_database, API_KEY_INDEX, "api_key_startTime_idx")
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


@requires_db
def test_a_role_that_may_not_create_indexes_is_logged_and_left_for_the_next_job_run(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    role: Final = f"spend_logs_reader_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        conn.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD 'reader'").format(sql.Identifier(role)))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(role)))
        conn.execute(sql.SQL('GRANT SELECT ON "LiteLLM_SpendLogs" TO {}').format(sql.Identifier(role)))
    reader_url: Final = make_conninfo(scratch_database, user=role, password="reader")
    try:
        with psycopg.connect(reader_url) as reader:
            assert reader.execute("SELECT current_user").fetchone() == (role,)
        with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
            assert ensure_request_log_indexes(reader_url, "public") is False
    finally:
        with psycopg.connect(scratch_database, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role)))
            conn.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))
    assert "leaving them for the next index build" in caplog.text
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {}


@requires_db
def test_inserts_keep_flowing_while_the_partition_indexes_build(partitioned_database: str) -> None:
    """With a write open on one partition, the parent index goes on ONLY the parent and
    the CONCURRENTLY child build waits for that write without blocking new INSERTs. A
    plain CREATE INDEX on the parent would wait for the same write while holding SHARE
    on the parent, queueing every new INSERT behind it."""
    outcome: Final[list[bool]] = []  # mutable-ok: the builder thread hands its result back through it
    with psycopg.connect(partitioned_database) as writer:
        _insert_spend_log(writer, "LiteLLM_SpendLogs_p2026_08-open", "2026-08-15", table="LiteLLM_SpendLogs_p2026_08")
        builder_thread: Final = threading.Thread(
            target=lambda: outcome.append(_build_in_its_own_session(partitioned_database, CALL_ID_INDEX_DEFINITION))
        )
        builder_thread.start()
        try:
            _wait_until_the_build_is_waiting(partitioned_database)
            with psycopg.connect(partitioned_database, autocommit=True) as late_writer:
                late_writer.execute("SET lock_timeout = '1s'")
                _insert_spend_log(late_writer, "LiteLLM_SpendLogs_p2026_08-late", "2026-08-16")
        finally:
            writer.commit()
            builder_thread.join()
    assert outcome == [True]
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


def _insert_for(database_url: str, seconds: float) -> None:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("SET lock_timeout = '1s'")
        deadline: Final = time.monotonic() + seconds
        while time.monotonic() < deadline:
            _insert_spend_log(conn, f"lock-test-{uuid.uuid4().hex}", "2026-08-16")
            time.sleep(0.05)


def _wait_for_blocked_ddl(database_url: str, query_pattern: str) -> bool:
    with psycopg.connect(database_url, autocommit=True) as conn:
        deadline: Final = time.monotonic() + 10
        while time.monotonic() < deadline:
            if conn.execute(
                "SELECT 1 FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND query ILIKE %s",
                (query_pattern,),
            ).fetchone():
                return True
            time.sleep(0.01)
    return False


@requires_db
def test_inserts_are_never_held_back_while_the_parent_index_waits_for_an_open_write(
    partitioned_database: str,
) -> None:
    outcome: Final[list[bool]] = []  # mutable-ok: the builder thread hands its result back through it
    with psycopg.connect(partitioned_database) as writer:
        _insert_spend_log(writer, "parent-index-lock-owner", "2026-08-15")
        builder_thread: Final = threading.Thread(
            target=lambda: outcome.append(_build_in_its_own_session(partitioned_database, CALL_ID_INDEX_DEFINITION))
        )
        builder_thread.start()
        try:
            assert _wait_for_blocked_ddl(partitioned_database, "%CREATE INDEX%ON ONLY%")
            _insert_for(partitioned_database, 3)
        finally:
            try:
                writer.commit()
            finally:
                builder_thread.join()
    assert outcome == [True]
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


@requires_db
def test_inserts_are_never_held_back_while_attach_partition_waits_for_a_reader_of_the_child_index(
    partitioned_database: str,
) -> None:
    partition: Final = _runbook_partitions()[0]
    child_index: Final = CALL_ID_INDEX_DEFINITION.partition_index_name(partition)
    assert child_index == f"{partition}_litellm_call_id_idx"
    with psycopg.connect(partitioned_database, autocommit=True) as conn:
        conn.execute(
            'CREATE INDEX "LiteLLM_SpendLogs_litellm_call_id_idx" ON ONLY "LiteLLM_SpendLogs" ("litellm_call_id")'
        )
        conn.execute(
            sql.SQL('CREATE INDEX {} ON {} ("litellm_call_id")').format(
                sql.Identifier(CALL_ID_INDEX_DEFINITION.partition_index_name(partition)), sql.Identifier(partition)
            )
        )

    outcome: Final[list[bool]] = []  # mutable-ok: the builder thread hands its result back through it
    with psycopg.connect(partitioned_database) as reader:
        reader.execute("SET enable_seqscan = off")
        reader.execute(
            sql.SQL('SELECT count(*) FROM {} WHERE "litellm_call_id" IS NULL').format(sql.Identifier(partition))
        ).fetchone()
        reader_pid: Final = _backend_pid(reader)
        with psycopg.connect(partitioned_database, autocommit=True) as inspector:
            child_lock: Final = inspector.execute(
                "SELECT 1 FROM pg_locks WHERE pid = %s AND relation = to_regclass(%s) "
                "AND mode = 'AccessShareLock' AND granted",
                (reader_pid, f'"{child_index}"'),
            ).fetchone()
        assert child_lock is not None
        builder_thread: Final = threading.Thread(
            target=lambda: outcome.append(_build_in_its_own_session(partitioned_database, CALL_ID_INDEX_DEFINITION))
        )
        builder_thread.start()
        try:
            assert _wait_for_blocked_ddl(partitioned_database, "%ATTACH PARTITION%")
            _insert_for(partitioned_database, 3)
        finally:
            try:
                reader.commit()
            finally:
                builder_thread.join()
    assert outcome == [True]
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


@requires_db
def test_a_parent_index_that_never_gets_its_lock_is_left_for_the_next_index_build(
    partitioned_database: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(request_log_indexes, "_DDL_LOCK_ATTEMPTS", 2)
    with psycopg.connect(partitioned_database) as writer:
        _insert_spend_log(writer, "parent-index-lock-owner", "2026-08-15")
        with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
            assert _build_in_its_own_session(partitioned_database, CALL_ID_INDEX_DEFINITION) is False
        assert "leaving it for the next index build" in caplog.text
        assert _indexed_table(partitioned_database, CALL_ID_INDEX) is None
        writer.commit()
        assert _build_in_its_own_session(partitioned_database, CALL_ID_INDEX_DEFINITION) is True
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


@requires_db
def test_an_attach_that_never_gets_its_lock_is_left_for_the_next_index_build(
    partitioned_database: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    partition: Final = "LiteLLM_SpendLogs_p2026_08"
    child_index: Final = CALL_ID_INDEX_DEFINITION.partition_index_name(partition)
    assert child_index == "LiteLLM_SpendLogs_p2026_08_litellm_call_id_idx"
    with psycopg.connect(partitioned_database, autocommit=True) as conn:
        conn.execute(
            'CREATE INDEX "LiteLLM_SpendLogs_litellm_call_id_idx" ON ONLY "LiteLLM_SpendLogs" ("litellm_call_id")'
        )
        conn.execute(
            sql.SQL('CREATE INDEX {} ON {} ("litellm_call_id")').format(
                sql.Identifier(child_index), sql.Identifier(partition)
            )
        )

    monkeypatch.setattr(request_log_indexes, "_DDL_LOCK_ATTEMPTS", 2)
    with psycopg.connect(partitioned_database) as reader:
        reader.execute("SET enable_seqscan = off")
        reader.execute(
            sql.SQL('SELECT count(*) FROM {} WHERE "litellm_call_id" IS NULL').format(sql.Identifier(partition))
        ).fetchone()
        reader_pid: Final = _backend_pid(reader)
        with psycopg.connect(partitioned_database, autocommit=True) as inspector:
            child_lock: Final = inspector.execute(
                "SELECT 1 FROM pg_locks WHERE pid = %s AND relation = to_regclass(%s) "
                "AND mode = 'AccessShareLock' AND granted",
                (reader_pid, f'"{child_index}"'),
            ).fetchone()
        assert child_lock is not None
        with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
            assert _build_in_its_own_session(partitioned_database, CALL_ID_INDEX_DEFINITION) is False
        assert "Could not get the lock for attaching" in caplog.text
        reader.commit()

    assert _build_in_its_own_session(partitioned_database, CALL_ID_INDEX_DEFINITION) is True
    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")


def _build_in_its_own_session(database_url: str, index: RequestLogIndex) -> bool:
    with psycopg.connect(database_url, autocommit=True) as builder:
        return build_index_on_partitioned_table(builder, "public", index) is IndexBuild.IN_PLACE


def _wait_until_the_build_is_waiting(database_url: str) -> None:
    deadline: Final = time.monotonic() + 30
    with psycopg.connect(database_url, autocommit=True) as conn:
        while time.monotonic() < deadline:
            waiting = conn.execute(
                "SELECT 1 FROM pg_stat_activity WHERE query LIKE 'CREATE INDEX%' AND wait_event_type IS NOT NULL"
            ).fetchone()
            if waiting is not None:
                return
            time.sleep(0.05)
    pytest.fail("the partition index build never started waiting on the open write")


def _create_index(database_url: str, name: str, table: str, columns: str) -> int:
    """Create a plain index by hand, the way an operator's workaround would, and return its oid."""
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            sql.SQL("CREATE INDEX {} ON {} {}").format(sql.Identifier(name), sql.Identifier(table), sql.SQL(columns))
        )
    return _index_oids(database_url, table)[name]


@requires_db
@pytest.mark.parametrize("name", ("LiteLLM_EndUserTable_restricted_idx", "restricted_by_hand"))
def test_a_partial_workaround_index_is_reused_without_a_second_copy(scratch_database: str, name: str) -> None:
    original: Final = _create_index(
        scratch_database,
        name,
        END_USER_INDEX.table,
        "(user_id) WHERE (blocked OR budget_id IS NOT NULL OR allowed_model_region IS NOT NULL "
        "OR default_model IS NOT NULL OR object_permission_id IS NOT NULL OR models <> '{}'::text[])",
    )
    assert ensure_request_log_indexes(scratch_database, "public", indexes=(END_USER_INDEX,)) is True
    with psycopg.connect(scratch_database) as conn:
        rows: Final = conn.execute(
            "SELECT indexrelid::oid, pg_get_expr(indpred, indrelid) FROM pg_index "
            "WHERE indrelid = '\"LiteLLM_EndUserTable\"'::regclass AND indpred IS NOT NULL"
        ).fetchall()
    assert rows == [(original, END_USER_RESTRICTED_PREDICATE)]


@requires_db
@pytest.mark.parametrize("definition", ("(user_id)", "(user_id) WHERE blocked", "(user_id) WHERE NOT blocked"))
def test_a_different_partial_predicate_is_not_adopted(scratch_database: str, definition: str) -> None:
    original: Final = _create_index(scratch_database, "different_predicate", END_USER_INDEX.table, definition)
    assert ensure_request_log_indexes(scratch_database, "public", indexes=(END_USER_INDEX,)) is True
    oids: Final = _index_oids(scratch_database, END_USER_INDEX.table)
    assert oids["different_predicate"] == original
    assert oids[END_USER_INDEX.name] != original


@requires_db
@RESOLVERS
def test_a_pending_migration_upgrade_keeps_the_partial_workaround_index(
    scratch_database: str,
    use_v2_resolver: bool,
) -> None:
    original: Final = _create_index(
        scratch_database, END_USER_INDEX.name, END_USER_INDEX.table, END_USER_INDEX.definition
    )
    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=use_v2_resolver) is True
    _assert_no_pending_migrations(scratch_database)
    assert _index_oids(scratch_database, END_USER_INDEX.table)[END_USER_INDEX.name] == original
    assert ensure_request_log_indexes(scratch_database, "public") is True
    assert _index_oids(scratch_database, END_USER_INDEX.table)[END_USER_INDEX.name] == original


@requires_db
def test_a_failed_end_user_index_build_fails_the_job_after_applying_the_upgrade(scratch_database: str) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(
            sql.SQL('CREATE INDEX {} ON "LiteLLM_ErrorLogs" (request_id)').format(sql.Identifier(END_USER_INDEX.name))
        )
    assert ProxyExtrasDBManager.run_migration_job(use_migrate=True) is False
    _assert_no_pending_migrations(scratch_database)
    assert _indexed_table(scratch_database, END_USER_INDEX.name) == "LiteLLM_ErrorLogs"


@requires_db
def test_end_user_writes_continue_while_the_partial_index_build_waits(scratch_database: str) -> None:
    outcome: Final[queue.Queue[bool]] = queue.Queue()
    with psycopg.connect(scratch_database) as writer:
        writer.execute("INSERT INTO \"LiteLLM_EndUserTable\" (user_id) VALUES ('open-writer')")
        builder: Final = threading.Thread(
            target=lambda: outcome.put(
                ensure_request_log_indexes(scratch_database, "public", indexes=(END_USER_INDEX,))
            )
        )
        builder.start()
        try:
            _wait_until_the_build_is_waiting(scratch_database)
            with psycopg.connect(scratch_database, autocommit=True) as late:
                late.execute("SET lock_timeout = '1s'")
                late.execute("INSERT INTO \"LiteLLM_EndUserTable\" (user_id, blocked) VALUES ('late-writer', true)")
                late.execute("UPDATE \"LiteLLM_EndUserTable\" SET blocked = true WHERE user_id = 'late-writer'")
        finally:
            writer.commit()
            builder.join(timeout=30)
    assert not builder.is_alive()
    assert outcome.get_nowait() is True


@requires_db
@pytest.mark.asyncio
async def test_literal_restricted_ids_match_the_prisma_filter_with_null_empty_and_array_values(
    scratch_database: str,
) -> None:
    from prisma import Prisma

    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute('ALTER TABLE "LiteLLM_EndUserTable" ALTER COLUMN blocked DROP NOT NULL')
        conn.execute(
            'ALTER TABLE "LiteLLM_EndUserTable" DROP CONSTRAINT IF EXISTS "LiteLLM_EndUserTable_budget_id_fkey"'
        )
        conn.execute(
            'ALTER TABLE "LiteLLM_EndUserTable" DROP CONSTRAINT IF EXISTS "LiteLLM_EndUserTable_object_permission_id_fkey"'
        )
        combinations: Final = product(
            (False, True, None),
            (None, "", "value"),
            (None, "", "value"),
            (None, "", "value"),
            (None, "", "value"),
            (None, [], [""], ["model"], [None], ["model", None]),
        )
        with conn.cursor() as cursor:
            cursor.executemany(
                'INSERT INTO "LiteLLM_EndUserTable" '
                "(user_id, blocked, budget_id, allowed_model_region, default_model, object_permission_id, models) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                ((f"truth-{n}", *values) for n, values in enumerate(combinations)),
            )
    async with Prisma(datasource={"url": scratch_database}) as database:
        expected: Final = frozenset(
            row["user_id"]
            for row in await database.litellm_endusertable.group_by(
                by=["user_id"],
                where={
                    "OR": [
                        {"blocked": True},
                        {"budget_id": {"not": None}},
                        {"allowed_model_region": {"not": None}},
                        {"default_model": {"not": None}},
                        {"object_permission_id": {"not": None}},
                        {"models": {"is_empty": False}},
                    ]
                },
            )
        )

        async def restricted_ids() -> frozenset[str]:
            rows: Final = await database.query_raw(END_USER_RESTRICTED_QUERY, 5001)
            return frozenset(row["user_id"] for row in rows)

        assert await restricted_ids() == expected
        assert ensure_request_log_indexes(scratch_database, "public", indexes=(END_USER_INDEX,)) is True
        assert await restricted_ids() == expected


@requires_db
def test_a_generic_registry_plan_reads_the_partial_index_not_unrestricted_rows(scratch_database: str) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(
            'INSERT INTO "LiteLLM_EndUserTable" (user_id) '
            "SELECT 'unrestricted-' || n FROM generate_series(1, 10000) n"
        )
        conn.execute('ANALYZE "LiteLLM_EndUserTable"')
        assert ensure_request_log_indexes(scratch_database, "public", indexes=(END_USER_INDEX,)) is True
        conn.execute("SET plan_cache_mode = force_generic_plan")
        conn.execute("PREPARE registry(bigint) AS " + END_USER_RESTRICTED_QUERY)
        result: Final = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) EXECUTE registry(5001)").fetchone()
        assert result is not None
        scan: Final = result[0][0]["Plan"]["Plans"][0]
        assert scan["Node Type"] == "Index Only Scan"
        assert scan["Index Name"] == END_USER_INDEX.name
        assert scan["Actual Rows"] == 0


@requires_db
def test_a_valid_index_of_the_same_definition_under_another_name_is_renamed_instead_of_rebuilt(
    scratch_database: str,
) -> None:
    hand_built: Final = _create_index(scratch_database, "call_id_by_hand", "LiteLLM_SpendLogs", '("litellm_call_id")')

    assert ensure_request_log_indexes(scratch_database, "public") is True

    oids: Final = _index_oids(scratch_database)
    assert "call_id_by_hand" not in oids and oids[CALL_ID_INDEX] == hand_built
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}


@requires_db
def test_a_hand_built_child_index_under_another_name_is_renamed_and_attached(partitioned_database: str) -> None:
    partition: Final = "LiteLLM_SpendLogs_p2026_08"
    hand_built: Final = _create_index(
        partitioned_database, "p2026_08_call_id_by_hand", partition, '("litellm_call_id")'
    )

    assert ensure_request_log_indexes(partitioned_database, "public") is True

    _assert_index_covers_every_partition(partitioned_database, CALL_ID_INDEX, "litellm_call_id_idx")
    oids: Final = _index_oids(partitioned_database)
    assert "p2026_08_call_id_by_hand" not in oids and oids[f"{partition}_litellm_call_id_idx"] == hand_built


@requires_db
def test_the_partial_error_index_is_built_beside_the_plain_start_time_index_never_renamed_from_it(
    scratch_database: str,
) -> None:
    start_time_index: Final = _index_oids(scratch_database)[START_TIME_INDEX]

    assert ensure_request_log_indexes(scratch_database, "public") is True

    oids: Final = _index_oids(scratch_database)
    assert oids[START_TIME_INDEX] == start_time_index
    assert oids[ERROR_INDEX] != start_time_index
    assert _index_predicate(scratch_database, START_TIME_INDEX) is None
    assert _index_predicate(scratch_database, ERROR_INDEX) is not None


def _seed_spend_logs(database_url: str, partitioned: bool) -> None:
    """Seed the spend logs, partitioned or not, and never ANALYZE them, as in a freshly restored database."""
    if partitioned:
        _partition_spend_logs(database_url)
    with psycopg.connect(database_url, autocommit=True) as conn:
        for n in range(SEEDED_ROWS):
            _insert_spend_log(conn, f"capped-{n}", "2026-10-01")


def _run_the_logged_statements(database_url: str, messages: list[str]) -> None:
    logged: Final = next(message for message in messages if "Not building index" in message)
    with psycopg.connect(database_url, autocommit=True) as conn:
        for statement in logged.split("finds it in place:\n", 1)[1].splitlines():
            conn.execute(statement.encode())


@requires_db
@pytest.mark.parametrize("partitioned", (False, True), ids=("plain", "partitioned"))
def test_an_index_on_a_table_over_its_size_cap_is_left_for_an_operator_without_failing_the_build(
    scratch_database: str, partitioned: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A metadata index takes time to build in proportion to the table's size on disk, so on a table over its cap
    the migration job must finish without it instead of running past its deadline and failing the upgrade."""
    _seed_spend_logs(scratch_database, partitioned)
    capped: Final = replace(ERROR_INDEX_DEFINITION, max_bytes=1)

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True
    assert f"Not building index {ERROR_INDEX}" in caplog.text
    assert f"in place except {ERROR_INDEX}" in caplog.text
    assert _indexed_table(scratch_database, ERROR_INDEX) is None

    assert ensure_request_log_indexes(scratch_database, "public", (ERROR_INDEX_DEFINITION,)) is True
    assert _index_validity(scratch_database, "error_code_startTime_idx")[ERROR_INDEX] is True


@requires_db
@pytest.mark.parametrize("partitioned", (False, True), ids=("plain", "partitioned"))
def test_the_statements_logged_for_an_index_over_its_cap_build_it_and_the_next_build_finds_it_in_place(
    scratch_database: str, partitioned: bool, caplog: pytest.LogCaptureFixture
) -> None:
    _seed_spend_logs(scratch_database, partitioned)
    capped: Final = replace(ERROR_INDEX_DEFINITION, max_bytes=1)
    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True
    _run_the_logged_statements(scratch_database, caplog.messages)
    hand_built: Final = _index_oids(scratch_database)[ERROR_INDEX]
    caplog.clear()

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True
    assert "Not building index" not in caplog.text
    assert _index_oids(scratch_database)[ERROR_INDEX] == hand_built
    if partitioned:
        _assert_index_covers_every_partition(scratch_database, ERROR_INDEX, "error_code_startTime_idx")
    else:
        assert _index_validity(scratch_database, "error_code_startTime_idx") == {ERROR_INDEX: True}


def _leave_an_invalid_error_index(database_url: str, name: str, table: str) -> None:
    with _pin_a_snapshot_on(database_url, table):
        with psycopg.connect(database_url, autocommit=True) as builder:
            builder.execute("SET statement_timeout = '1s'")
            prefix: Final = sql.SQL("CREATE INDEX CONCURRENTLY {} ON {} ").format(
                sql.Identifier(name), sql.Identifier(table)
            )
            with pytest.raises(psycopg.errors.QueryCanceled):
                builder.execute(prefix.as_bytes(builder) + ERROR_INDEX_DEFINITION.definition.encode())


@requires_db
def test_an_interrupted_build_of_an_index_over_its_cap_is_left_to_the_logged_reindex_instead_of_repaired_at_boot(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    _seed_spend_logs(scratch_database, partitioned=False)
    _leave_an_invalid_error_index(scratch_database, ERROR_INDEX, "LiteLLM_SpendLogs")
    capped: Final = replace(ERROR_INDEX_DEFINITION, max_bytes=1)

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_database, "error_code_startTime_idx") == {ERROR_INDEX: False}

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True
    _run_the_logged_statements(scratch_database, caplog.messages)

    assert _index_validity(scratch_database, "error_code_startTime_idx") == {ERROR_INDEX: True}
    assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True


@requires_db
def test_a_partitioned_build_interrupted_between_partitions_over_its_cap_is_finished_by_the_logged_statements(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A partitioned build that stopped with one child attached, one left invalid and one never started must be
    finished by the logged statements, and the boot-time repair must leave the invalid child to them."""
    _seed_spend_logs(scratch_database, partitioned=True)
    suffix: Final = "error_code_startTime_idx"
    attached, interrupted = PARTITIONS
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        parent: Final = sql.SQL("CREATE INDEX {} ON ONLY {} ").format(
            sql.Identifier(ERROR_INDEX), sql.Identifier("LiteLLM_SpendLogs")
        )
        conn.execute(parent.as_bytes(conn) + ERROR_INDEX_DEFINITION.definition.encode())
        child: Final = sql.SQL("CREATE INDEX CONCURRENTLY {} ON {} ").format(
            sql.Identifier(f"{attached}_{suffix}"), sql.Identifier(attached)
        )
        conn.execute(child.as_bytes(conn) + ERROR_INDEX_DEFINITION.definition.encode())
        conn.execute(
            sql.SQL("ALTER INDEX {} ATTACH PARTITION {}").format(
                sql.Identifier(ERROR_INDEX), sql.Identifier(f"{attached}_{suffix}")
            )
        )
    _leave_an_invalid_error_index(scratch_database, f"{interrupted}_{suffix}", interrupted)
    capped: Final = replace(ERROR_INDEX_DEFINITION, max_bytes=1)

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_database, suffix) == {
        ERROR_INDEX: False,
        f"{attached}_{suffix}": True,
        f"{interrupted}_{suffix}": False,
    }

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True
    _run_the_logged_statements(scratch_database, caplog.messages)
    caplog.clear()

    _assert_index_covers_every_partition(scratch_database, ERROR_INDEX, suffix)
    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True
    assert "Not building index" not in caplog.text


@requires_db
def test_a_partition_added_before_the_operator_ran_the_logged_statements_is_built_by_the_next_index_build(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The spend log cleanup job can add a partition between the over-cap warning and the operator's run, so the
    logged statements miss it and leave the parent invalid. The next index build reads only that partition."""
    _seed_spend_logs(scratch_database, partitioned=True)
    capped: Final = replace(ERROR_INDEX_DEFINITION, max_bytes=1)
    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (capped,)) is True
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(
            'CREATE TABLE "LiteLLM_SpendLogs_p2026_11" PARTITION OF "LiteLLM_SpendLogs" '
            "FOR VALUES FROM ('2026-11-01') TO ('2026-12-01')"
        )
        size_row: Final = conn.execute("SELECT pg_table_size('\"LiteLLM_SpendLogs_p2026_11\"')").fetchone()
    assert size_row is not None and isinstance(size_row[0], int)
    added_partition_bytes: Final = size_row[0]
    _run_the_logged_statements(scratch_database, caplog.messages)
    assert _index_validity(scratch_database, ERROR_INDEX_SUFFIX)[ERROR_INDEX] is False
    caplog.clear()

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert (
            ensure_request_log_indexes(
                scratch_database, "public", (replace(ERROR_INDEX_DEFINITION, max_bytes=added_partition_bytes),)
            )
            is True
        )

    assert "Not building index" not in caplog.text
    assert _index_validity(scratch_database, ERROR_INDEX_SUFFIX)[ERROR_INDEX] is True
    assert "LiteLLM_SpendLogs_p2026_11" in {table for table, _ in _attached_children(scratch_database, ERROR_INDEX)}


def _table_bytes_of(database_url: str, table: str) -> int:
    with psycopg.connect(database_url) as conn:
        row: Final = conn.execute("SELECT pg_table_size(to_regclass(%s))", (f'"{table}"',)).fetchone()
    assert row is not None and isinstance(row[0], int)
    return row[0]


@requires_db
def test_a_partition_whose_hand_build_failed_is_not_attached_and_the_next_index_build_finishes_it(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    """psql -f goes on past a failed CREATE INDEX CONCURRENTLY, so the logged ATTACH must refuse the unfinished
    child. Attached, it would leave the parent invalid with nothing left to build, failing every later index build."""
    _seed_spend_logs(scratch_database, partitioned=True)
    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (replace(ERROR_INDEX_DEFINITION, max_bytes=1),))
    failed_partition: Final = next(iter(PARTITIONS))
    failed_index: Final = f"{failed_partition}_{ERROR_INDEX_SUFFIX}"
    logged: Final = next(message for message in caplog.messages if "Not building index" in message)
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        for statement in logged.split("finds it in place:\n", 1)[1].splitlines():
            if f'"{failed_index}"' not in statement:
                conn.execute(statement.encode())
            elif statement.startswith("CREATE INDEX"):
                _leave_an_invalid_error_index(scratch_database, failed_index, failed_partition)
            else:
                with pytest.raises(psycopg.errors.RaiseException, match="did not finish building"):
                    conn.execute(statement.encode())
    assert _index_validity(scratch_database, ERROR_INDEX_SUFFIX)[ERROR_INDEX] is False
    caplog.clear()

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(
            scratch_database,
            "public",
            (replace(ERROR_INDEX_DEFINITION, max_bytes=_table_bytes_of(scratch_database, failed_partition)),),
        )

    assert "Not building index" not in caplog.text
    validity: Final = _index_validity(scratch_database, ERROR_INDEX_SUFFIX)
    assert (validity[ERROR_INDEX], validity[failed_index]) == (True, True)


@requires_db
def test_a_partition_whose_hand_built_index_was_never_attached_is_attached_by_the_next_index_build(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A finished child index only needs its ATTACH, which reads no rows, so a partition over the cap whose hand
    build finished but whose ATTACH never ran is attached by the next index build instead of logged again."""
    _seed_spend_logs(scratch_database, partitioned=True)
    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (replace(ERROR_INDEX_DEFINITION, max_bytes=1),))
    unattached_partition: Final = next(iter(PARTITIONS))
    unattached_index: Final = f"{unattached_partition}_{ERROR_INDEX_SUFFIX}"
    logged: Final = next(message for message in caplog.messages if "Not building index" in message)
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        for statement in logged.split("finds it in place:\n", 1)[1].splitlines():
            if not (statement.startswith("DO") and f'"{unattached_index}"' in statement):
                conn.execute(statement.encode())
    before: Final = _index_validity(scratch_database, ERROR_INDEX_SUFFIX)
    assert (before[ERROR_INDEX], before[unattached_index]) == (False, True)
    assert _table_bytes_of(scratch_database, unattached_partition) > 1
    caplog.clear()

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public", (replace(ERROR_INDEX_DEFINITION, max_bytes=1),))

    assert "Not building index" not in caplog.text
    assert _index_validity(scratch_database, ERROR_INDEX_SUFFIX)[ERROR_INDEX] is True
    assert unattached_partition in {table for table, _ in _attached_children(scratch_database, ERROR_INDEX)}


@requires_db
def test_an_index_with_another_definition_is_not_taken_for_the_managed_one(scratch_database: str) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP INDEX {}").format(sql.Identifier(API_KEY_INDEX)))
    others: Final = {
        "time_then_key": _create_index(
            scratch_database, "time_then_key", "LiteLLM_SpendLogs", '("startTime", "api_key")'
        ),
        "call_id_desc": _create_index(
            scratch_database, "call_id_desc", "LiteLLM_SpendLogs", '("litellm_call_id" DESC)'
        ),
        "call_id_then_key": _create_index(
            scratch_database, "call_id_then_key", "LiteLLM_SpendLogs", '("litellm_call_id", "api_key")'
        ),
        "call_id_pattern": _create_index(
            scratch_database, "call_id_pattern", "LiteLLM_SpendLogs", '("litellm_call_id" text_pattern_ops)'
        ),
    }

    assert ensure_request_log_indexes(scratch_database, "public") is True

    oids: Final = _index_oids(scratch_database)
    assert {name: oids[name] for name in others} == others
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}
    assert _index_validity(scratch_database, "api_key_startTime_idx") == {API_KEY_INDEX: True}


@requires_db
def test_a_valid_partitioned_parent_index_under_another_name_is_renamed_with_its_children_kept(
    partitioned_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    hand_built: Final = _create_index(
        partitioned_database, "call_id_parent_by_hand", "LiteLLM_SpendLogs", '("litellm_call_id")'
    )
    children_before: Final = _attached_children(partitioned_database, "call_id_parent_by_hand")

    with caplog.at_level("INFO", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(partitioned_database, "public") is True

    assert [message for message in caplog.messages if ERROR_INDEX_SUFFIX not in message] == [
        "Renaming the equivalent index call_id_parent_by_hand on LiteLLM_SpendLogs "
        f"to {CALL_ID_INDEX} instead of building a second one",
        "Building index LiteLLM_DailyUserSpend_api_key_date_idx on LiteLLM_DailyUserSpend concurrently",
        "Building index LiteLLM_EndUserTable_restricted_idx on LiteLLM_EndUserTable concurrently",
        *(
            f"Table {index.table} does not exist yet, skipping index {index.name}"
            for index in REQUEST_LOG_INDEXES
            if index.table == "LiteLLM_SpendLogDelivery"
        ),
        "Request-log indexes are all in place",
    ]
    oids: Final = _index_oids(partitioned_database)
    assert "call_id_parent_by_hand" not in oids and oids[CALL_ID_INDEX] == hand_built
    assert _attached_children(partitioned_database, CALL_ID_INDEX) == children_before
    assert _index_validity(partitioned_database, "litellm_call_id_idx")[CALL_ID_INDEX] is True


@requires_db
def test_a_second_copy_of_a_managed_index_is_reported_with_its_drop_statement_and_left_in_place(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    assert ensure_request_log_indexes(scratch_database, "public") is True
    copy: Final = _create_index(scratch_database, "call_id_copy", "LiteLLM_SpendLogs", '("litellm_call_id")')

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ensure_request_log_indexes(scratch_database, "public") is True

    assert 'remove it with: DROP INDEX CONCURRENTLY "public"."call_id_copy"' in caplog.text
    assert _index_oids(scratch_database)["call_id_copy"] == copy


def _insert_spend_log_with_key(conn: "psycopg.Connection[tuple[object, ...]]", request_id: str, api_key: str) -> None:
    conn.execute(
        'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime", "api_key") '
        "VALUES (%s, %s, %s, %s, %s)",
        (request_id, "acompletion", "2025-06-03 14:02:11", "2025-06-03 14:02:13", api_key),
    )


def _legacy_bearer_token() -> str:
    """A raw JWT-sized bearer token the way a pre-v1.99.0 proxy stored it: random, so
    Postgres cannot compress it into the 2704-byte btree entry limit."""
    return "Bearer " + secrets.token_hex(1600)


_HASH_LEGACY_KEYS: Final = (
    'UPDATE "LiteLLM_SpendLogs" SET api_key = encode(sha256(convert_to('
    "regexp_replace(api_key, '^[Bb][Ee][Aa][Rr][Ee][Rr] ', ''), 'UTF8')), 'hex') "
    "WHERE api_key <> '' AND api_key !~ '^[0-9a-fA-F]{64}$' AND api_key !~ '^hashed-jwt-[0-9A-Fa-f]{64}$'"
)


@requires_db
@RESOLVERS
@pytest.mark.parametrize("release", (API_KEY_INDEX_MIGRATION,), ids=("v1.102.1",))
def test_the_migration_job_applies_every_migration_and_only_the_index_build_waits_for_too_long_keys(
    scratch_database: str, use_v2_resolver: bool
) -> None:
    """Rows never stop an upgrade. The migrations go through, and the one request-log index
    whose keys do not fit is left for the next build with the rows named in the log."""
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        _insert_spend_log_with_key(conn, "legacy-1", _legacy_bearer_token())
        _insert_spend_log_with_key(conn, "legacy-2", _legacy_bearer_token())
        _insert_spend_log_with_key(conn, "hashed-1", "a" * 64)
    ledger_before: Final = _ledger(scratch_database)

    assert ProxyExtrasDBManager.run_migration_job(use_migrate=True, use_v2_resolver=use_v2_resolver) is False
    assert len(_ledger(scratch_database)) > len(ledger_before), "the rows must not hold back a single migration"
    assert API_KEY_INDEX not in _index_validity(scratch_database, "api_key_startTime_idx")

    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(_HASH_LEGACY_KEYS)
    assert ProxyExtrasDBManager.run_migration_job(use_migrate=True, use_v2_resolver=use_v2_resolver) is True
    assert _index_validity(scratch_database, "api_key_startTime_idx") == {API_KEY_INDEX: True}


@requires_db
@pytest.mark.parametrize("release", (API_KEY_INDEX_MIGRATION,), ids=("v1.102.1",))
def test_a_serving_proxy_index_build_that_meets_too_long_keys_reports_the_rows_instead_of_the_postgres_error(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=True) is True
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        _insert_spend_log_with_key(conn, "legacy-1", _legacy_bearer_token())

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        built: Final = ensure_request_log_indexes(scratch_database, "public")

    assert built is False
    assert f"Not building index {API_KEY_INDEX}" in caplog.text, caplog.text
    assert '"LiteLLM_SpendLogs".api_key, startTime: 1 row(s) with an index entry over 2704 bytes' in caplog.text, (
        caplog.text
    )
    assert "exceeds btree version 4 maximum" not in caplog.text, caplog.text
    assert API_KEY_INDEX not in _index_validity(scratch_database, "api_key_startTime_idx")


@requires_db
@pytest.mark.parametrize(
    ("index_columns", "s_value", "t_value", "longest_fitting_key", "described_as"),
    (
        (("k", "t"), None, "2025-06-03 14:02:11", 2684, "k up to 2685 bytes"),
        (("s", "k"), "q" * 20, None, 2668, "s up to 20 bytes, k up to 2669 bytes"),
        (("s", "k"), None, None, 2684, "k up to 2685 bytes"),
    ),
    ids=("key then timestamp", "20-byte text then key", "NULL then key"),
)
def test_the_entry_size_check_draws_the_line_exactly_where_postgres_does(
    scratch_database: str,
    index_columns: tuple[str, ...],
    s_value: str | None,
    t_value: str | None,
    longest_fitting_key: int,
    described_as: str,
) -> None:
    """One row's key is the longest that still fits the index entry, the other's is one byte
    longer. Where that line falls depends on the other indexed column, its alignment and the
    null bitmap, so the same two rows go through the check and through Postgres."""
    create_index: Final = sql.SQL('CREATE INDEX "entry_probe_idx" ON "entry_probe" ({})').format(
        sql.SQL(", ").join(sql.Identifier(column) for column in index_columns)
    )
    fitting_key: Final = secrets.token_hex(longest_fitting_key)[:longest_fitting_key]
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute('CREATE TABLE "entry_probe" ("s" TEXT, "k" TEXT, "t" TIMESTAMP(3))')
        conn.execute(
            'INSERT INTO "entry_probe" ("s", "k", "t") VALUES (%s, %s, %s), (%s, %s, %s)',
            (
                s_value,
                fitting_key,
                t_value,
                s_value,
                secrets.token_hex(longest_fitting_key)[: longest_fitting_key + 1],
                t_value,
            ),
        )
        findings: Final = migration_data_checks.find_blockers(
            conn, "public", migration_data_checks.checks_for_index("entry_probe", "entry_probe_idx", index_columns)
        )
        with pytest.raises(psycopg.errors.ProgramLimitExceeded, match="exceeds btree version 4 maximum 2704"):
            conn.execute(create_index)
        conn.execute('TRUNCATE "entry_probe"')
        conn.execute('INSERT INTO "entry_probe" ("s", "k", "t") VALUES (%s, %s, %s)', (s_value, fitting_key, t_value))
        conn.execute(create_index)

    (finding,) = findings
    assert isinstance(finding, migration_data_checks.BlockedChange)
    assert finding.rows == 1, "the check must count the row one byte over the line and not the row on it"
    assert finding.detail == f"with an index entry over 2704 bytes, largest 2712 bytes ({described_as})"


@requires_db
def test_a_value_postgres_compresses_under_the_limit_is_not_counted_while_random_text_of_that_length_is(
    scratch_database: str,
) -> None:
    """Postgres compresses a long value before it checks the entry size, so 3000 repeated
    bytes index fine while 3000 random hex bytes do not. The check must draw the same line."""
    create_index: Final = sql.SQL('CREATE INDEX "compress_probe_idx" ON "compress_probe" ("k")')
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute('CREATE TABLE "compress_probe" ("k" TEXT)')
        conn.execute('INSERT INTO "compress_probe" ("k") VALUES (%s), (%s)', ("a" * 3000, secrets.token_hex(1500)))
        findings: Final = migration_data_checks.find_blockers(
            conn, "public", migration_data_checks.checks_for_index("compress_probe", "compress_probe_idx", ("k",))
        )
        with pytest.raises(psycopg.errors.ProgramLimitExceeded, match="index row size 3016 exceeds"):
            conn.execute(create_index)
        conn.execute('TRUNCATE "compress_probe"')
        conn.execute('INSERT INTO "compress_probe" ("k") VALUES (%s)', ("a" * 3000,))
        conn.execute(create_index)
        stored: Final = conn.execute('SELECT octet_length("k"), pg_column_size("k") FROM "compress_probe"').fetchone()

    assert stored is not None and stored[0] == 3000 and stored[1] < 2704, stored
    (finding,) = findings
    assert isinstance(finding, migration_data_checks.BlockedChange)
    assert finding.rows == 1, "only the random key is too long for the index once Postgres compresses the other"
    assert finding.detail == "with an index entry over 2704 bytes, largest 3016 bytes (k up to 3000 bytes)"


def _postgres_rejects_an_index_on(conn: "psycopg.Connection[tuple[object, ...]]", key: str) -> bool:
    conn.execute('DROP TABLE IF EXISTS "one_key"')
    conn.execute('CREATE TABLE "one_key" ("k" TEXT)')
    conn.execute('INSERT INTO "one_key" ("k") VALUES (%s)', (key,))
    try:
        conn.execute('CREATE INDEX "one_key_idx" ON "one_key" ("k")')
    except psycopg.errors.ProgramLimitExceeded:
        return True
    return False


@requires_db
def test_the_check_flags_exactly_the_compressed_keys_postgres_rejects_at_the_entry_limit(scratch_database: str) -> None:
    """Keys that compress to a stored size just under and just over the entry limit go through the
    check and through Postgres one by one. The check must flag a key exactly when Postgres rejects it."""
    noise: Final = "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(40))
    keys: Final = tuple(noise[:n] + "a" * 1500 for n in range(2400, 2500))
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute('CREATE TABLE "stored_probe" ("k" TEXT)')
        conn.execute('INSERT INTO "stored_probe" ("k") SELECT unnest(%s::text[])', (list(keys),))
        compressed: Final = conn.execute(
            'SELECT count(*) FROM "stored_probe" WHERE pg_column_size("k") < octet_length("k") AND octet_length("k") > 2704'
        ).fetchone()
        findings: Final = migration_data_checks.find_blockers(
            conn, "public", migration_data_checks.checks_for_index("stored_probe", "stored_probe_idx", ("k",))
        )
        rejected: Final = tuple(key for key in keys if _postgres_rejects_an_index_on(conn, key))

    assert compressed == (len(keys),), "every probe key must be longer than the limit yet stored compressed"
    assert 0 < len(rejected) < len(keys), f"the probe must straddle the limit, Postgres rejected {len(rejected)}"
    (finding,) = findings
    assert isinstance(finding, migration_data_checks.BlockedChange)
    assert finding.rows == len(rejected), f"the check must flag the {len(rejected)} keys Postgres rejects and no other"


@requires_db
def test_a_scan_that_cannot_finish_in_time_is_reported_as_unverified_rather_than_passed(scratch_database: str) -> None:
    timeout_seconds: Final = 0.5
    with (
        psycopg.connect(scratch_database, autocommit=True) as conn,
        psycopg.connect(scratch_database) as holding_the_table,
    ):
        conn.execute('CREATE TABLE "preflight_slow" ("k" TEXT)')
        conn.execute("INSERT INTO \"preflight_slow\" VALUES (repeat('a', 1500))")
        holding_the_table.execute('LOCK TABLE "preflight_slow" IN ACCESS EXCLUSIVE MODE')
        (check,) = migration_data_checks.checks_for_index("preflight_slow", "preflight_slow_idx", ("k",))
        findings: Final = migration_data_checks.find_blockers(
            conn, "public", (check,), timeout_seconds=timeout_seconds
        )
        timeout_afterwards: Final = conn.execute("SHOW statement_timeout").fetchone()

    assert findings == (migration_data_checks.CouldNotVerify(check, timeout_seconds),)
    assert timeout_afterwards == ("0",), "the check must hand the session back with the timeout it found"
    assert f"could not be checked within {timeout_seconds:g} s" in migration_data_checks.report(findings)


@requires_db
def test_the_migration_job_finishes_without_an_index_it_cannot_check_in_time_and_a_serving_proxy_builds_it(
    scratch_database: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A rerun of the migration job would run out of time on the same table again, so it leaves the index out,
    logs the statement that builds it, and exits 0, while a serving proxy's background build, which nothing
    waits on, checks the whole table and builds the index."""
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(
            'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime", "litellm_call_id") '
            "SELECT 'r' || i, 'acompletion', now(), now(), md5(i::text) || repeat('a', 1500) "
            "FROM generate_series(1, 200000) AS i"
        )
    monkeypatch.setenv(migration_data_checks.MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR, "0.01")

    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ProxyExtrasDBManager.build_request_log_indexes() is True
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {}
    assert f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{CALL_ID_INDEX}" ON "public"."LiteLLM_SpendLogs"' in caplog.text

    assert ProxyExtrasDBManager.build_request_log_indexes_in_background() is True
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {CALL_ID_INDEX: True}


@requires_db
def test_a_build_cancelled_at_the_time_limit_leaves_no_index_for_writes_to_maintain_and_does_not_fail_the_job(
    scratch_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Postgres leaves an invalid index behind when it cancels CREATE INDEX CONCURRENTLY, and every insert keeps
    updating it, so the build drops it. The job reports the index as out of time rather than failed, and a
    build with no time limit makes it once the write that held the first one back is done."""
    time_limit_seconds: Final = 3.0
    with psycopg.connect(scratch_database) as open_write:
        _insert_spend_log(open_write, "held-open", "2026-08-15")
        committer: Final = threading.Timer(time_limit_seconds + 5, open_write.commit)
        committer.start()
        with caplog.at_level("INFO", logger="litellm_proxy_extras"):
            finished: Final = ensure_request_log_indexes(
                scratch_database, "public", (USER_INDEX_DEFINITION,), time_limit_seconds=lambda: time_limit_seconds
            )
        committer.join()

    assert finished is True
    assert _index_validity(scratch_database, "user_startTime_idx") == {}
    assert f"Dropping the unfinished index {USER_INDEX}" in caplog.text
    assert f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{USER_INDEX}"' in caplog.text

    assert ensure_request_log_indexes(scratch_database, "public", (USER_INDEX_DEFINITION,)) is True
    assert _index_validity(scratch_database, "user_startTime_idx") == {USER_INDEX: True}


@requires_db
def test_the_indexes_of_one_run_share_its_time_limit(scratch_database: str, caplog: pytest.LogCaptureFixture) -> None:
    """The migration job runs under the Helm chart's deadline, so a run missing several large indexes must not
    give each of them a full time limit of its own and run past that deadline with a build cut off partway."""
    time_limit_seconds: Final = 3.0
    with psycopg.connect(scratch_database, autocommit=True) as connection:
        connection.execute(f'DROP INDEX IF EXISTS "{CALL_ID_INDEX}"')
    with psycopg.connect(scratch_database) as open_write:
        _insert_spend_log(open_write, "held-open", "2026-08-15")
        committer: Final = threading.Timer(time_limit_seconds * 4, open_write.commit)
        committer.start()
        with caplog.at_level("INFO", logger="litellm_proxy_extras"):
            finished: Final = ensure_request_log_indexes(
                scratch_database,
                "public",
                (USER_INDEX_DEFINITION, CALL_ID_INDEX_DEFINITION),
                time_limit_seconds=lambda: time_limit_seconds,
            )
        committer.join()

    assert finished is True
    assert _index_validity(scratch_database, "user_startTime_idx") == {}
    assert _index_validity(scratch_database, "litellm_call_id_idx") == {}
    assert f"Index {CALL_ID_INDEX} on LiteLLM_SpendLogs did not finish" in caplog.text


def _sessions_waiting_on_spend_logs(database_url: str) -> int:
    with psycopg.connect(database_url) as conn:
        row: Final = conn.execute(
            "SELECT count(*) FROM pg_locks WHERE relation = to_regclass('\"LiteLLM_SpendLogs\"') AND NOT granted"
        ).fetchone()
    assert row is not None
    return int(row[0])


def _within(seconds: float, condition: Callable[[], bool]) -> bool:
    deadline: Final = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.1)
    return True


@requires_db
def test_a_db_push_that_starts_during_the_size_check_holds_the_build_back(scratch_database: str) -> None:
    """A db push that read which indexes exist while the size check ran would miss an index the build created
    after it and drop it with a plain DROP INDEX, so the build looks for a running db push again right before
    it creates the index."""
    with (
        psycopg.connect(scratch_database) as table_lock,
        psycopg.connect(scratch_database, autocommit=True) as db_push,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        table_lock.execute('LOCK TABLE "LiteLLM_SpendLogs" IN ACCESS EXCLUSIVE MODE')
        build: Final = pool.submit(ensure_request_log_indexes, scratch_database, "public", (USER_INDEX_DEFINITION,))
        assert _within(30, lambda: _sessions_waiting_on_spend_logs(scratch_database) > 0)
        db_push.execute("SELECT pg_advisory_lock_shared(%s)", (DB_PUSH_LOCK_KEY,))
        table_lock.commit()
        built: Final = build.result(timeout=60)

    assert built is False
    assert _index_validity(scratch_database, "user_startTime_idx") == {}


@requires_db
def test_a_background_build_tries_again_once_the_migration_lock_is_free(scratch_database: str) -> None:
    """A build a killed pod left running in Postgres holds the migration lock until it ends, and nothing waits on
    a serving proxy's build, so it tries again rather than leaving the index for the next boot."""
    with (
        psycopg.connect(scratch_database, autocommit=True) as other_process,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        other_process.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        build: Final = pool.submit(
            ensure_request_log_indexes,
            scratch_database,
            "public",
            (USER_INDEX_DEFINITION,),
            retry_while_busy_seconds=0.5,
        )
        gave_up: Final = _within(3, build.done)
        built_meanwhile: Final = _index_validity(scratch_database, "user_startTime_idx")
        other_process.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))
        built: Final = build.result(timeout=60)

    assert not gave_up
    assert built_meanwhile == {}
    assert built is True
    assert _index_validity(scratch_database, "user_startTime_idx") == {USER_INDEX: True}


@requires_db
def test_partition_builds_cut_off_at_the_time_limit_keep_the_finished_partitions_for_the_next_run(
    partitioned_database: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The default partition is built last, and a session holding a lock on it makes its build outlast the
    limit. The partitions built before then stay attached, nothing is left on the default partition, and the
    job does not fail. A later run with no time limit builds only what is left."""
    with psycopg.connect(partitioned_database, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP INDEX {}").format(sql.Identifier(USER_INDEX)))
    time_limit_seconds: Final = 30.0
    with psycopg.connect(partitioned_database) as holding_the_default_partition:
        holding_the_default_partition.execute(
            sql.SQL("LOCK TABLE {} IN SHARE UPDATE EXCLUSIVE MODE").format(sql.Identifier(DEFAULT_PARTITION))
        )
        with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
            finished: Final = ensure_request_log_indexes(
                partitioned_database, "public", (USER_INDEX_DEFINITION,), time_limit_seconds=lambda: time_limit_seconds
            )
        holding_the_default_partition.commit()

    assert finished is True
    left: Final = _index_validity(partitioned_database, "user_startTime_idx")
    assert f"{DEFAULT_PARTITION}_user_startTime_idx" not in left, left
    assert left[USER_INDEX] is False
    assert all(valid for name, valid in left.items() if name != USER_INDEX), left
    finished_children: Final = frozenset(child for _, child in _attached_children(partitioned_database, USER_INDEX))
    assert finished_children, "no partition finished before the limit"
    kept: Final = {name: oid for name, oid in _index_oids(partitioned_database).items() if name in finished_children}
    assert f"Index {USER_INDEX} on the partitions of LiteLLM_SpendLogs did not finish" in caplog.text

    assert ensure_request_log_indexes(partitioned_database, "public", (USER_INDEX_DEFINITION,)) is True
    _assert_index_covers_every_partition(partitioned_database, USER_INDEX, "user_startTime_idx")
    assert {name: oid for name, oid in _index_oids(partitioned_database).items() if name in kept} == kept


CURRENT_RELEASE: Final = "99999999999999"
REQUIRE_TEAM_ALIAS: Final = "20991231000000_require_team_alias"


def _extras_with_scratch_migration(tmp_path: Path, name: str, migration_sql: str) -> Path:
    """A copy of the shipped package dir with one more migration folder, the shape `LITELLM_MIGRATION_DIR` points at."""
    extras: Final = tmp_path / "extras"
    shutil.copytree(PACKAGE / "migrations", extras / "migrations")
    shutil.copy(PACKAGE / "schema.prisma", extras / "schema.prisma")
    (extras / "migrations" / name).mkdir()
    (extras / "migrations" / name / "migration.sql").write_text(migration_sql)
    return extras


def _team_alias_is_nullable(database_url: str) -> bool:
    with psycopg.connect(database_url) as conn:
        row: Final = conn.execute(
            "SELECT is_nullable FROM information_schema.columns "
            "WHERE table_name = 'LiteLLM_TeamTable' AND column_name = 'team_alias'"
        ).fetchone()
    return row == ("YES",)


@requires_db
@pytest.mark.parametrize("release", (API_KEY_INDEX_MIGRATION,), ids=("v1.102.1",))
def test_the_dry_run_applies_every_pending_migration_in_order_and_rolls_all_of_it_back(scratch_database: str) -> None:
    ledger_before: Final = _ledger(scratch_database)
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        pending: Final = migration_data_checks.pending_migrations(conn, "public", PACKAGE / "migrations")
        result: Final = migration_dry_run.dry_run(conn, "public", PACKAGE / "migrations")

    assert result.rejected is None, result
    assert tuple(applied.name for applied in result.applied) == tuple(name for name, _ in pending)
    assert len(result.applied) > 1
    assert _ledger(scratch_database) == ledger_before, "a dry run must leave the ledger alone"
    assert _index_validity(scratch_database, "api_key_startTime_idx") == {}, "a dry run must leave no index behind"
    names: Final = tuple(name for name, _ in pending)
    assert all(set(applied.replayed) <= set(names[: names.index(applied.name)]) for applied in result.applied), (
        "a migration is only ever replayed behind a later one that depends on it"
    )
    assert "applied one at a time in a dry run" in migration_dry_run.report(result)


@requires_db
@pytest.mark.parametrize("release", (CURRENT_RELEASE,), ids=("current",))
def test_the_dry_run_reports_postgres_own_error_for_the_row_a_migration_cannot_take(
    scratch_database: str, tmp_path: Path
) -> None:
    extras: Final = _extras_with_scratch_migration(
        tmp_path, REQUIRE_TEAM_ALIAS, 'ALTER TABLE "LiteLLM_TeamTable" ALTER COLUMN "team_alias" SET NOT NULL;\n'
    )
    ledger_before: Final = _ledger(scratch_database)
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute('INSERT INTO "LiteLLM_TeamTable" ("team_id") VALUES (%s)', ("no-alias",))
        result: Final = migration_dry_run.dry_run(conn, "public", extras / "migrations")

    assert result.rejected is not None, result
    assert result.rejected.name == REQUIRE_TEAM_ALIAS
    assert 'column "team_alias" of relation "LiteLLM_TeamTable" contains null values' in result.rejected.error
    assert result.applied == ()
    assert _team_alias_is_nullable(scratch_database), "a rejected dry run must leave the schema as it was"
    assert _ledger(scratch_database) == ledger_before


@requires_db
@pytest.mark.parametrize("release", (CURRENT_RELEASE,), ids=("current",))
def test_the_cli_summary_turns_from_postgres_error_to_timings_once_the_rows_are_fixed(
    scratch_database: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extras: Final = _extras_with_scratch_migration(
        tmp_path, REQUIRE_TEAM_ALIAS, 'ALTER TABLE "LiteLLM_TeamTable" ALTER COLUMN "team_alias" SET NOT NULL;\n'
    )
    monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(extras))
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute('INSERT INTO "LiteLLM_TeamTable" ("team_id") VALUES (%s)', ("no-alias",))

    ok, summary = ProxyExtrasDBManager.migration_dry_run_summary(use_migrate=True)
    assert ok is False
    assert summary.startswith(f"Migration {REQUIRE_TEAM_ALIAS} fails on this database after "), summary
    assert "contains null values" in summary

    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute('UPDATE "LiteLLM_TeamTable" SET "team_alias" = \'filled\' WHERE "team_alias" IS NULL')
    ok_after, summary_after = ProxyExtrasDBManager.migration_dry_run_summary(use_migrate=True)
    assert ok_after is True
    assert summary_after.startswith("1 pending migration(s) applied one at a time in a dry run"), summary_after
    assert f"\n  {REQUIRE_TEAM_ALIAS}: " in summary_after
    assert _team_alias_is_nullable(scratch_database)


@requires_db
@pytest.mark.parametrize("release", (CURRENT_RELEASE,), ids=("current",))
def test_a_migration_that_depends_on_the_one_before_it_is_replayed_with_it_while_independent_ones_run_alone(
    scratch_database: str, tmp_path: Path
) -> None:
    extras: Final = _extras_with_scratch_migration(
        tmp_path, "20991231000000_add_team_region", 'ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN "region" TEXT;\n'
    )
    (extras / "migrations" / "20991231000001_index_team_region").mkdir()
    (extras / "migrations" / "20991231000001_index_team_region" / "migration.sql").write_text(
        'CREATE INDEX CONCURRENTLY "LiteLLM_TeamTable_region_idx" ON "LiteLLM_TeamTable"("region");\n'
    )
    (extras / "migrations" / "20991231000002_index_team_alias").mkdir()
    (extras / "migrations" / "20991231000002_index_team_alias" / "migration.sql").write_text(
        'CREATE INDEX "LiteLLM_TeamTable_alias_idx" ON "LiteLLM_TeamTable"("team_alias");\n'
    )
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        result: Final = migration_dry_run.dry_run(conn, "public", extras / "migrations")
        region: Final = conn.execute(
            "SELECT 1 FROM information_schema.columns WHERE table_name = 'LiteLLM_TeamTable' AND column_name = 'region'"
        ).fetchone()

    assert result.rejected is None, result
    assert tuple((applied.name, applied.replayed) for applied in result.applied) == (
        ("20991231000000_add_team_region", ()),
        ("20991231000001_index_team_region", ("20991231000000_add_team_region",)),
        ("20991231000002_index_team_alias", ()),
    )
    assert region is None, "every transaction must have been rolled back"
    with psycopg.connect(scratch_database) as conn:
        probe_indexes: Final = conn.execute(
            "SELECT indexname FROM pg_indexes "
            "WHERE indexname IN ('LiteLLM_TeamTable_region_idx', 'LiteLLM_TeamTable_alias_idx')"
        ).fetchall()
    assert probe_indexes == [], probe_indexes


@requires_db
@pytest.mark.parametrize("release", (CURRENT_RELEASE,), ids=("current",))
def test_a_database_with_tables_but_no_ledger_is_judged_by_the_schema_diff_instead_of_replaying_history(
    scratch_database: str, tmp_path: Path
) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute("DROP TABLE _prisma_migrations")
        matching: Final = migration_dry_run.dry_run(conn, "public", PACKAGE / "migrations", baseline_check=lambda: None)
        differing: Final = migration_dry_run.dry_run(
            conn,
            "public",
            PACKAGE / "migrations",
            baseline_check=lambda: (
                "the schema differs from this build. prisma migrate diff:\nALTER TABLE x ADD COLUMN y TEXT;"
            ),
        )
        custom: Final = migration_dry_run.dry_run(
            conn,
            "public",
            PACKAGE / "migrations",
            baseline_check=lambda: ProxyExtrasDBManager._baseline_refusal(
                _extras_with_scratch_migration(
                    tmp_path, "20991231000000_custom", 'ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN "c" TEXT;\n'
                )
            ),
        )

    assert matching.ok is True and matching.applied == ()
    assert "nothing to dry-run" in migration_dry_run.report(matching)
    assert differing.ok is False
    assert "ALTER TABLE x ADD COLUMN y TEXT;" in migration_dry_run.report(differing)
    assert custom.ok is False
    assert "custom migration history" in migration_dry_run.report(custom)


def _partition_bounds(database_url: str) -> dict[str, str]:
    with psycopg.connect(database_url) as conn:
        rows: Final = conn.execute(
            "SELECT c.relname, pg_get_expr(c.relpartbound, c.oid) FROM pg_inherits i "
            "JOIN pg_class c ON c.oid = i.inhrelid WHERE i.inhparent = '\"LiteLLM_SpendLogs\"'::regclass"
        ).fetchall()
    return {str(name): str(bound) for name, bound in rows}


@requires_db
@pytest.mark.parametrize("interval", ("day", "week", "month"))
def test_the_partition_runbook_creates_the_partitions_the_cleanup_job_would_so_a_new_row_skips_default(
    scratch_database: str, interval: str
) -> None:
    with psycopg.connect(scratch_database, autocommit=True) as conn:
        conn.execute(_runbook_on(RUNBOOK_DAY, interval))
        _insert_spend_log(conn, "after-swap", f"{RUNBOOK_DAY} 12:00:00")
        landed: Final = conn.execute(
            'SELECT tableoid::regclass::text FROM "LiteLLM_SpendLogs" WHERE request_id = %s', ("after-swap",)
        ).fetchone()

    expected: Final = {
        name: f"FOR VALUES FROM ('{lower} 00:00:00') TO ('{upper} 00:00:00')"
        for name, lower, upper in upcoming_partitions(RUNBOOK_DAY, interval, SPEND_LOG_PARTITION_PRECREATE_AHEAD)
    }
    assert _partition_bounds(scratch_database) == expected | {DEFAULT_PARTITION: "DEFAULT"}
    assert landed == (f'"{upcoming_partitions(RUNBOOK_DAY, interval, 0)[0][0]}"',)


@pytest.fixture
def sql_ascii_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    admin_url: Final = _base_url()
    name: Final = f"sql_ascii_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(
            sql.SQL("CREATE DATABASE {} ENCODING 'SQL_ASCII' LC_COLLATE 'C' LC_CTYPE 'C' TEMPLATE template0").format(
                sql.Identifier(name)
            )
        )
    database_url: Final = f"{admin_url.rsplit('/', 1)[0]}/{name}"
    try:
        monkeypatch.delenv("DIRECT_URL", raising=False)
        monkeypatch.delenv("PGCLIENTENCODING", raising=False)
        monkeypatch.setenv("DATABASE_URL", database_url)
        yield database_url
    finally:
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@requires_db
@RESOLVERS
def test_a_sql_ascii_database_migrates_on_every_boot_and_gets_its_request_log_indexes(
    sql_ascii_database: str, use_v2_resolver: bool
) -> None:
    assert _migration_job(use_v2_resolver) is True
    assert _migration_job(use_v2_resolver) is True

    assert ensure_request_log_indexes(sql_ascii_database, "public") is True
    with psycopg.connect(sql_ascii_database, client_encoding="utf8") as conn:
        valid: Final = conn.execute(
            "SELECT c.relname, i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname IN (%s, %s)",
            (API_KEY_INDEX, CALL_ID_INDEX),
        ).fetchall()
    assert sorted(valid) == sorted([(API_KEY_INDEX, True), (CALL_ID_INDEX, True)])
