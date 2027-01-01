import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import Final

import psycopg
import pytest
from integration._support.client import Gateway, eventually
from integration._support.database import scratch_database
from integration._support.process import LEGACY_MIGRATE_DEPLOY, MIGRATE_DEPLOY, owned_proxy_process
from litellm_proxy_extras.migration_lock import DB_PUSH_LOCK_KEY, MIGRATION_LOCK_KEY
from litellm_proxy_extras.request_log_indexes import REQUEST_LOG_INDEXES, ensure_request_log_indexes
from psycopg import sql
from psycopg.rows import class_row

from litellm.constants import SPEND_LOG_PARTITION_PRECREATE_AHEAD
from litellm.proxy.db.db_transaction_queue.spend_logs_partition_manager import upcoming_partitions

pytestmark: Final = pytest.mark.timeout(360)

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
PRISMA_DIR: Final = REPO_ROOT / "litellm" / "proxy-extras" / "litellm_proxy_extras"
PARTITION_SCRIPT: Final = REPO_ROOT / "litellm/scripts" / "db" / "partition_spend_logs.sql"
SHIPPED_MIGRATIONS: Final = tuple(sorted(path.name for path in (PRISMA_DIR / "migrations").iterdir() if path.is_dir()))
API_KEY_INDEX_MIGRATION: Final = "20260823000000_add_spend_logs_api_key_starttime_index"
CALL_ID_INDEX_MIGRATION: Final = "20260831120001_spend_logs_litellm_call_id_index"
ORIGINAL_MIGRATION_SQL: Final = MappingProxyType(
    {
        "20250510142544_add_session_id_index_spend_logs": (
            'CREATE INDEX IF NOT EXISTS "LiteLLM_SpendLogs_session_id_idx" '
            'ON "LiteLLM_SpendLogs"("session_id");\n'
        ),
        "20260226120000_add_spend_log_tool_index": (
            'CREATE TABLE IF NOT EXISTS "LiteLLM_SpendLogToolIndex" (\n'
            '    "request_id" TEXT NOT NULL,\n'
            '    "tool_name" TEXT NOT NULL,\n'
            '    "start_time" TIMESTAMP(3) NOT NULL,\n'
            '\n'
            '    CONSTRAINT "LiteLLM_SpendLogToolIndex_pkey" PRIMARY KEY ("request_id","tool_name")\n'
            ');\n'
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
MIGRATION_JOB_SECONDS: Final = 300
INDEXES_IN_PLACE: Final = "Request-log indexes are all in place"
INDEX_BUILD_LINES: Final = ("Building index", "Attached index")
BUILD_SECONDS: Final = 60
ORIGINAL_SPEND_LOGS_INDEXES: Final = (
    "LiteLLM_SpendLogs_api_key_startTime_idx",
    "LiteLLM_SpendLogs_litellm_call_id_idx",
    "LiteLLM_SpendLogs_session_id_idx",
    "LiteLLM_SpendLogs_startTime_request_id_idx",
)
SPEND_LOGS_INDEXES: Final = (
    *ORIGINAL_SPEND_LOGS_INDEXES,
    "LiteLLM_SpendLogs_user_startTime_idx",
    "LiteLLM_SpendLogs_error_code_startTime_idx",
)
JOB_ONLY_INDEXES: Final = tuple(
    index.name
    for index in REQUEST_LOG_INDEXES
    if not any(index.name in script for script in ORIGINAL_MIGRATION_SQL.values())
)
POPULATED_PARTITIONS: Final = MappingProxyType(
    {
        "LiteLLM_SpendLogs_p2026_08": ("2026-08-01", "2026-09-01"),
        "LiteLLM_SpendLogs_p2026_09": ("2026-09-01", "2026-10-01"),
    }
)
DEFAULT_PARTITION: Final = "LiteLLM_SpendLogs_pdefault"
RUNBOOK_DAY: Final = date(2026, 1, 15)
RUNBOOK_TODAY: Final = "today CONSTANT date := (now() AT TIME ZONE 'UTC')::date;"
ROWS_PER_PARTITION: Final = 500
PARTITIONED_PARENT_ERROR: Final = 'cannot create index on partitioned table "LiteLLM_SpendLogs" concurrently'


@dataclass(frozen=True, slots=True)
class Resolver:
    """One migration resolver as the serving proxy selects it (CLI flags) and as the
    migration job selects it (environment)."""

    proxy_flags: tuple[str, ...]
    job_environment: Mapping[str, str]


V2: Final = Resolver(MIGRATE_DEPLOY, MappingProxyType({"USE_V2_MIGRATION_RESOLVER": "true"}))
LEGACY: Final = Resolver(LEGACY_MIGRATE_DEPLOY, MappingProxyType({"USE_V2_MIGRATION_RESOLVER": "false"}))
DB_PUSH: Final = Resolver(("--use_prisma_db_push",), MappingProxyType({"USE_PRISMA_DB_PUSH": "true"}))
LEGACY_DB_PUSH: Final = Resolver(
    ("--use_prisma_db_push",), MappingProxyType({"USE_PRISMA_DB_PUSH": "true", "USE_V2_MIGRATION_RESOLVER": "false"})
)
RESOLVERS: Final = pytest.mark.parametrize("resolver", (V2, LEGACY), ids=("v2", "legacy"))


def release_layout(directory: Path, migrations: tuple[str, ...]) -> Path:
    """The Prisma layout of the release that shipped `migrations`: the two index migrations
    carry the SQL they shipped with, not the inert files of this build."""
    (directory / "migrations").mkdir(parents=True)
    shutil.copy(PRISMA_DIR / "schema.prisma", directory / "schema.prisma")
    shutil.copy(PRISMA_DIR / "migrations" / "migration_lock.toml", directory / "migrations" / "migration_lock.toml")
    for name in migrations:
        shutil.copytree(PRISMA_DIR / "migrations" / name, directory / "migrations" / name)
    for name, original in ORIGINAL_MIGRATION_SQL.items():
        if name in migrations:
            (directory / "migrations" / name / "migration.sql").write_text(original)
    return directory / "schema.prisma"


def migrate_deploy(database_url: str, schema: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "DATABASE_URL": database_url},
    )


def migration_job(
    database_url: str, resolver: Resolver, environment: Mapping[str, str] = MappingProxyType({})
) -> subprocess.CompletedProcess[str]:
    """The migrations image entrypoint, as the helm migration Job runs it."""
    return subprocess.run(
        [sys.executable, "-I", str(REPO_ROOT / "litellm/runtime/migrations" / "run.py")],
        capture_output=True,
        text=True,
        timeout=MIGRATION_JOB_SECONDS,
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": database_url, **resolver.job_environment, **environment},
    )


def migration_cli(database_url: str, gateway: Gateway, resolver: Resolver) -> subprocess.CompletedProcess[str]:
    """The proxy CLI as a migration job: `--skip_server_startup` migrates, builds the
    indexes and exits by their result."""
    return subprocess.run(
        [
            sys.executable,
            "-P",
            "-m",
            "integration._support.proxy",
            "--config",
            "tests/integration/proxy_config.yaml",
            *resolver.proxy_flags,
            "--skip_server_startup",
        ],
        capture_output=True,
        text=True,
        timeout=MIGRATION_JOB_SECONDS,
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": database_url, "LITELLM_MASTER_KEY": gateway.key},
    )


def db_push(database_url: str, schema: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "prisma",
            "db",
            "push",
            "--skip-generate",
            "--accept-data-loss",
            "--schema",
            str(schema),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "DATABASE_URL": database_url},
    )


def schema_without_the_spend_logs_request_log_indexes(directory: Path) -> Path:
    """This build's schema.prisma minus the SpendLogs indexes the request-log index build owns,
    as a db push deployment of an earlier release declared it."""
    declarations: Final = frozenset(
        f"@@index([{', '.join(index.columns)}])"
        for index in REQUEST_LOG_INDEXES
        if index.table == "LiteLLM_SpendLogs" and index.predicate is None and not index.keyed_on_expression
    )
    current: Final = (PRISMA_DIR / "schema.prisma").read_text()
    model: Final = re.search(r"^model LiteLLM_SpendLogs \{$.*?^\}$", current, re.DOTALL | re.MULTILINE)
    assert model is not None
    lines: Final = model.group(0).splitlines(keepends=True)
    trimmed: Final = "".join(line for line in lines if line.strip() not in declarations)
    directory.mkdir(parents=True)
    schema: Final = directory / "schema.prisma"
    schema.write_text(current.replace(model.group(0), trimmed))
    return schema


def deploy_schema_before_the_index_migrations(database_url: str, directory: Path) -> None:
    older: Final = tuple(name for name in SHIPPED_MIGRATIONS if name < API_KEY_INDEX_MIGRATION)
    deployed: Final = migrate_deploy(database_url, release_layout(directory / "older-release", older))
    assert deployed.returncode == 0, deployed.stdout + deployed.stderr


def deploy_the_original_index_migrations(database_url: str, directory: Path) -> subprocess.CompletedProcess[str]:
    """Boot the v1.103.0 layout once: on a partitioned table its CONCURRENTLY call_id index
    fails with P3018 and leaves the ledger row unfinished, on a plain table both apply."""
    return migrate_deploy(database_url, release_layout(directory / "v1.103.0", SHIPPED_MIGRATIONS))


def fail_the_call_id_index_migration_like_the_shipped_release(database_url: str, directory: Path) -> None:
    deployed: Final = deploy_the_original_index_migrations(database_url, directory)
    assert deployed.returncode != 0, deployed.stdout
    assert "P3018" in deployed.stderr and PARTITIONED_PARENT_ERROR in deployed.stderr, deployed.stderr
    assert ledger(database_url)[CALL_ID_INDEX_MIGRATION] is False


def partition_spend_logs(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as connection:
        script: Final = PARTITION_SCRIPT.read_text()
        assert RUNBOOK_TODAY in script, "the runbook no longer sets today"
        connection.execute(script.replace(RUNBOOK_TODAY, f"today CONSTANT date := '{RUNBOOK_DAY}';").encode())
        for partition, (start, stop) in POPULATED_PARTITIONS.items():
            add_partition(connection, partition, start, stop)
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "api_key", "startTime", "endTime") '
                "SELECT %s || n, 'acompletion', 'sk-' || (n %% 7), %s::timestamp + (n * interval '1 minute'), "
                "%s::timestamp + (n * interval '1 minute') + interval '1 second' FROM generate_series(1, %s) AS n",
                (partition, start, start, ROWS_PER_PARTITION),
            )
        connection.execute(
            'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime") '
            "SELECT 'default-' || n, 'acompletion', '2026-07-01'::timestamp + (n * interval '1 minute'), "
            "'2026-07-01'::timestamp + (n * interval '1 minute') FROM generate_series(1, %s) AS n",
            (ROWS_PER_PARTITION,),
        )


@dataclass(frozen=True, slots=True)
class _LedgerRow:
    name: str
    finished: bool


@dataclass(frozen=True, slots=True)
class _IndexRow:
    index: str
    valid: bool


@dataclass(frozen=True, slots=True)
class _OidRow:
    index: str
    oid: int


@dataclass(frozen=True, slots=True)
class _AttachedRow:
    partition: str
    parent_index: str
    valid: bool


def ledger(database_url: str) -> Mapping[str, bool]:
    """Every migration in the ledger that was not rolled back, mapped to whether it finished."""
    with psycopg.connect(database_url) as connection, connection.cursor(row_factory=class_row(_LedgerRow)) as cursor:
        rows: Final = cursor.execute(
            'SELECT migration_name AS name, finished_at IS NOT NULL AS finished FROM "_prisma_migrations" '
            "WHERE rolled_back_at IS NULL ORDER BY migration_name"
        ).fetchall()
    return MappingProxyType({row.name: row.finished for row in rows})


def parent_index_validity(database_url: str) -> Mapping[str, bool]:
    with psycopg.connect(database_url) as connection, connection.cursor(row_factory=class_row(_IndexRow)) as cursor:
        rows: Final = cursor.execute(
            "SELECT c.relname AS index, x.indisvalid AS valid FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid "
            "WHERE x.indrelid = '\"LiteLLM_SpendLogs\"'::regclass AND c.relname = ANY(%s)",
            (list(SPEND_LOGS_INDEXES),),
        ).fetchall()
    return MappingProxyType({row.index: row.valid for row in rows})


def index_oids(database_url: str) -> Mapping[str, int]:
    """index name -> oid for the SpendLogs indexes on the parent or any partition; a rebuild changes the oid."""
    with psycopg.connect(database_url) as connection, connection.cursor(row_factory=class_row(_OidRow)) as cursor:
        rows: Final = cursor.execute(
            "SELECT c.relname AS index, c.oid::int AS oid FROM pg_index x JOIN pg_class c ON c.oid = x.indexrelid "
            "WHERE x.indrelid = '\"LiteLLM_SpendLogs\"'::regclass OR x.indrelid IN "
            "(SELECT inhrelid FROM pg_inherits WHERE inhparent = '\"LiteLLM_SpendLogs\"'::regclass)"
        ).fetchall()
    return MappingProxyType({row.index: row.oid for row in rows})


def attached_partition_indexes(database_url: str) -> frozenset[tuple[str, str, bool]]:
    """(partition, parent index, child is valid) for every child index attached under a SpendLogs parent index."""
    with psycopg.connect(database_url) as connection, connection.cursor(row_factory=class_row(_AttachedRow)) as cursor:
        rows: Final = cursor.execute(
            "SELECT part.relname AS partition, parent_index.relname AS parent_index, child.indisvalid AS valid "
            "FROM pg_inherits attached "
            "JOIN pg_class parent_index ON parent_index.oid = attached.inhparent "
            "JOIN pg_index child ON child.indexrelid = attached.inhrelid "
            "JOIN pg_class part ON part.oid = child.indrelid "
            "WHERE parent_index.relname = ANY(%s)",
            (list(SPEND_LOGS_INDEXES),),
        ).fetchall()
    return frozenset((row.partition, row.parent_index, row.valid) for row in rows)


def expected_attachments(partitions: tuple[str, ...]) -> frozenset[tuple[str, str, bool]]:
    return frozenset((partition, index, True) for partition, index in product(partitions, SPEND_LOGS_INDEXES))


def add_partition(connection: psycopg.Connection[tuple[object, ...]], partition: str, start: str, stop: str) -> None:
    connection.execute(
        sql.SQL('CREATE TABLE {} PARTITION OF "LiteLLM_SpendLogs" FOR VALUES FROM ({}) TO ({})').format(
            sql.Identifier(partition), sql.Literal(start), sql.Literal(stop)
        )
    )


def assert_ready(booted_gateway: Gateway) -> None:
    readiness: Final = booted_gateway.request("GET", "/health/readiness")
    assert readiness.status_code == 200, readiness.text
    assert readiness.json()["db"] == "connected", readiness.text


def assert_all_indexes_cover_every_partition(database_url: str) -> None:
    """Every populated partition's managed index is attached and valid, every parent is valid,
    and a partition created afterwards inherits every index."""
    runbook_partitions: Final = (
        name for name, _, _ in upcoming_partitions(RUNBOOK_DAY, "day", SPEND_LOG_PARTITION_PRECREATE_AHEAD)
    )
    populated: Final = (*POPULATED_PARTITIONS, DEFAULT_PARTITION, *runbook_partitions)
    assert ledger(database_url) == {name: True for name in SHIPPED_MIGRATIONS}
    assert attached_partition_indexes(database_url) == expected_attachments(populated)
    assert parent_index_validity(database_url) == {index: True for index in SPEND_LOGS_INDEXES}
    with psycopg.connect(database_url, autocommit=True) as connection:
        add_partition(connection, "LiteLLM_SpendLogs_p2026_10", "2026-10-01", "2026-11-01")
    assert attached_partition_indexes(database_url) == expected_attachments((*populated, "LiteLLM_SpendLogs_p2026_10"))


def assert_the_serving_proxy_boots_and_finds_the_indexes_in_place(
    gateway: Gateway, directory: Path, database_url: str, resolver: Resolver
) -> None:
    """The serving proxy applies the inert files, reports ready, and its background build
    finds every index already there, so it builds nothing and the catalog is untouched."""
    oids: Final = index_oids(database_url)
    with owned_proxy_process(
        gateway, directory, {"DATABASE_URL": database_url}, database_setup=resolver.proxy_flags
    ) as booted:
        assert_ready(booted.gateway)
        log: Final = eventually(
            lambda: booted.log.read_text(errors="replace"), lambda text: INDEXES_IN_PLACE in text, seconds=BUILD_SECONDS
        )
    assert ledger(database_url) == {name: True for name in SHIPPED_MIGRATIONS}
    assert not any(line in log for line in INDEX_BUILD_LINES), log[-4000:]
    assert index_oids(database_url) == oids


@RESOLVERS
def test_the_migration_job_gives_a_partitioned_table_at_the_pre_index_schema_all_indexes_per_partition(
    gateway: Gateway, tmp_path: Path, resolver: Resolver
) -> None:
    with scratch_database() as database_url:
        deploy_schema_before_the_index_migrations(database_url, tmp_path)
        partition_spend_logs(database_url)
        job: Final = migration_job(database_url, resolver)
        assert job.returncode == 0, job.stdout + job.stderr
        assert INDEXES_IN_PLACE in job.stderr + job.stdout, job.stdout + job.stderr
        assert_all_indexes_cover_every_partition(database_url)
        assert_the_serving_proxy_boots_and_finds_the_indexes_in_place(gateway, tmp_path, database_url, resolver)


@RESOLVERS
def test_the_migration_job_heals_a_partitioned_table_left_with_the_failed_call_id_ledger_row(
    gateway: Gateway, tmp_path: Path, resolver: Resolver
) -> None:
    with scratch_database() as database_url:
        deploy_schema_before_the_index_migrations(database_url, tmp_path)
        partition_spend_logs(database_url)
        fail_the_call_id_index_migration_like_the_shipped_release(database_url, tmp_path)
        job: Final = migration_job(database_url, resolver)
        assert job.returncode == 0, job.stdout + job.stderr
        assert_all_indexes_cover_every_partition(database_url)
        assert_the_serving_proxy_boots_and_finds_the_indexes_in_place(gateway, tmp_path, database_url, resolver)


@RESOLVERS
def test_the_migration_job_keeps_a_plain_tables_original_indexes_and_builds_only_the_job_only_ones(
    gateway: Gateway, tmp_path: Path, resolver: Resolver
) -> None:
    with scratch_database() as database_url:
        deploy_schema_before_the_index_migrations(database_url, tmp_path)
        deployed: Final = deploy_the_original_index_migrations(database_url, tmp_path)
        assert deployed.returncode == 0, deployed.stdout + deployed.stderr
        before: Final = index_oids(database_url)
        assert set(SPEND_LOGS_INDEXES) - set(JOB_ONLY_INDEXES) <= set(before), before
        job: Final = migration_job(database_url, resolver)
        assert job.returncode == 0, job.stdout + job.stderr
        assert INDEXES_IN_PLACE in job.stderr + job.stdout, job.stdout + job.stderr
        built: Final = re.findall(r"Building index (\S+) on ", job.stderr + job.stdout)
        assert built == list(JOB_ONLY_INDEXES), job.stdout + job.stderr
        assert ledger(database_url) == {name: True for name in SHIPPED_MIGRATIONS}
        after: Final = index_oids(database_url)
        assert set(SPEND_LOGS_INDEXES) <= set(after), after
        assert {name: oid for name, oid in after.items() if name in before} == before
        assert_the_serving_proxy_boots_and_finds_the_indexes_in_place(gateway, tmp_path, database_url, resolver)


@RESOLVERS
def test_an_upgrade_whose_new_index_outlasts_the_job_time_limit_finishes_and_logs_how_to_build_it(
    gateway: Gateway, tmp_path: Path, resolver: Resolver
) -> None:
    """A release that adds an index to a spend log table too big to check and build within
    LITELLM_MIGRATION_DATA_CHECK_TIMEOUT must not fail the upgrade's migration job, since every retry would
    run out of time the same way. The job leaves the index out, with nothing invalid left behind, and logs the
    statement that builds it."""
    with scratch_database() as database_url:
        deploy_schema_before_the_index_migrations(database_url, tmp_path)
        deployed: Final = deploy_the_original_index_migrations(database_url, tmp_path)
        assert deployed.returncode == 0, deployed.stdout + deployed.stderr
        first: Final = migration_job(database_url, resolver)
        assert first.returncode == 0, first.stdout + first.stderr
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute('DROP INDEX "LiteLLM_SpendLogs_user_startTime_idx"')
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime", "user") '
                "SELECT 'r' || i, 'acompletion', now(), now(), md5(i::text) || repeat('a', 1500) "
                "FROM generate_series(1, 200000) AS i"
            )
        before: Final = index_oids(database_url)

        upgrade: Final = migration_job(database_url, resolver, {"LITELLM_MIGRATION_DATA_CHECK_TIMEOUT": "0.01"})

        output: Final = upgrade.stdout + upgrade.stderr
        assert upgrade.returncode == 0, output
        assert (
            'CREATE INDEX CONCURRENTLY IF NOT EXISTS "LiteLLM_SpendLogs_user_startTime_idx" '
            'ON "public"."LiteLLM_SpendLogs" ("user", "startTime")'
        ) in output, output
        assert index_oids(database_url) == before


@RESOLVERS
def test_a_serving_proxy_that_runs_the_migrations_itself_builds_all_indexes_after_it_is_ready(
    gateway: Gateway, tmp_path: Path, resolver: Resolver
) -> None:
    """A deployment that runs migrate deploy from the serving proxy and never runs the
    migration job answers readiness with the inert files applied, then its background build
    puts every index on each partition."""
    with scratch_database() as database_url:
        deploy_schema_before_the_index_migrations(database_url, tmp_path)
        partition_spend_logs(database_url)
        assert "LiteLLM_SpendLogs_litellm_call_id_idx" not in parent_index_validity(database_url)
        with owned_proxy_process(
            gateway, tmp_path, {"DATABASE_URL": database_url}, database_setup=resolver.proxy_flags
        ) as booted:
            assert_ready(booted.gateway)
            assert ledger(database_url) == {name: True for name in SHIPPED_MIGRATIONS}
            log: Final = eventually(
                lambda: booted.log.read_text(errors="replace"),
                lambda text: INDEXES_IN_PLACE in text,
                seconds=BUILD_SECONDS,
            )
        assert "Building index" in log and "Attached index" in log, log[-4000:]
        assert_all_indexes_cover_every_partition(database_url)


def test_the_cli_run_as_a_migration_job_builds_all_indexes_before_it_exits(gateway: Gateway, tmp_path: Path) -> None:
    with scratch_database() as database_url:
        deploy_schema_before_the_index_migrations(database_url, tmp_path)
        partition_spend_logs(database_url)
        job: Final = migration_cli(database_url, gateway, V2)
        assert job.returncode == 0, job.stdout + job.stderr
        assert_all_indexes_cover_every_partition(database_url)


DB_PUSH_DEPLOYMENTS: Final = pytest.mark.parametrize(
    "deploy",
    (
        lambda database_url, gateway: migration_cli(database_url, gateway, DB_PUSH),
        lambda database_url, gateway: migration_job(database_url, DB_PUSH),
        lambda database_url, gateway: migration_job(database_url, LEGACY_DB_PUSH),
    ),
    ids=("proxy-cli", "migration-job-v2", "migration-job-legacy"),
)


@DB_PUSH_DEPLOYMENTS
def test_a_db_push_deployment_leaves_the_spend_logs_indexes_to_the_concurrent_build(
    gateway: Gateway, tmp_path: Path, deploy: Callable[[str, Gateway], subprocess.CompletedProcess[str]]
) -> None:
    """prisma db push creates a missing index with a plain CREATE INDEX, which blocks spend log
    writes for the whole build, so every db push path leaves them to the concurrent build."""
    with scratch_database() as database_url:
        earlier: Final = db_push(database_url, schema_without_the_spend_logs_request_log_indexes(tmp_path / "earlier"))
        assert earlier.returncode == 0, earlier.stdout + earlier.stderr
        assert not set(SPEND_LOGS_INDEXES) & set(index_oids(database_url))
        job: Final = deploy(database_url, gateway)
        assert job.returncode == 0, job.stdout + job.stderr
        built: Final = re.findall(r"Building index (\S+) on ", job.stderr + job.stdout)
        assert set(SPEND_LOGS_INDEXES) <= set(built), job.stdout + job.stderr
        assert parent_index_validity(database_url) == {index: True for index in SPEND_LOGS_INDEXES}


def test_a_db_push_proxy_builds_the_spend_logs_indexes_on_a_table_too_big_to_check_within_the_job_limit(
    gateway: Gateway, tmp_path: Path
) -> None:
    """The migration job gives up on a size check that outlasts LITELLM_MIGRATION_DATA_CHECK_TIMEOUT, but nothing
    waits on a serving proxy's background build, so it checks the whole table and builds every index."""
    with scratch_database() as database_url:
        earlier: Final = db_push(database_url, schema_without_the_spend_logs_request_log_indexes(tmp_path / "earlier"))
        assert earlier.returncode == 0, earlier.stdout + earlier.stderr
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(
                'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime", "litellm_call_id") '
                "SELECT 'r' || i, 'acompletion', now(), now(), md5(i::text) || repeat('a', 1500) "
                "FROM generate_series(1, 200000) AS i"
            )
        with owned_proxy_process(
            gateway, tmp_path, {"DATABASE_URL": database_url, "LITELLM_MIGRATION_DATA_CHECK_TIMEOUT": "0.01"}
        ) as booted:
            assert_ready(booted.gateway)
            eventually(
                lambda: booted.log.read_text(errors="replace"),
                lambda text: INDEXES_IN_PLACE in text,
                seconds=BUILD_SECONDS * 3,
            )
        assert parent_index_validity(database_url) == {index: True for index in SPEND_LOGS_INDEXES}


@DB_PUSH_DEPLOYMENTS
def test_a_db_push_deployment_that_cannot_build_the_spend_logs_indexes_yet_leaves_them_unbuilt(
    gateway: Gateway, tmp_path: Path, deploy: Callable[[str, Gateway], subprocess.CompletedProcess[str]]
) -> None:
    """While another replica holds the migration lock the concurrent build skips them, and prisma db push
    must not build them with a plain CREATE INDEX in its place."""
    with scratch_database() as database_url:
        earlier: Final = db_push(database_url, schema_without_the_spend_logs_request_log_indexes(tmp_path / "earlier"))
        assert earlier.returncode == 0, earlier.stdout + earlier.stderr
        with psycopg.connect(database_url, autocommit=True) as other_replica:
            other_replica.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
            job: Final = deploy(database_url, gateway)
        assert job.returncode != 0, job.stdout + job.stderr
        assert not set(SPEND_LOGS_INDEXES) & set(index_oids(database_url)), job.stdout + job.stderr


def access_exclusive_waits_on_spend_logs(database_url: str) -> int:
    with psycopg.connect(database_url) as connection:
        row: Final = connection.execute(
            "SELECT count(*) FROM pg_locks WHERE relation = '\"LiteLLM_SpendLogs\"'::regclass "
            "AND mode = 'AccessExclusiveLock' AND NOT granted"
        ).fetchone()
    assert row is not None
    return int(row[0])


def ticks_until_done(job: "Future[subprocess.CompletedProcess[str]]", seconds: float) -> Iterator[None]:
    deadline: Final = time.monotonic() + seconds
    while not job.done() and time.monotonic() < deadline:
        yield None
        time.sleep(0.2)


@DB_PUSH_DEPLOYMENTS
def test_a_db_push_deployment_keeps_another_replicas_unfinished_index_build_without_waiting_for_it(
    gateway: Gateway, tmp_path: Path, deploy: Callable[[str, Gateway], subprocess.CompletedProcess[str]]
) -> None:
    """Another replica's CREATE INDEX CONCURRENTLY shows as an invalid index until it finishes. A db push whose
    schema left that index out would drop it with a plain DROP INDEX, which queues behind the build and stalls
    every spend log read and write queued behind it. Waiting for the build would keep the proxy from starting
    for as long as the build runs, which on a large table, or for a build a killed pod left running, is hours."""
    index: Final = next(
        index for index in REQUEST_LOG_INDEXES if index.table == "LiteLLM_SpendLogs" and index.predicate is None
    )
    create: Final = sql.SQL("CREATE INDEX CONCURRENTLY {} ON {} ({})").format(
        sql.Identifier(index.name),
        sql.Identifier(index.table),
        sql.SQL(", ").join(sql.Identifier(column) for column in index.columns),
    )
    with scratch_database() as database_url:
        earlier: Final = db_push(database_url, schema_without_the_spend_logs_request_log_indexes(tmp_path / "earlier"))
        assert earlier.returncode == 0, earlier.stdout + earlier.stderr
        with (
            psycopg.connect(database_url) as writer,
            psycopg.connect(database_url, autocommit=True) as other_replica,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            writer.execute(
                'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "startTime", "endTime", "litellm_call_id") '
                "VALUES ('open-write', 'acompletion', now(), now(), 'open-write')"
            )
            other_replica.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
            build: Final = pool.submit(other_replica.execute, create)
            building: Final = eventually(lambda: index_oids(database_url), lambda oids: index.name in oids, seconds=30)
            assert parent_index_validity(database_url)[index.name] is False
            job: Final = pool.submit(deploy, database_url, gateway)
            waits: Final = (
                access_exclusive_waits_on_spend_logs(database_url) for _ in ticks_until_done(job, MIGRATION_JOB_SECONDS)
            )
            stalled: Final = next((count for count in waits if count), 0)
            finished_during_the_build: Final = job.done() and not build.done()
            writer.commit()
            build.result(timeout=BUILD_SECONDS)
            finished: Final = job.result(timeout=MIGRATION_JOB_SECONDS)
        assert stalled == 0, finished.stdout + finished.stderr
        assert finished_during_the_build, finished.stdout + finished.stderr
        assert index_oids(database_url)[index.name] == building[index.name], finished.stdout + finished.stderr
        assert parent_index_validity(database_url)[index.name] is True


def test_no_index_build_starts_while_a_db_push_is_running(tmp_path: Path) -> None:
    """A build that started after db push read which indexes exist would be missing from db push's schema, and
    db push would drop it, so every build step waits for the next index build while a db push is running."""
    with scratch_database() as database_url:
        earlier: Final = db_push(database_url, schema_without_the_spend_logs_request_log_indexes(tmp_path / "earlier"))
        assert earlier.returncode == 0, earlier.stdout + earlier.stderr
        with psycopg.connect(database_url, autocommit=True) as db_push_in_progress:
            db_push_in_progress.execute("SELECT pg_advisory_lock_shared(%s)", (DB_PUSH_LOCK_KEY,))
            assert ensure_request_log_indexes(database_url, "public") is False
            assert not set(SPEND_LOGS_INDEXES) & set(index_oids(database_url))
        assert ensure_request_log_indexes(database_url, "public") is True
        assert parent_index_validity(database_url) == {name: True for name in SPEND_LOGS_INDEXES}
