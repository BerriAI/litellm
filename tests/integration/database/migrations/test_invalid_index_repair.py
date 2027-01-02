import os
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from types import MappingProxyType
from typing import ClassVar, Final

import pytest
from litellm_proxy_extras.migration_data_checks import MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR
from litellm_proxy_extras.migration_lock import MIGRATION_LOCK_KEY
from litellm_proxy_extras.request_log_indexes import (
    REBUILD_LEFTOVER_SUFFIX,
    REQUEST_LOG_INDEXES,
    RequestLogIndex,
    ensure_request_log_indexes,
)
from litellm_proxy_extras.utils import INDEX_REPAIR_ADVISORY_LOCK_KEY, ProxyExtrasDBManager, _InvalidIndex
from typing_extensions import override

psycopg = pytest.importorskip("psycopg")

pytestmark = pytest.mark.timeout(120)

requires_db: Final = pytest.mark.skipif(
    "DATABASE_URL" not in os.environ,
    reason="requires a postgres database (DATABASE_URL)",
)

HEALTH_TABLE: Final = "LiteLLM_HealthCheckTable"
HEALTH_INDEX: Final = "LiteLLM_HealthCheckTable_model_id_model_name_checked_at_idx"
HEALTH_INDEX_COLUMNS: Final = '"model_id", "model_name", "checked_at" DESC'
SECOND_HEALTH_INDEX: Final = "LiteLLM_HealthCheckTable_model_name_idx"
LOOKALIKE_TABLE: Final = "LiteLLMLookalikeTable"
LOOKALIKE_INDEX: Final = "LiteLLMLookalikeTable_id_idx"
PARTITIONED_TABLE: Final = "LiteLLM_PartitionedTable"
PARTITIONED_INDEX: Final = "LiteLLM_PartitionedTable_id_idx"
CALL_ID_INDEX: Final = next(
    index for index in REQUEST_LOG_INDEXES if index.name == "LiteLLM_SpendLogs_litellm_call_id_idx"
)
DAILY_SPEND_INDEX: Final = next(
    index for index in REQUEST_LOG_INDEXES if index.name == "LiteLLM_DailyUserSpend_api_key_date_idx"
)
SIZE_CAPPED_INDEX: Final = next(index for index in REQUEST_LOG_INDEXES if index.max_bytes is not None)
SPEND_LOGS_COLUMNS: Final = (
    'api_key TEXT, "startTime" TIMESTAMPTZ, litellm_call_id TEXT, session_id TEXT, request_id TEXT, metadata JSONB'
)


def _base_url() -> str:
    return os.environ["DATABASE_URL"].split("?")[0]


def _index_validity(schema: str) -> Mapping[str, bool]:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        rows = conn.execute(
            "SELECT c.relname, i.indisvalid FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = %s",
            (schema,),
        ).fetchall()
    return MappingProxyType(dict(rows))


def _cancel_once_it_waits_for_an_older_snapshot(pid: int) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        for _ in range(800):
            if conn.execute(
                "SELECT pg_cancel_backend(pid) FROM pg_stat_activity WHERE pid = %s AND wait_event = 'virtualxid'",
                (pid,),
            ).fetchone():
                return
            time.sleep(0.025)
    pytest.fail("the concurrent build never waited for the older snapshot")


def _interrupt_concurrent_build(schema: str, table: str, statement: str) -> None:
    """Abort a CONCURRENTLY build while it waits on an older snapshot, the same
    spot the deadlock loser dies at, so it leaves its index INVALID."""
    with psycopg.connect(_base_url()) as pin:
        pin.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        pin.execute(f'SELECT count(*) FROM "{schema}"."{table}"')
        with psycopg.connect(_base_url(), autocommit=True) as builder, ThreadPoolExecutor(max_workers=1) as pool:
            cancelled: Final = pool.submit(_cancel_once_it_waits_for_an_older_snapshot, builder.info.backend_pid)
            with pytest.raises(psycopg.errors.QueryCanceled):
                builder.execute(statement)
            cancelled.result()


def _leave_invalid_index(schema: str, table: str, index: str, columns: str) -> None:
    _interrupt_concurrent_build(
        schema, table, f'CREATE INDEX CONCURRENTLY "{index}" ON "{schema}"."{table}" ({columns})'
    )


def _leave_invalid_reindex_leftover(schema: str, table: str, index: str) -> None:
    _interrupt_concurrent_build(schema, table, f'REINDEX INDEX CONCURRENTLY "{schema}"."{index}"')


@pytest.fixture
def scratch_schema(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    schema: Final = f"invalid_index_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.execute(
            f'CREATE TABLE "{schema}"."{HEALTH_TABLE}" (model_id TEXT, model_name TEXT, checked_at TIMESTAMPTZ)'
        )
        conn.execute(f'CREATE TABLE "{schema}"."{LOOKALIKE_TABLE}" (id TEXT)')

    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"{_base_url()}?schema={schema}")
    yield schema

    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def fresh_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A brand-new database, what a first deploy sees. A scratch schema would
    not do: the migrations guard on pg_constraint by name across every schema,
    so a LiteLLM schema already pushed into public makes them skip and then
    fail, which is exactly what CI's database looks like."""
    admin_url: Final = _base_url()
    name: Final = f"invalid_index_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')

    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"{admin_url.rsplit('/', 1)[0]}/{name}")
    yield "public"

    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@requires_db
def test_repair_rebuilds_invalid_litellm_indexes_and_leaves_lookalike_tables_alone(scratch_schema: str) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    _leave_invalid_index(scratch_schema, LOOKALIKE_TABLE, LOOKALIKE_INDEX, "id")
    assert _index_validity(scratch_schema) == {HEALTH_INDEX: False, LOOKALIKE_INDEX: False}

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True, LOOKALIKE_INDEX: False}


@requires_db
@pytest.mark.parametrize("partitioned", [False, True])
def test_repair_leaves_invalid_request_log_indexes_to_their_builder(scratch_schema: str, partitioned: bool) -> None:
    table: Final = "LiteLLM_DifferentlyNamedLeaf" if partitioned else "LiteLLM_SpendLogs"
    builder_owned: Final = CALL_ID_INDEX.partition_index_name(table)
    operator_index: Final = f"{table}_api_key_date_idx"
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" (api_key TEXT, "startTime" TIMESTAMPTZ, '
            "litellm_call_id TEXT, session_id TEXT, request_id TEXT, metadata JSONB)"
            + (' PARTITION BY RANGE ("startTime")' if partitioned else "")
        )
        if partitioned:
            conn.execute(
                f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs_middle" PARTITION OF '
                f'"{scratch_schema}"."LiteLLM_SpendLogs" FOR VALUES FROM (MINVALUE) TO (MAXVALUE) '
                'PARTITION BY RANGE ("startTime")'
            )
            conn.execute(
                f'CREATE TABLE "{scratch_schema}"."{table}" PARTITION OF "{scratch_schema}"."LiteLLM_SpendLogs_middle" '
                "FOR VALUES FROM (MINVALUE) TO (MAXVALUE)"
            )
    _leave_invalid_index(scratch_schema, table, builder_owned, "litellm_call_id")
    _leave_invalid_index(scratch_schema, table, operator_index, "api_key")

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema) == {builder_owned: False, operator_index: True}

    assert ProxyExtrasDBManager.build_request_log_indexes() is True
    assert _index_validity(scratch_schema)[builder_owned] is True


@requires_db
def test_the_background_build_rebuilds_an_invalid_index_in_place_when_its_entries_cannot_be_checked_in_time(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" (api_key TEXT, "startTime" TIMESTAMPTZ, '
            "litellm_call_id TEXT, session_id TEXT, request_id TEXT, metadata JSONB)"
        )
        conn.execute(
            f'INSERT INTO "{scratch_schema}"."LiteLLM_SpendLogs" (litellm_call_id) '
            "SELECT md5(i::text) || repeat('a', 200) FROM generate_series(1, 300000) AS i"
        )
        for index in REQUEST_LOG_INDEXES:
            if index.table == "LiteLLM_SpendLogs" and index != CALL_ID_INDEX:
                conn.execute(
                    f'CREATE INDEX "{index.name}" ON "{scratch_schema}"."LiteLLM_SpendLogs" {index.definition}'
                )
    _leave_invalid_index(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name, "litellm_call_id")
    monkeypatch.setenv(MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR, "0.01")

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema)[CALL_ID_INDEX.name] is False

    assert ProxyExtrasDBManager.build_request_log_indexes() is True
    assert _index_validity(scratch_schema)[CALL_ID_INDEX.name] is True


@requires_db
def test_an_index_too_long_to_rebuild_is_tried_once_and_the_rest_of_the_index_build_still_runs(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_DailyUserSpend" (api_key UUID, date DATE)')
        conn.execute(
            f'INSERT INTO "{scratch_schema}"."LiteLLM_SpendLogs" (litellm_call_id) '
            "SELECT md5(i::text) || repeat('a', 200) FROM generate_series(1, 300000) AS i"
        )
        conn.execute(
            f'INSERT INTO "{scratch_schema}"."LiteLLM_SpendLogs" (litellm_call_id) '
            "SELECT string_agg(md5(i::text), '') FROM generate_series(1, 200) AS i"
        )
        with pytest.raises(psycopg.errors.ProgramLimitExceeded):
            conn.execute(
                f'CREATE INDEX CONCURRENTLY "{CALL_ID_INDEX.name}" '
                f'ON "{scratch_schema}"."LiteLLM_SpendLogs" {CALL_ID_INDEX.definition}'
            )
    monkeypatch.setenv(MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR, "0.01")

    assert ProxyExtrasDBManager.build_request_log_indexes() is False
    assert _index_validity(scratch_schema).get(DAILY_SPEND_INDEX.name) is True, (
        "an index after the failed rebuild must still be built"
    )

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    with caplog.at_level("WARNING", logger="litellm_proxy_extras"):
        assert ProxyExtrasDBManager.build_request_log_indexes() is False

    assert not any(name.endswith("_ccnew") for name in _index_validity(scratch_schema)), (
        "the next boot must not run the failing rebuild again"
    )
    assert any(
        CALL_ID_INDEX.name in record.getMessage() and MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR in record.getMessage()
        for record in caplog.records
    ), "the operator must be told how to let the check finish"


def _cancel_the_in_place_rebuild_once_it_waits(
    schema: str, table: str, pinned: threading.Event, cancelled: threading.Event
) -> None:
    with psycopg.connect(_base_url()) as pin, psycopg.connect(_base_url(), autocommit=True) as watcher:
        pin.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        pin.execute(f'SELECT count(*) FROM "{schema}"."{table}"')
        pinned.set()
        deadline: Final = time.monotonic() + 60
        while not cancelled.is_set() and time.monotonic() < deadline:
            if watcher.execute(
                "SELECT pg_cancel_backend(pid) FROM pg_stat_activity WHERE query LIKE %s AND wait_event_type = 'Lock'",
                (f'REINDEX INDEX CONCURRENTLY "{schema}".%',),
            ).fetchone():
                cancelled.set()
            else:
                time.sleep(0.05)


@requires_db
def test_a_cancelled_in_place_rebuild_keeps_the_invalid_index_for_the_next_build(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
        conn.execute(
            f'INSERT INTO "{scratch_schema}"."LiteLLM_SpendLogs" (litellm_call_id) '
            "SELECT md5(i::text) || repeat('a', 200) FROM generate_series(1, 300000) AS i"
        )
        for index in REQUEST_LOG_INDEXES:
            if index.table == "LiteLLM_SpendLogs" and index != CALL_ID_INDEX:
                conn.execute(
                    f'CREATE INDEX "{index.name}" ON "{scratch_schema}"."LiteLLM_SpendLogs" {index.definition}'
                )
    _leave_invalid_index(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name, "litellm_call_id")
    monkeypatch.setenv(MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR, "0.01")
    pinned: Final = threading.Event()
    cancelled: Final = threading.Event()
    canceller: Final = threading.Thread(
        target=_cancel_the_in_place_rebuild_once_it_waits,
        args=(scratch_schema, "LiteLLM_SpendLogs", pinned, cancelled),
    )
    canceller.start()
    try:
        assert pinned.wait(30)
        assert ProxyExtrasDBManager.build_request_log_indexes() is False
    finally:
        canceller.join()
    assert cancelled.is_set()
    assert _index_validity(scratch_schema).get(CALL_ID_INDEX.name) is False, (
        "a rebuild that failed for a reason other than the rows must keep the index for the next build"
    )
    assert not any(REBUILD_LEFTOVER_SUFFIX.search(name) for name in _index_validity(scratch_schema)), (
        "the cancelled rebuild must not leave its copy behind"
    )

    assert ProxyExtrasDBManager.build_request_log_indexes() is True
    assert _index_validity(scratch_schema).get(CALL_ID_INDEX.name) is True


@requires_db
@pytest.mark.parametrize(
    "index",
    [CALL_ID_INDEX, replace(CALL_ID_INDEX, name=f"{CALL_ID_INDEX.name}_{'x' * 22}")],
    ids=["short_name", "name_cut_to_fit_the_copy"],
)
def test_the_background_build_drops_the_copy_a_killed_in_place_rebuild_left(
    scratch_schema: str, index: RequestLogIndex
) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
    _leave_invalid_index(scratch_schema, "LiteLLM_SpendLogs", index.name, "litellm_call_id")
    _leave_invalid_reindex_leftover(scratch_schema, "LiteLLM_SpendLogs", index.name)
    assert len(_index_validity(scratch_schema)) == 2

    assert ensure_request_log_indexes(_base_url(), scratch_schema, indexes=(index,)) is True
    assert _index_validity(scratch_schema) == {index.name: True}


def _spend_logs_with_a_valid_call_id_index(schema: str) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
        conn.execute(
            f'CREATE INDEX "{CALL_ID_INDEX.name}" ON "{schema}"."LiteLLM_SpendLogs" {CALL_ID_INDEX.definition}'
        )


@requires_db
def test_the_background_build_drops_a_rebuild_copy_left_beside_a_valid_index(scratch_schema: str) -> None:
    _spend_logs_with_a_valid_call_id_index(scratch_schema)
    _leave_invalid_reindex_leftover(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name)
    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True, f"{CALL_ID_INDEX.name}_ccnew": False}

    assert ensure_request_log_indexes(_base_url(), scratch_schema, indexes=(CALL_ID_INDEX,)) is True
    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True}


def _wait_until_a_leftover_drop_waits_for_a_lock(schema: str) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        for _ in range(400):
            if conn.execute(
                "SELECT 1 FROM pg_stat_activity WHERE query LIKE %s AND wait_event_type = 'Lock'",
                (f'DROP INDEX CONCURRENTLY IF EXISTS "{schema}".%',),
            ).fetchone():
                return
            time.sleep(0.025)
    pytest.fail("no leftover drop waited for a lock")


def _wait_until_the_index_exists(schema: str, index: str) -> None:
    for _ in range(400):
        if index in _index_validity(schema):
            return
        time.sleep(0.025)
    pytest.fail(f"{index} never appeared")


@requires_db
def test_a_rebuild_copy_beside_a_valid_index_does_not_fail_a_second_build_while_a_reader_holds_the_table(
    scratch_schema: str,
) -> None:
    _spend_logs_with_a_valid_call_id_index(scratch_schema)
    _leave_invalid_reindex_leftover(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name)

    with ThreadPoolExecutor(max_workers=2) as pool, psycopg.connect(_base_url()) as reader:
        reader.execute(f'SELECT count(*) FROM "{scratch_schema}"."LiteLLM_SpendLogs"')
        first: Final = pool.submit(ensure_request_log_indexes, _base_url(), scratch_schema, (CALL_ID_INDEX,))
        _wait_until_a_leftover_drop_waits_for_a_lock(scratch_schema)
        second: Final = pool.submit(ensure_request_log_indexes, _base_url(), scratch_schema, (CALL_ID_INDEX,))
        _ = wait((second,), timeout=2)
        reader.rollback()
        assert second.result(timeout=90) is True, "a second build must not fail while the first waits on a reader"
        assert first.result(timeout=90) is True
    assert _index_validity(scratch_schema)[CALL_ID_INDEX.name] is True


def _let_the_deadlock_check_of_the_waiting_drop_pass() -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        row: Final = conn.execute(
            "SELECT extract(epoch FROM current_setting('deadlock_timeout')::interval)::float8"
        ).fetchone()
    assert row is not None
    time.sleep(2 * float(row[0]))


def _reindex_concurrently(schema: str, index: str) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as operator:
        operator.execute(f'REINDEX INDEX CONCURRENTLY "{schema}"."{index}"')


@requires_db
def test_the_background_build_leaves_the_copy_of_an_operators_running_rebuild_alone(scratch_schema: str) -> None:
    _spend_logs_with_a_valid_call_id_index(scratch_schema)

    with ThreadPoolExecutor(max_workers=2) as pool, psycopg.connect(_base_url()) as writer:
        writer.execute(
            f'INSERT INTO "{scratch_schema}"."LiteLLM_SpendLogs" (litellm_call_id) VALUES (%s)', ("held-open",)
        )
        operator: Final = pool.submit(_reindex_concurrently, scratch_schema, CALL_ID_INDEX.name)
        _wait_until_the_index_exists(scratch_schema, f"{CALL_ID_INDEX.name}_ccnew")
        build: Final = pool.submit(ensure_request_log_indexes, _base_url(), scratch_schema, (CALL_ID_INDEX,))
        _wait_until_a_leftover_drop_waits_for_a_lock(scratch_schema)
        _let_the_deadlock_check_of_the_waiting_drop_pass()
        writer.commit()
        operator.result(timeout=60)
        assert build.result(timeout=90) is True
    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True}


def _wait_until_the_in_place_rebuild_has_waited_for(schema: str, seconds: float) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        for _ in range(800):
            if conn.execute(
                "SELECT 1 FROM pg_stat_activity WHERE query LIKE %s AND wait_event_type = 'Lock' "
                "AND now() - query_start > make_interval(secs => %s)",
                (f'REINDEX INDEX CONCURRENTLY "{schema}".%', seconds),
            ).fetchone():
                return
            time.sleep(0.025)
    pytest.fail(f"no in-place rebuild kept waiting for {seconds} s")


@requires_db
def test_an_in_place_rebuild_beside_a_rebuild_copy_outwaits_a_lock_timeout_instead_of_leaving_another_copy(
    scratch_schema: str,
) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
    _leave_invalid_index(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name, "litellm_call_id")
    _leave_invalid_reindex_leftover(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name)
    url_with_a_lock_timeout: Final = f"{_base_url()}?options=-c%20lock_timeout%3D1s"

    with ThreadPoolExecutor(max_workers=1) as pool, psycopg.connect(_base_url()) as reader:
        reader.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        reader.execute(f'SELECT count(*) FROM "{scratch_schema}"."LiteLLM_SpendLogs"')
        build: Final = pool.submit(
            ensure_request_log_indexes, url_with_a_lock_timeout, scratch_schema, (CALL_ID_INDEX,)
        )
        _wait_until_the_in_place_rebuild_has_waited_for(scratch_schema, 3)
        reader.rollback()
        assert build.result(timeout=90) is True
    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True}, (
        "a rebuild the lock timeout stopped would leave another full-size copy"
    )


class _ReindexStoppedAfterTheSwapConnection(psycopg.Connection[tuple[object, ...]]):
    """A REINDEX CONCURRENTLY that a lock timeout stops while it drops the old index, after the rebuilt one took over."""

    @override
    def execute(
        self,
        query: psycopg.abc.Query,
        params: psycopg.abc.Params | None = None,
        *,
        prepare: bool | None = None,
        binary: bool = False,
    ) -> psycopg.Cursor[tuple[object, ...]]:
        cursor: Final = super().execute(query, params, prepare=prepare, binary=binary)
        text: Final = query.as_string(self) if isinstance(query, psycopg.sql.Composable) else str(query)
        if text.startswith("REINDEX") and "CONCURRENTLY" in text:
            raise psycopg.errors.LockNotAvailable("canceling statement due to lock timeout")
        return cursor


def _connect_with_a_rebuild_stopped_after_the_swap(database_url: str) -> psycopg.Connection[tuple[object, ...]]:
    return _ReindexStoppedAfterTheSwapConnection.connect(database_url, autocommit=True)


@requires_db
def test_an_in_place_rebuild_stopped_after_the_rebuilt_index_took_over_counts_as_built(scratch_schema: str) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
    _leave_invalid_index(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name, "litellm_call_id")

    assert (
        ensure_request_log_indexes(
            _base_url(), scratch_schema, (CALL_ID_INDEX,), connect=_connect_with_a_rebuild_stopped_after_the_swap
        )
        is True
    )
    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True}


@requires_db
def test_repair_leaves_a_rebuild_copy_of_a_request_log_index_to_the_background_build(scratch_schema: str) -> None:
    _spend_logs_with_a_valid_call_id_index(scratch_schema)
    _leave_invalid_reindex_leftover(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name)

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True, f"{CALL_ID_INDEX.name}_ccnew": False}, (
        "startup must not wait on dropping a copy the background build drops"
    )

    assert ensure_request_log_indexes(_base_url(), scratch_schema, (CALL_ID_INDEX,)) is True
    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True}


class _PostgresElevenInfo(psycopg.ConnectionInfo):
    @property
    @override
    def server_version(self) -> int:
        return 110016


class _ReindexRejectingConnection(psycopg.Connection[tuple[object, ...]]):
    rejection: ClassVar[type[psycopg.Error]]
    message: ClassVar[str]

    @override
    def execute(
        self,
        query: psycopg.abc.Query,
        params: psycopg.abc.Params | None = None,
        *,
        prepare: bool | None = None,
        binary: bool = False,
    ) -> psycopg.Cursor[tuple[object, ...]]:
        text: Final = query.as_string(self) if isinstance(query, psycopg.sql.Composable) else str(query)
        if text.startswith("REINDEX") and "CONCURRENTLY" in text:
            raise self.rejection(self.message)
        return super().execute(query, params, prepare=prepare, binary=binary)


class _PostgresElevenConnection(_ReindexRejectingConnection):
    """A server older than PostgreSQL 12, which rejects REINDEX CONCURRENTLY as a syntax error."""

    rejection = psycopg.errors.SyntaxError
    message = 'syntax error at or near "CONCURRENTLY"'

    @property
    @override
    def info(self) -> psycopg.ConnectionInfo:
        return _PostgresElevenInfo(self.pgconn)


class _FullDiskConnection(_ReindexRejectingConnection):
    """A server whose disk cannot hold the second copy a REINDEX CONCURRENTLY builds."""

    rejection = psycopg.errors.DiskFull
    message = "could not extend file: No space left on device"


def _connect_to_postgres_eleven(database_url: str) -> psycopg.Connection[tuple[object, ...]]:
    return _PostgresElevenConnection.connect(database_url, autocommit=True)


def _connect_with_a_full_disk(database_url: str) -> psycopg.Connection[tuple[object, ...]]:
    return _FullDiskConnection.connect(database_url, autocommit=True)


@requires_db
def test_the_background_build_rebuilds_an_invalid_index_on_a_server_older_than_postgres_12(
    scratch_schema: str,
) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
    _leave_invalid_index(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name, "litellm_call_id")

    assert ensure_request_log_indexes(_base_url(), scratch_schema, connect=_connect_to_postgres_eleven) is True
    assert _index_validity(scratch_schema).get(CALL_ID_INDEX.name) is True


@requires_db
def test_the_background_build_drops_and_rebuilds_an_invalid_index_the_disk_cannot_hold_twice(
    scratch_schema: str,
) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
    _leave_invalid_index(scratch_schema, "LiteLLM_SpendLogs", CALL_ID_INDEX.name, "litellm_call_id")

    assert ensure_request_log_indexes(_base_url(), scratch_schema, connect=_connect_with_a_full_disk) is True
    assert _index_validity(scratch_schema).get(CALL_ID_INDEX.name) is True


@requires_db
def test_repair_rebuilds_an_invalid_partition_index_already_attached_to_its_parent(scratch_schema: str) -> None:
    partition: Final = "LiteLLM_SpendLogs_earlier"
    child_index: Final = CALL_ID_INDEX.partition_index_name(partition)
    parent: Final = f'"{scratch_schema}"."LiteLLM_SpendLogs"'
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE {parent} ({SPEND_LOGS_COLUMNS}) PARTITION BY RANGE ("startTime")')
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."{partition}" PARTITION OF {parent} '
            "FOR VALUES FROM (MINVALUE) TO ('2027-01-01')"
        )
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs_later" PARTITION OF {parent} '
            "FOR VALUES FROM ('2027-01-01') TO (MAXVALUE)"
        )
        conn.execute(f'CREATE INDEX "{CALL_ID_INDEX.name}" ON ONLY {parent} {CALL_ID_INDEX.definition}')
    _leave_invalid_index(scratch_schema, partition, child_index, "litellm_call_id")
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(
            f'ALTER INDEX "{scratch_schema}"."{CALL_ID_INDEX.name}" ATTACH PARTITION "{scratch_schema}"."{child_index}"'
        )

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema)[child_index] is True

    assert ProxyExtrasDBManager.build_request_log_indexes() is True
    assert _index_validity(scratch_schema)[CALL_ID_INDEX.name] is True


@requires_db
def test_repair_leaves_a_size_capped_index_to_the_operator_on_the_legacy_spend_logs_table(
    scratch_schema: str,
) -> None:
    legacy: Final = "LiteLLM_SpendLogs_legacy"
    capped: Final = SIZE_CAPPED_INDEX.partition_index_name(legacy)
    call_id: Final = CALL_ID_INDEX.partition_index_name(legacy)
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS}) PARTITION BY RANGE ("startTime")'
        )
        conn.execute(f'CREATE TABLE "{scratch_schema}"."{legacy}" ({SPEND_LOGS_COLUMNS})')
    _interrupt_concurrent_build(
        scratch_schema,
        legacy,
        f'CREATE INDEX CONCURRENTLY "{capped}" ON "{scratch_schema}"."{legacy}" {SIZE_CAPPED_INDEX.definition}',
    )
    _leave_invalid_index(scratch_schema, legacy, call_id, "litellm_call_id")

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {capped: False, call_id: True}


@requires_db
def test_repair_rebuilds_an_invalid_index_named_like_a_request_log_index_on_another_table(
    scratch_schema: str,
) -> None:
    legacy: Final = "LiteLLM_SpendLogs_legacy"
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS}) PARTITION BY RANGE ("startTime")'
        )
        conn.execute(f'CREATE TABLE "{scratch_schema}"."{legacy}" ({SPEND_LOGS_COLUMNS})')
    _leave_invalid_index(scratch_schema, legacy, CALL_ID_INDEX.name, "litellm_call_id")

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {CALL_ID_INDEX.name: True}


@requires_db
def test_repair_rebuilds_an_invalid_index_on_an_inheritance_child_named_like_a_partition_copy(
    scratch_schema: str,
) -> None:
    child: Final = "LiteLLM_SpendLogs_inherited"
    child_index: Final = CALL_ID_INDEX.partition_index_name(child)
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."LiteLLM_SpendLogs" ({SPEND_LOGS_COLUMNS})')
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."{child}" () INHERITS ("{scratch_schema}"."LiteLLM_SpendLogs")'
        )
    _leave_invalid_index(scratch_schema, child, child_index, "litellm_call_id")

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {child_index: True}


@requires_db
def test_repair_drops_leftovers_of_interrupted_rebuilds(scratch_schema: str) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    _leave_invalid_reindex_leftover(scratch_schema, HEALTH_TABLE, HEALTH_INDEX)
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, f"{HEALTH_TABLE}_model_id_idx_ccold", '"model_id"')
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, f"{HEALTH_TABLE}_model_id_idx_ccnew1", '"model_id"')
    before: Final = _index_validity(scratch_schema)
    assert len(before) == 4
    assert set(before.values()) == {False}

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True}


@requires_db
def test_repair_is_a_no_op_when_every_index_is_valid(scratch_schema: str) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE INDEX "{HEALTH_INDEX}" ON "{scratch_schema}"."{HEALTH_TABLE}" ({HEALTH_INDEX_COLUMNS})')

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True}


class _PooledServerConnection(psycopg.Connection[tuple[str, str, str]]):
    """A server session that outlives its client, as behind a transaction pooler."""

    def close(self) -> None:
        pass


def _timeout_settings(conn: psycopg.Connection[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    return conn.execute("SELECT name, setting, source FROM pg_settings WHERE name LIKE '%\\_timeout'").fetchall()


@requires_db
@pytest.mark.parametrize("invalid_index", [False, True])
def test_repair_leaves_no_session_timeouts_on_a_pooled_server_connection(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch, invalid_index: bool
) -> None:
    if invalid_index:
        _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    with psycopg.connect(_base_url(), autocommit=True) as fresh:
        defaults: Final = _timeout_settings(fresh)
    pooled: Final[list[psycopg.Connection[tuple[str, str, str]]]] = []  # mutable-ok: collects what the repair opens

    def connect(conninfo: str, **kwargs: object) -> psycopg.Connection[tuple[str, str, str]]:
        pooled.append(_PooledServerConnection.connect(conninfo, **kwargs))
        return pooled[-1]

    monkeypatch.setattr(psycopg, "connect", connect)

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert len(pooled) == 1
    try:
        left: Final = _timeout_settings(pooled[0])
    finally:
        psycopg.Connection.close(pooled[0])
    assert left == defaults


@requires_db
def test_repair_releases_the_repair_lock_on_a_pooled_server_connection(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    pooled: Final[list[psycopg.Connection[tuple[str, str, str]]]] = []  # mutable-ok: collects what the repair opens

    def connect(conninfo: str, **kwargs: object) -> psycopg.Connection[tuple[str, str, str]]:
        pooled.append(_PooledServerConnection.connect(conninfo, **kwargs))
        return pooled[-1]

    monkeypatch.setattr(psycopg, "connect", connect)

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert len(pooled) == 1
    try:
        held: Final = (
            pooled[0]
            .execute("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid()")
            .fetchone()
        )
    finally:
        psycopg.Connection.close(pooled[0])
    assert held == (0,)


@requires_db
def test_repair_leaves_partitioned_parent_indexes_alone(scratch_schema: str) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE "{scratch_schema}"."{PARTITIONED_TABLE}" (id INT) PARTITION BY RANGE (id)')
        conn.execute(
            f'CREATE TABLE "{scratch_schema}"."{PARTITIONED_TABLE}_p0" '
            f'PARTITION OF "{scratch_schema}"."{PARTITIONED_TABLE}" FOR VALUES FROM (0) TO (10)'
        )
        conn.execute(f'CREATE INDEX "{PARTITIONED_INDEX}" ON ONLY "{scratch_schema}"."{PARTITIONED_TABLE}" (id)')
    assert _index_validity(scratch_schema) == {PARTITIONED_INDEX: False}

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {PARTITIONED_INDEX: False}


@requires_db
def test_repair_yields_to_the_replica_holding_the_repair_lock(scratch_schema: str) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)

    with psycopg.connect(_base_url(), autocommit=True) as other_replica:
        other_replica.execute("SELECT pg_advisory_lock(%s)", (INDEX_REPAIR_ADVISORY_LOCK_KEY,))
        assert ProxyExtrasDBManager.repair_invalid_indexes() is False
        assert _index_validity(scratch_schema) == {HEALTH_INDEX: False}

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True}


@requires_db
def test_repair_yields_to_the_migration_job_building_indexes_under_the_migration_lock(scratch_schema: str) -> None:
    """A migration job's index build holds the migration lock while its CREATE INDEX CONCURRENTLY
    is cataloged as invalid; the repair must not rebuild that in-flight index."""
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)

    with psycopg.connect(_base_url(), autocommit=True) as index_builder:
        index_builder.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        assert ProxyExtrasDBManager.repair_invalid_indexes() is False
        assert _index_validity(scratch_schema) == {HEALTH_INDEX: False}

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True}


def _hold_migration_lock_once_free(release: threading.Event) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as resolver:
        resolver.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        release.wait(timeout=60)


def _wait_until_a_session_queues_for_the_migration_lock() -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        for _ in range(200):
            queued: Final = conn.execute(
                "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                "AND classid = %s AND objid = %s",
                (MIGRATION_LOCK_KEY >> 32, MIGRATION_LOCK_KEY & 0xFFFFFFFF),
            ).fetchone()
            if queued is not None and queued[0]:
                return
            time.sleep(0.05)
    pytest.fail("no session queued for the migration lock")


@requires_db
def test_repair_releases_the_migration_lock_between_indexes_so_a_booting_resolver_gets_in(
    scratch_schema: str,
) -> None:
    """A v2 resolver on another replica waits for the migration lock; with two invalid
    indexes to rebuild it must get the lock after the first REINDEX, not after both."""
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, SECOND_HEALTH_INDEX, '"model_name"')
    release: Final = threading.Event()
    resolver: Final = threading.Thread(target=_hold_migration_lock_once_free, args=(release,))

    def repair_then_let_a_resolver_queue_for_the_lock(
        conn: "psycopg.Connection[tuple[str, str, str]]", index: _InvalidIndex
    ) -> None:
        ProxyExtrasDBManager._repair_index(conn, index)
        if not resolver.is_alive():
            resolver.start()
            _wait_until_a_session_queues_for_the_migration_lock()

    try:
        assert (
            ProxyExtrasDBManager.repair_invalid_indexes(repair=repair_then_let_a_resolver_queue_for_the_lock) is False
        )
        assert sorted(_index_validity(scratch_schema).values()) == [False, True]
    finally:
        release.set()
        resolver.join()

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True, SECOND_HEALTH_INDEX: True}


@requires_db
def test_repair_gives_up_on_a_blocked_rebuild_and_finishes_it_on_the_next_boot(scratch_schema: str) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)

    with psycopg.connect(_base_url()) as pin:
        pin.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        pin.execute(f'SELECT count(*) FROM "{scratch_schema}"."{HEALTH_TABLE}"')
        assert ProxyExtrasDBManager.repair_invalid_indexes(lock_timeout="1s") is False
        blocked: Final = _index_validity(scratch_schema)
        assert blocked[HEALTH_INDEX] is False
        assert [name for name in blocked if name.endswith("_ccnew")]

    assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True}


def _hold_snapshot(schema: str, table: str, pinned: threading.Event, seconds: float) -> None:
    with psycopg.connect(_base_url()) as pin:
        pin.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        pin.execute(f'SELECT count(*) FROM "{schema}"."{table}"')
        pinned.set()
        pin.execute("SELECT pg_sleep(%s)", (seconds,))


@requires_db
def test_repair_outlives_a_statement_timeout_passed_through_database_url_options(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    monkeypatch.setenv("DATABASE_URL", f"{_base_url()}?schema={scratch_schema}&options=-c%20statement_timeout%3D2000")
    pinned: Final = threading.Event()
    holder: Final = threading.Thread(target=_hold_snapshot, args=(scratch_schema, HEALTH_TABLE, pinned, 5.0))
    holder.start()
    pinned.wait()
    try:
        assert ProxyExtrasDBManager.repair_invalid_indexes() is True
    finally:
        holder.join()

    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True}


@requires_db
def test_repair_defaults_to_the_public_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = f"LiteLLM_ScratchTable_{uuid.uuid4().hex[:8]}"
    index: Final = f"{table}_id_idx"
    monkeypatch.setenv("DATABASE_URL", _base_url())
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'CREATE TABLE public."{table}" (id TEXT)')
    try:
        _leave_invalid_index("public", table, index, "id")
        assert _index_validity("public")[index] is False

        assert ProxyExtrasDBManager.repair_invalid_indexes() is True

        assert _index_validity("public")[index] is True
    finally:
        with psycopg.connect(_base_url(), autocommit=True) as conn:
            conn.execute(f'DROP TABLE public."{table}"')


@requires_db
def test_repair_connects_over_direct_url_but_looks_in_the_schema_database_url_names(scratch_schema: str) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DIRECT_URL", f"{_base_url()}?schema=public")
        env.setenv("DATABASE_URL", f"postgresql://u:p@127.0.0.1:9/x?schema={scratch_schema}")
        assert ProxyExtrasDBManager.repair_invalid_indexes() is True

    assert _index_validity(scratch_schema) == {HEALTH_INDEX: True}


def _invalidate_deployed_index(schema: str) -> None:
    with psycopg.connect(_base_url(), autocommit=True) as conn:
        conn.execute(f'DROP INDEX "{schema}"."{HEALTH_INDEX}"')
    _leave_invalid_index(schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)


@requires_db
@pytest.mark.timeout(300)
@pytest.mark.parametrize("use_v2_resolver", [True, False])
def test_setup_database_repairs_the_index_after_a_recovered_deploy(fresh_database: str, use_v2_resolver: bool) -> None:
    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=use_v2_resolver) is True
    _invalidate_deployed_index(fresh_database)
    assert _index_validity(fresh_database)[HEALTH_INDEX] is False

    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=use_v2_resolver) is True

    assert _index_validity(fresh_database)[HEALTH_INDEX] is True


@requires_db
@pytest.mark.timeout(300)
def test_setup_database_leaves_an_invalid_request_log_index_to_the_background_build(fresh_database: str) -> None:
    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=True) is True
    _leave_invalid_index(fresh_database, CALL_ID_INDEX.table, CALL_ID_INDEX.name, CALL_ID_INDEX.definition.strip("()"))

    assert ProxyExtrasDBManager.setup_database(use_migrate=True, use_v2_resolver=True) is True
    assert _index_validity(fresh_database)[CALL_ID_INDEX.name] is False

    assert ProxyExtrasDBManager.build_request_log_indexes() is True
    assert _index_validity(fresh_database)[CALL_ID_INDEX.name] is True
