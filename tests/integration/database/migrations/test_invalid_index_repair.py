import itertools
import os
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Final

import pytest
from litellm_proxy_extras.migration_lock import MIGRATION_LOCK_KEY
from litellm_proxy_extras.utils import INDEX_REPAIR_ADVISORY_LOCK_KEY, ProxyExtrasDBManager, _InvalidIndex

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


def _interrupt_concurrent_build(schema: str, table: str, statement: str) -> None:
    """Abort a CONCURRENTLY build while it waits on an older snapshot, the same
    spot the deadlock loser dies at, so it leaves its index INVALID."""
    with psycopg.connect(_base_url()) as pin:
        pin.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        pin.execute(f'SELECT count(*) FROM "{schema}"."{table}"')
        with psycopg.connect(_base_url(), autocommit=True) as builder:
            builder.execute("SET statement_timeout = '1s'")
            with pytest.raises(psycopg.errors.QueryCanceled):
                builder.execute(statement)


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


class _TransactionPool:
    """Two server sessions behind one client connection that take turns on every statement, as a busy transaction
    pooler hands them out."""

    def __init__(self, first: _PooledServerConnection, second: _PooledServerConnection) -> None:
        self._sessions: Final = (first, second)
        self._turns: Final = itertools.count()

    def _next(self) -> _PooledServerConnection:
        return self._sessions[next(self._turns) % 2]

    def execute(self, *args: object, **kwargs: object) -> object:
        return self._next().execute(*args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]  # forwards whatever the repair passes

    def cursor(self, *args: object, **kwargs: object) -> object:
        return self._next().cursor(*args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]  # forwards whatever the repair passes

    def __getattr__(self, name: str) -> object:
        return getattr(self._sessions[0], name)

    def __enter__(self) -> "_TransactionPool":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _session_limits(conn: psycopg.Connection[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    return conn.execute(
        "SELECT name, setting FROM pg_settings WHERE name IN ('idle_session_timeout', 'transaction_timeout') ORDER BY name"
    ).fetchall()


@requires_db
def test_repair_through_a_declared_transaction_pooler_leaves_other_timeouts_alone(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    first: Final = _PooledServerConnection.connect(_base_url(), autocommit=True)
    second: Final = _PooledServerConnection.connect(_base_url(), autocommit=True)
    for session in (first, second):
        session.execute("SET idle_session_timeout = '10min'")
        if session.info.server_version >= 170000:
            session.execute("SET transaction_timeout = '5min'")
    monkeypatch.setenv("DATABASE_URL", f"{_base_url()}?schema={scratch_schema}&pgbouncer=true")
    try:
        before: Final = (_session_limits(first), _session_limits(second))
        with monkeypatch.context() as patched:
            patched.setattr(psycopg, "connect", lambda *args, **kwargs: _TransactionPool(first, second))
            ProxyExtrasDBManager.repair_invalid_indexes()
        after: Final = (_session_limits(first), _session_limits(second))
    finally:
        psycopg.Connection.close(first)
        psycopg.Connection.close(second)

    assert after == before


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
@pytest.mark.parametrize(
    ("setting", "first_server_version"), [("statement_timeout", 0), ("transaction_timeout", 170000)]
)
def test_repair_outlives_a_timeout_passed_through_database_url_options(
    scratch_schema: str, monkeypatch: pytest.MonkeyPatch, setting: str, first_server_version: int
) -> None:
    with psycopg.connect(_base_url()) as conn:
        if conn.info.server_version < first_server_version:
            pytest.skip(f"{setting} needs server version {first_server_version} or later")
    _leave_invalid_index(scratch_schema, HEALTH_TABLE, HEALTH_INDEX, HEALTH_INDEX_COLUMNS)
    monkeypatch.setenv("DATABASE_URL", f"{_base_url()}?schema={scratch_schema}&options=-c%20{setting}%3D2000")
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
