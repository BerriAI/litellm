"""The request-log indexes built after `prisma migrate deploy` instead of by a migration:
by the migration job, or by a serving proxy that ran the migrations itself (in the
background, once it serves).

A migration cannot build them: a plain `CREATE INDEX` blocks writes to the indexed table for the
whole build, and `CREATE INDEX CONCURRENTLY` is refused on a partitioned parent
(litellm/scripts/db/partition_spend_logs.sql). `REQUEST_LOG_INDEXES` is the one list to extend;
names match what Prisma derives from the `@@index` declarations in schema.prisma, so an
index a database already has is recognized and never rebuilt.
"""

import hashlib
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import chain, product
from typing import TYPE_CHECKING, Final, Literal

from litellm_proxy_extras._logging import logger
from litellm_proxy_extras.migration_data_checks import (
    checks_for_index,
    find_blockers,
    migration_data_check_timeout_seconds,
    report,
)
from litellm_proxy_extras.migration_lock import PSYCOPG_UNAVAILABLE_HINT, held_migration_lock

if TYPE_CHECKING:
    import psycopg
    from psycopg import sql


@dataclass(frozen=True, slots=True)
class RequestLogIndex:
    """One index the migration job owns: the table, the exact Prisma index name, the
    column list as it would be written after `ON <table>`, and the largest table the build
    takes on by itself. An index whose build has to read each row's metadata takes time in
    proportion to the table's size on disk, so above that size it is left for an operator to
    build off-peak instead of holding the migration job past its deadline."""

    table: str
    name: str
    definition: str
    max_bytes: int | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(re.findall(r'"([^"]+)"', self._keys))

    @property
    def predicate(self) -> str | None:
        parts: Final = re.split(r"\s+WHERE\s+", self.definition, maxsplit=1, flags=re.IGNORECASE)
        return parts[1] if len(parts) == 2 else None

    @property
    def keyed_on_expression(self) -> bool:
        return re.sub(r'"[^"]+"|[\s(),]', "", self._keys) != ""

    @property
    def _keys(self) -> str:
        return re.split(r"\s+WHERE\s+", self.definition, maxsplit=1, flags=re.IGNORECASE)[0]

    def partition_index_name(self, partition: str) -> str:
        """The child index name this job builds on one partition, kept within the 63 byte
        identifier limit. Postgres names the children it creates for a new partition after
        their columns instead, so a partition's child is found by attachment, never by name."""
        name: Final = f"{partition}_{self.name.removeprefix(f'{self.table}_')}"
        if len(name.encode()) <= _IDENTIFIER_MAX_BYTES:
            return name
        digest: Final = hashlib.sha256(name.encode()).hexdigest()[:_DIGEST_LENGTH]
        budget: Final = _IDENTIFIER_MAX_BYTES - _DIGEST_LENGTH - 1
        kept: Final = next(name[:length] for length in range(len(name), 0, -1) if len(name[:length].encode()) <= budget)
        return f"{kept}_{digest}"


END_USER_RESTRICTED_PREDICATE: Final = (
    "(blocked OR (budget_id IS NOT NULL) OR (allowed_model_region IS NOT NULL) "
    "OR (default_model IS NOT NULL) OR (object_permission_id IS NOT NULL) OR (models <> '{}'::text[]))"
)

REQUEST_LOG_INDEXES: Final = (
    RequestLogIndex("LiteLLM_SpendLogs", "LiteLLM_SpendLogs_api_key_startTime_idx", '("api_key", "startTime")'),
    RequestLogIndex("LiteLLM_SpendLogs", "LiteLLM_SpendLogs_litellm_call_id_idx", '("litellm_call_id")'),
    RequestLogIndex("LiteLLM_DailyUserSpend", "LiteLLM_DailyUserSpend_api_key_date_idx", '("api_key", "date")'),
    RequestLogIndex(
        "LiteLLM_EndUserTable",
        "LiteLLM_EndUserTable_restricted_idx",
        '("user_id") WHERE ' + END_USER_RESTRICTED_PREDICATE,
    ),
    RequestLogIndex("LiteLLM_SpendLogs", "LiteLLM_SpendLogs_session_id_idx", '("session_id")'),
    RequestLogIndex("LiteLLM_SpendLogs", "LiteLLM_SpendLogs_startTime_request_id_idx", '("startTime", "request_id")'),
    RequestLogIndex(
        "LiteLLM_SpendLogToolIndex",
        "LiteLLM_SpendLogToolIndex_tool_name_start_time_idx",
        '("tool_name", "start_time")',
    ),
    RequestLogIndex("LiteLLM_SpendLogToolIndex", "LiteLLM_SpendLogToolIndex_start_time_idx", '("start_time")'),
    RequestLogIndex(
        "LiteLLM_SpendLogDelivery",
        "LiteLLM_SpendLogDelivery_retry_due_idx",
        '("next_attempt_at", "delivery_id") WHERE ((state = \'pending\'::"AccountingDeliveryState") AND (attempts > 0))',
    ),
    RequestLogIndex("LiteLLM_SpendLogDelivery", "LiteLLM_SpendLogDelivery_batch_idx", '("delivery_id") WHERE is_batch'),
    RequestLogIndex(
        "LiteLLM_SpendLogDelivery",
        "LiteLLM_SpendLogDelivery_fresh_due_idx",
        '("next_attempt_at", "delivery_id") WHERE ((state = \'pending\'::"AccountingDeliveryState") AND (attempts <= 0))',
    ),
    RequestLogIndex(
        "LiteLLM_SpendLogs",
        "LiteLLM_SpendLogs_error_code_startTime_idx",
        "((left(metadata->'error_information'->>'error_code', 128)), \"startTime\") "
        "WHERE (metadata->'error_information'->>'error_code') IS NOT NULL",
        max_bytes=4 * 1024**3,
    ),
)

_IDENTIFIER_MAX_BYTES: Final = 63
_DDL_LOCK_TIMEOUT: Final = "200ms"
_DDL_LOCK_ATTEMPTS: Final = 10
_DDL_RETRY_BASE_SECONDS: Final = 0.25
_DDL_RETRY_MAX_SECONDS: Final = 8.0
_LOCK_HANDOVER_SECONDS: Final = 2.0
_FIRST_SERVER_VERSION_WITH_CONCURRENT_REINDEX: Final = 120000
REBUILD_LEFTOVER_SUFFIX: Final = re.compile(r"_cc(?:new|old)\d*$")
_DIGEST_LENGTH: Final = 8
_CREATE_INDEX_STATEMENT: Final = re.compile(
    r'^\s*CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"(?P<index>[^"]+)"\s+ON\b',
    re.IGNORECASE,
)
_DROP_INDEX_STATEMENT: Final = re.compile(
    r'^\s*DROP\s+INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+EXISTS\s+)?(?:"[^"]+"\.)?"(?P<index>[^"]+)"\s*(?:CASCADE|RESTRICT)?\s*$',
    re.IGNORECASE,
)
_TABLE_KIND_SQL: Final = "SELECT c.relkind = 'p' AS partitioned FROM pg_class c WHERE c.oid = to_regclass(%s)"
_TABLE_BYTES_SQL: Final = (
    "WITH RECURSIVE tree(oid) AS (SELECT to_regclass(%(table)s)::oid "
    "UNION ALL SELECT i.inhrelid FROM pg_inherits i JOIN tree ON i.inhparent = tree.oid) "
    "SELECT COALESCE(SUM(pg_table_size(c.oid)), 0)::bigint AS total "
    "FROM tree JOIN pg_class c ON c.oid = tree.oid WHERE c.relkind = 'r'"
)
_CHILDREN_WITHOUT_THE_INDEX_SQL: Final = (
    "SELECT child.relname AS name, n.nspname AS schema, child.relkind = 'p' AS partitioned "
    "FROM pg_inherits i JOIN pg_class child ON child.oid = i.inhrelid "
    "JOIN pg_namespace n ON n.oid = child.relnamespace "
    "WHERE i.inhparent = to_regclass(%s) AND NOT EXISTS ("
    "SELECT 1 FROM pg_inherits attached JOIN pg_index x ON x.indexrelid = attached.inhrelid "
    "WHERE attached.inhparent = to_regclass(%s) AND x.indrelid = child.oid) "
    "ORDER BY child.relname"
)
_EQUIVALENT_INDEXES_SQL: Final = (
    "SELECT i.relname AS name, x.indisvalid AS valid "
    "FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am am ON am.oid = i.relam "
    "WHERE x.indrelid = to_regclass(%s) AND i.relname <> %s AND am.amname = 'btree' AND NOT x.indisunique "
    "AND x.indexprs IS NULL AND pg_get_expr(x.indpred, x.indrelid) IS NOT DISTINCT FROM %s "
    "AND x.indnkeyatts = x.indnatts "
    "AND NOT EXISTS (SELECT 1 FROM unnest(x.indoption::int2[]) o WHERE o <> 0) "
    "AND NOT EXISTS (SELECT 1 FROM unnest(x.indclass::oid[]) c JOIN pg_opclass oc ON oc.oid = c WHERE NOT oc.opcdefault) "
    "AND NOT EXISTS (SELECT 1 FROM unnest(x.indcollation::oid[]) WITH ORDINALITY c(coll, ord) "
    "JOIN unnest(x.indkey::int2[]) WITH ORDINALITY k(attnum, ord) ON k.ord = c.ord "
    "JOIN pg_attribute a ON a.attrelid = x.indrelid AND a.attnum = k.attnum "
    "WHERE c.coll <> 0 AND c.coll <> a.attcollation) "
    "AND (SELECT array_agg(a.attname::text ORDER BY k.ord) FROM unnest(x.indkey::int2[]) WITH ORDINALITY k(attnum, ord) "
    "JOIN pg_attribute a ON a.attrelid = x.indrelid AND a.attnum = k.attnum) = %s::text[] "
    "AND NOT EXISTS (SELECT 1 FROM pg_inherits WHERE inhrelid = x.indexrelid) "
    "ORDER BY x.indisvalid DESC, i.relname"
)
_INVALID_INDEXES_ON_TABLE_SQL: Final = (
    "SELECT i.relname AS name FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid "
    "WHERE x.indrelid = to_regclass(%s) AND NOT x.indisvalid"
)
_INDEX_STATE_SQL: Final = (
    'SELECT x.indisvalid AS valid, t.relname AS "table" '
    "FROM pg_index x JOIN pg_class t ON t.oid = x.indrelid WHERE x.indexrelid = to_regclass(%s)"
)
_TABLE_TREES_SQL: Final = (
    "WITH RECURSIVE tree AS ("
    "SELECT c.oid, c.relname AS root FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
    "WHERE n.nspname = %s AND c.relname = ANY(%s) "
    "UNION ALL SELECT h.inhrelid, tree.root FROM tree JOIN pg_inherits h ON h.inhparent = tree.oid "
    "JOIN pg_class k ON k.oid = h.inhrelid WHERE k.relispartition"
    ") SELECT tree.root, c.relname AS name FROM tree JOIN pg_class c ON c.oid = tree.oid"
)


@dataclass(frozen=True, slots=True)
class _Relation:
    name: str
    schema: str
    partitioned: bool


@dataclass(frozen=True, slots=True)
class _IndexState:
    valid: bool
    table: str


@dataclass(frozen=True, slots=True)
class _IndexName:
    name: str


@dataclass(frozen=True, slots=True)
class _EquivalentIndex:
    name: str
    valid: bool


@dataclass(frozen=True, slots=True)
class _TableKind:
    partitioned: bool


@dataclass(frozen=True, slots=True)
class _TreeTable:
    root: str
    name: str


@dataclass(frozen=True, slots=True)
class _TableBytes:
    total: int


_IndexOutcome = Literal["in_place", "left_for_operator", "not_in_place"]
_InPlaceRebuild = Literal["rebuilt", "drop_and_rebuild", "left_for_the_next_build"]


def filter_request_log_index_diff(diff_sql: str, indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES) -> str:
    """Remove creates of builder-owned indexes and drops of partial indexes Prisma cannot declare."""
    names: Final = frozenset(index.name for index in indexes)
    partial_names: Final = frozenset(index.name for index in indexes if index.predicate is not None)
    statements: Final = diff_sql.split(";")
    kept: Final = tuple(
        statement for statement in statements if not _changes_owned_index(statement, names, partial_names)
    )
    return ";".join(kept) if any(part.strip() for part in kept) else ""


def _changes_owned_index(statement: str, names: frozenset[str], partial_names: frozenset[str]) -> bool:
    sql: Final = _without_comments(statement)
    create: Final = _CREATE_INDEX_STATEMENT.match(sql)
    drop: Final = _DROP_INDEX_STATEMENT.match(sql)
    return (create is not None and create["index"] in names) or (drop is not None and drop["index"] in partial_names)


def _without_comments(statement: str) -> str:
    return "\n".join(line for line in statement.splitlines() if not line.lstrip().startswith("--"))


def request_log_index_locations(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES,
) -> frozenset[tuple[str, str]]:
    """Every (table, index name) pair `ensure_request_log_indexes` owns in `schema`: each listed
    index on its own table and its copy on every partition of that table, at any depth."""
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_TreeTable)) as cursor:
        tables: Final = cursor.execute(
            _TABLE_TREES_SQL, (schema, sorted({index.table for index in indexes}))
        ).fetchall()
    return frozenset((index.table, index.name) for index in indexes) | frozenset(
        (table.name, index.partition_index_name(table.name))
        for index, table in product(indexes, tables)
        if index.table == table.root
    )


def _connect(database_url: str) -> "psycopg.Connection[tuple[object, ...]]":
    import psycopg

    return psycopg.connect(database_url, connect_timeout=10, autocommit=True, client_encoding="utf8")


def ensure_request_log_indexes(
    database_url: str,
    schema: str,
    indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES,
    connect: "Callable[[str], psycopg.Connection[tuple[object, ...]]]" = _connect,
) -> bool:
    """Build every listed index that is missing or invalid. Each build step runs under
    the migration coordinator lock, held per statement so a resolver booting on another
    replica gets in between partitions rather than waiting for the whole table. Any
    failure is logged and left for the next index build, and an index on a table over its
    `max_bytes` is logged and left for an operator; the result says whether every
    other index ended up valid. True without building when psycopg cannot be imported,
    since it is an optional dependency and no rerun on this node can change that. Never raises."""
    try:
        import psycopg
        from psycopg import sql
    except ImportError as exc:
        logger.warning(
            "psycopg could not be imported (%s), skipping the request-log index build. %s",
            exc,
            PSYCOPG_UNAVAILABLE_HINT,
        )
        return True

    try:
        with connect(database_url) as connection:
            connection.execute("SET statement_timeout = 0")
            connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            outcomes: Final = tuple(_ensure_index(connection, schema, index) for index in indexes)
    except psycopg.Error as exc:
        logger.warning("Could not build the request-log indexes, leaving them for the next index build: %s", exc)
        return False
    if "not_in_place" in outcomes:
        logger.warning("Some request-log indexes are not in place yet, leaving them for the next index build")
        return False
    left_for_operator: Final = tuple(
        index.name for index, outcome in zip(indexes, outcomes) if outcome == "left_for_operator"
    )
    if left_for_operator:
        logger.warning(
            "Request-log indexes are in place except %s, left for an operator to build", ", ".join(left_for_operator)
        )
        return True
    logger.info("Request-log indexes are all in place")
    return True


def _under_migration_lock(connection: "psycopg.Connection[tuple[object, ...]]", step: Callable[[], bool]) -> bool:
    with held_migration_lock(connection) as held:
        if not held:
            logger.info(
                "Another process holds the migration lock, leaving the request-log indexes to the next index build"
            )
            return False
        return step()


def _with_bounded_lock(
    connection: "psycopg.Connection[tuple[object, ...]]", step: Callable[[], bool], what: str
) -> bool:
    """Run `step` under the migration lock with a short lock_timeout, so a DDL statement that has to wait for open
    transactions holds new writes back for at most that long; retry with capped exponential backoff, holding the
    migration lock per attempt only and releasing it while sleeping. False when another process holds the migration
    lock or every attempt timed out."""
    import psycopg
    from psycopg import sql

    for attempt in range(_DDL_LOCK_ATTEMPTS):
        if attempt:
            time.sleep(min(_DDL_RETRY_MAX_SECONDS, _DDL_RETRY_BASE_SECONDS * 2.0**attempt) * random.uniform(0.5, 1.0))
        connection.execute(sql.SQL("SET lock_timeout = {}").format(sql.Literal(_DDL_LOCK_TIMEOUT)))
        try:
            return _under_migration_lock(connection, step)
        except psycopg.errors.LockNotAvailable:
            logger.info("Waiting for open transactions before %s", what)
        finally:
            connection.execute("SET lock_timeout = 0")
    logger.warning(
        "Could not get the lock for %s without holding writes back, leaving it for the next index build", what
    )
    return False


def _ensure_index(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, index: RequestLogIndex
) -> _IndexOutcome:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_TableKind)) as cursor:
        table: Final = cursor.execute(_TABLE_KIND_SQL, (_regclass_name(connection, schema, index.table),)).fetchone()
    if table is None:
        logger.info("Table %s does not exist yet, skipping index %s", index.table, index.name)
        return "in_place"
    if _too_large_to_build(connection, schema, index, partitioned=table.partitioned):
        return "left_for_operator"
    built: Final = (
        build_index_on_partitioned_table(connection, schema, index)
        if table.partitioned
        else _build_leaf_index(connection, schema, index.table, index.name, index)
    )
    return "in_place" if built else "not_in_place"


def _too_large_to_build(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, index: RequestLogIndex, partitioned: bool
) -> bool:
    if index.max_bytes is None:
        return False
    existing: Final = _index_state(connection, schema, index.name)
    if existing is not None and existing.valid:
        return False
    size: Final = _bytes_left_to_read(connection, schema, index, parent_exists=partitioned and existing is not None)
    if size <= index.max_bytes:
        return False
    logger.warning(
        "Not building index %s on %s: what it still has to read takes %s on disk, more than the %s it builds by "
        "itself. Build it off-peak by running each of these statements on its own, for example with psql -f, and the "
        "next index build finds it in place:\n%s",
        index.name,
        index.table,
        _gib(size),
        _gib(index.max_bytes),
        "".join(
            f"{statement};\n"
            for statement in _operator_build_statements(connection, schema, index, index.table, index.name, partitioned)
        ),
    )
    return True


def _bytes_left_to_read(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, index: RequestLogIndex, parent_exists: bool
) -> int:
    """Once a partitioned table's parent index exists, only the partitions still missing a finished copy are left to
    read, so a partition added after an operator's build is finished by the next run instead of logged again, and a
    finished copy that was never attached only costs its ATTACH."""
    if not parent_exists:
        return _table_bytes(connection, schema, index.table)
    return sum(
        _table_bytes(connection, child.schema, child.name)
        for child in _children_without_the_index(connection, schema, index.table, index.name)
        if not _has_finished_copy(connection, child, index)
    )


def _has_finished_copy(
    connection: "psycopg.Connection[tuple[object, ...]]", child: _Relation, index: RequestLogIndex
) -> bool:
    existing: Final = _index_state(connection, child.schema, index.partition_index_name(child.name))
    return existing is not None and existing.valid and existing.table == child.name


def _gib(size: int) -> str:
    return f"{size / 1024**3:.1f} GiB"


def _table_bytes(connection: "psycopg.Connection[tuple[object, ...]]", schema: str, table: str) -> int:
    """The table's size on disk across its partitions, TOAST and dead rows included: an upper bound on what a build
    reads, known without ANALYZE, where a row count misses how large each row's metadata is."""
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_TableBytes)) as cursor:
        size: Final = cursor.execute(_TABLE_BYTES_SQL, {"table": _regclass_name(connection, schema, table)}).fetchone()
    return size.total if size is not None else 0


def _operator_build_statements(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    index: RequestLogIndex,
    table: str,
    name: str,
    partitioned: bool,
) -> tuple[str, ...]:
    """What an operator runs by hand to finish the build from where it stands: the steps this job takes, so no
    statement holds spend-log writes back for the length of a build. A partitioned table gets the metadata-only
    parent index, then each partition still missing its child gets a CONCURRENTLY build and an ATTACH PARTITION that
    refuses a child whose build failed, since psql -f goes on past an error and an attached invalid child would leave
    the parent invalid with nothing left for the next run to build. An invalid index an interrupted build left gets
    REINDEX CONCURRENTLY, which CREATE ... IF NOT EXISTS would skip."""
    from psycopg import sql

    found: Final = _index_state(connection, schema, name)
    existing: Final = found if found is not None and found.table == table else None
    if existing is not None and existing.valid:
        return ()
    if not partitioned and existing is not None:
        return (sql.SQL("REINDEX INDEX CONCURRENTLY {}").format(sql.Identifier(schema, name)).as_string(connection),)
    if not partitioned:
        leaf: Final = sql.SQL("CREATE INDEX CONCURRENTLY IF NOT EXISTS {} ON {} ").format(
            sql.Identifier(name), sql.Identifier(schema, table)
        )
        return (_create_index_statement(connection, leaf, index.definition).decode(),)
    parent: Final = sql.SQL("CREATE INDEX IF NOT EXISTS {} ON ONLY {} ").format(
        sql.Identifier(name), sql.Identifier(schema, table)
    )
    parent_statement: Final = (
        () if existing is not None else (_create_index_statement(connection, parent, index.definition).decode(),)
    )
    children: Final = _children_without_the_index(connection, schema, table, name)
    return parent_statement + tuple(
        chain.from_iterable(_operator_child_statements(connection, schema, name, child, index) for child in children)
    )


def _operator_child_statements(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    parent_index: str,
    child: _Relation,
    index: RequestLogIndex,
) -> tuple[str, ...]:
    from psycopg import sql

    child_index: Final = index.partition_index_name(child.name)
    qualified_child: Final = sql.Identifier(child.schema, child_index).as_string(connection)
    attach: Final = sql.SQL(
        "DO $$ BEGIN IF NOT (SELECT indisvalid FROM pg_index WHERE indexrelid = {}::regclass) THEN "
        "RAISE EXCEPTION {}; END IF; ALTER INDEX {} ATTACH PARTITION {}; END $$"
    ).format(
        sql.Literal(qualified_child),
        sql.Literal(
            f"{qualified_child} did not finish building, so it was not attached. The next index build finishes it"
        ),
        sql.Identifier(schema, parent_index),
        sql.Identifier(child.schema, child_index),
    )
    built: Final = _operator_build_statements(
        connection, child.schema, index, child.name, child_index, child.partitioned
    )
    return (*built, attach.as_string(connection))


def _regclass_name(connection: "psycopg.Connection[tuple[object, ...]]", schema: str, name: str) -> str:
    from psycopg import sql

    return sql.Identifier(schema, name).as_string(connection)


def _create_index_statement(
    connection: "psycopg.Connection[tuple[object, ...]]", prefix: "sql.Composed", definition: str
) -> bytes:
    return (prefix.as_string(connection) + definition).encode()


def _index_state(connection: "psycopg.Connection[tuple[object, ...]]", schema: str, index: str) -> "_IndexState | None":
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_IndexState)) as cursor:
        return cursor.execute(_INDEX_STATE_SQL, (_regclass_name(connection, schema, index),)).fetchone()


def _equivalent_indexes(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    table: str,
    name: str,
    index: RequestLogIndex,
) -> tuple[_EquivalentIndex, ...]:
    """The indexes on `table` other than `name` with the same definition: default btree
    over the same columns in the same order and the same deparsed predicate, no expression, DESC or custom
    opclass or collation, and not attached under a partitioned index. Valid ones first. Empty for an index
    keyed on an expression, which this lookup cannot compare."""
    from psycopg.rows import class_row

    if index.keyed_on_expression:
        return ()
    with connection.cursor(row_factory=class_row(_EquivalentIndex)) as cursor:
        return tuple(
            cursor.execute(
                _EQUIVALENT_INDEXES_SQL,
                (_regclass_name(connection, schema, table), name, index.predicate, list(index.columns)),
            ).fetchall()
        )


def _adopt_equivalent_index(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    table: str,
    name: str,
    index: RequestLogIndex,
) -> bool:
    """Rename a valid index of the same definition under another name (an operator's
    hand-built copy, say) to the name this code expects, instead of building a second
    one. RENAME on an index is a catalog change that lets writes through."""
    from psycopg import sql

    equivalent: Final = next(
        (found for found in _equivalent_indexes(connection, schema, table, name, index) if found.valid), None
    )
    if equivalent is None:
        return False
    logger.info(
        "Renaming the equivalent index %s on %s to %s instead of building a second one", equivalent.name, table, name
    )
    connection.execute(
        sql.SQL("ALTER INDEX {} RENAME TO {}").format(sql.Identifier(schema, equivalent.name), sql.Identifier(name))
    )
    return True


def _report_second_copies(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    table: str,
    name: str,
    index: RequestLogIndex,
    concurrently: bool,
) -> None:
    """Log every other index of the same definition with the statement that removes it.
    Dropping is the operator's call: a second copy costs writes and disk, never results."""
    from psycopg import sql

    drop: Final = "DROP INDEX CONCURRENTLY" if concurrently else "DROP INDEX"
    for copy in _equivalent_indexes(connection, schema, table, name, index):
        logger.warning(
            "Index %s on %s is a second copy of %s and only costs writes and disk; remove it with: %s %s",
            copy.name,
            table,
            name,
            drop,
            sql.Identifier(schema, copy.name).as_string(connection),
        )


def _children_without_the_index(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, table: str, index: str
) -> tuple[_Relation, ...]:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_Relation)) as cursor:
        return tuple(
            cursor.execute(
                _CHILDREN_WITHOUT_THE_INDEX_SQL,
                (_regclass_name(connection, schema, table), _regclass_name(connection, schema, index)),
            ).fetchall()
        )


def _is_rebuild_leftover(candidate: str, name: str) -> bool:
    suffix: Final = REBUILD_LEFTOVER_SUFFIX.search(candidate)
    if suffix is None:
        return False
    room: Final = _IDENTIFIER_MAX_BYTES - len(suffix.group().encode())
    return candidate[: suffix.start()] == name.encode()[:room].decode(errors="ignore")


def _rebuild_leftovers(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, table: str, name: str
) -> tuple[str, ...]:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_IndexName)) as cursor:
        invalid: Final = cursor.execute(
            _INVALID_INDEXES_ON_TABLE_SQL, (_regclass_name(connection, schema, table),)
        ).fetchall()
    return tuple(index.name for index in invalid if _is_rebuild_leftover(index.name, name))


def _drop_index_concurrently(connection: "psycopg.Connection[tuple[object, ...]]", schema: str, index: str) -> bool:
    from psycopg import sql

    connection.execute(sql.SQL("DROP INDEX CONCURRENTLY IF EXISTS {}").format(sql.Identifier(schema, index)))
    return True


def _drop_rebuild_leftovers(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, table: str, name: str
) -> None:
    """Drop the invalid copies an interrupted REINDEX CONCURRENTLY of the index left on its
    table, named `<name>_ccnew` or `<name>_ccold` with the name cut to fit 63 bytes. Setup
    drops them too, but a proxy started with --use_prisma_db_push never runs setup. Each drop
    waits for open transactions only as long as `_with_bounded_lock` allows, so a long reader
    never holds the migration lock and an operator's running REINDEX keeps its copy; a copy
    left that way is dropped by a later index build."""
    import psycopg

    for leftover in _rebuild_leftovers(connection, schema, table, name):
        logger.info("Dropping %s, left on %s by an interrupted rebuild of %s", leftover, table, name)
        try:
            _with_bounded_lock(
                connection,
                partial(_drop_index_concurrently, connection, schema, leftover),
                f"dropping {leftover} on {table}",
            )
        except psycopg.Error as exc:
            logger.warning("Could not drop %s on %s, leaving it for the next index build: %s", leftover, table, exc)


def _lock_timeout_is_set(connection: "psycopg.Connection[tuple[object, ...]]") -> bool:
    row: Final = connection.execute("SELECT current_setting('lock_timeout') <> '0'").fetchone()
    return row is not None and row[0] is True


def _reindex_in_place(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, table: str, name: str
) -> _InPlaceRebuild:
    import psycopg
    from psycopg import sql

    if connection.info.server_version < _FIRST_SERVER_VERSION_WITH_CONCURRENT_REINDEX:
        return "drop_and_rebuild"
    if _rebuild_leftovers(connection, schema, table, name) and _lock_timeout_is_set(connection):
        logger.warning(
            "Not rebuilding the invalid index %s on %s in place while an earlier rebuild's copy is still there, since "
            "the lock timeout could stop this rebuild too and leave another copy. Leaving it for the next index build",
            name,
            table,
        )
        return "left_for_the_next_build"
    logger.info("Rebuilding the invalid index %s left by an interrupted build on %s in place", name, table)
    try:
        connection.execute(sql.SQL("REINDEX INDEX CONCURRENTLY {}").format(sql.Identifier(schema, name)))
    except (psycopg.errors.ProgramLimitExceeded, psycopg.errors.DiskFull) as exc:
        logger.warning(
            "Could not rebuild the invalid index %s on %s in place, dropping it to build it again: %s", name, table, exc
        )
        return "drop_and_rebuild"
    except psycopg.Error as exc:
        logger.warning(
            "Could not rebuild the invalid index %s on %s in place, leaving it for the next index build: %s",
            name,
            table,
            exc,
        )
        return "left_for_the_next_build"
    rebuilt: Final = _index_state(connection, schema, name)
    return "rebuilt" if rebuilt is not None and rebuilt.valid else "left_for_the_next_build"


def _build_leaf_index(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    table: str,
    name: str,
    index: RequestLogIndex,
) -> bool:
    """Build one plain table's or partition's index with CONCURRENTLY so writes keep
    flowing. The catalog is read under the migration lock, so a replica that saw an
    invalid index before the lock finds the valid one another replica just built and
    leaves it. The copies an interrupted rebuild leaves are dropped, beside a valid
    index too. An invalid index left by an interrupted build is rebuilt in place, and
    dropped and checked like a missing one only when an entry is too long to index, the
    disk cannot hold a second copy, or the server predates REINDEX CONCURRENTLY; a valid
    index of the same definition under another name is renamed rather than duplicated;
    an index of that name on another table is a collision this code will not touch."""
    from psycopg import sql

    def build() -> bool:
        existing: Final = _index_state(connection, schema, name)
        if existing is not None and existing.table != table:
            logger.warning(
                "Index %s already exists on %s rather than %s, leaving it alone", name, existing.table, table
            )
            return False
        if existing is not None and existing.valid:
            return True
        if existing is not None:
            match _reindex_in_place(connection, schema, table, name):
                case "rebuilt":
                    return True
                case "left_for_the_next_build":
                    return False
                case "drop_and_rebuild":
                    _drop_rebuild_leftovers(connection, schema, table, name)
                    logger.info("Dropping the invalid index %s left by an interrupted build on %s", name, table)
                    connection.execute(sql.SQL("DROP INDEX CONCURRENTLY {}").format(sql.Identifier(schema, name)))
        elif _adopt_equivalent_index(connection, schema, table, name, index):
            return True
        blockers: Final = find_blockers(
            connection, schema, checks_for_index(table, name, index.columns), migration_data_check_timeout_seconds()
        )
        if blockers:
            logger.warning("Not building index %s on %s. %s", name, table, report(blockers))
            return False
        logger.info("Building index %s on %s concurrently", name, table)
        prefix: Final = sql.SQL("CREATE INDEX CONCURRENTLY IF NOT EXISTS {} ON {} ").format(
            sql.Identifier(name), sql.Identifier(schema, table)
        )
        connection.execute(_create_index_statement(connection, prefix, index.definition))
        built: Final = _index_state(connection, schema, name)
        return built is not None and built.valid

    current: Final = _index_state(connection, schema, name)
    needs_build: Final = current is None or not current.valid or current.table != table
    built: Final = not needs_build or _under_migration_lock(connection, build)
    if needs_build and built:
        time.sleep(_LOCK_HANDOVER_SECONDS)
    _drop_rebuild_leftovers(connection, schema, table, name)
    if not built:
        return False
    _report_second_copies(connection, schema, table, name, index, concurrently=True)
    return True


def build_index_on_partitioned_table(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    index: RequestLogIndex,
    table: "str | None" = None,
    name: "str | None" = None,
) -> bool:
    """Build the index the way Postgres allows on a partitioned parent: a metadata-only
    parent index ON ONLY the parent, one CONCURRENTLY build per partition, and ATTACH
    PARTITION for each child. Partitions that are themselves partitioned get the same
    treatment one level down. Every step checks the catalog before acting, so an
    interrupted run resumes where it stopped and a second run finds nothing to do; a
    parent or child index of the same definition under another name is renamed and
    used rather than duplicated. The connection must be in autocommit mode. True when
    the parent index ends up valid."""

    parent_table: Final = index.table if table is None else table
    parent_index: Final = index.name if name is None else name
    existing: Final = _index_state(connection, schema, parent_index)
    if existing is not None and existing.table != parent_table:
        logger.warning(
            "Index %s already exists on %s rather than %s, leaving it alone", parent_index, existing.table, parent_table
        )
        return False
    if existing is None and not _with_bounded_lock(
        connection,
        lambda: (
            _adopt_equivalent_index(connection, schema, parent_table, parent_index, index)
            or _create_parent_index(connection, schema, parent_index, parent_table, index)
        ),
        f"creating the parent index {parent_index}",
    ):
        return False
    children: Final = _children_without_the_index(connection, schema, parent_table, parent_index)
    if not all(_attach_child_index(connection, schema, parent_index, child, index) for child in children):
        return False
    final: Final = _index_state(connection, schema, parent_index)
    if final is None or not final.valid:
        return False
    _report_second_copies(connection, schema, parent_table, parent_index, index, concurrently=False)
    return True


def _create_parent_index(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    name: str,
    table: str,
    index: RequestLogIndex,
) -> bool:
    """Create the metadata-only parent index. The caller bounds Postgres's SHARE lock wait on the parent."""
    from psycopg import sql

    prefix: Final = sql.SQL("CREATE INDEX IF NOT EXISTS {} ON ONLY {} ").format(
        sql.Identifier(name), sql.Identifier(schema, table)
    )
    statement: Final = _create_index_statement(connection, prefix, index.definition)
    connection.execute(statement)
    return True


def _attach_child_index(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    parent_index: str,
    child: _Relation,
    index: RequestLogIndex,
) -> bool:
    from psycopg import sql

    child_index: Final = index.partition_index_name(child.name)
    built: Final = (
        build_index_on_partitioned_table(connection, child.schema, index, child.name, child_index)
        if child.partitioned
        else _build_leaf_index(connection, child.schema, child.name, child_index, index)
    )
    if not built:
        return False

    def attach() -> bool:
        connection.execute(
            sql.SQL("ALTER INDEX {} ATTACH PARTITION {}").format(
                sql.Identifier(schema, parent_index), sql.Identifier(child.schema, child_index)
            )
        )
        logger.info("Attached index %s on partition %s to %s", child_index, child.name, parent_index)
        return True

    return _with_bounded_lock(connection, attach, f"attaching {child_index}")
