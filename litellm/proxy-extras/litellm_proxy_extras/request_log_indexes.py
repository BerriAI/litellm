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
from typing import TYPE_CHECKING, Final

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
    """One index the migration job owns: the table, the exact Prisma index name and the
    column list as it would be written after `ON <table>`."""

    table: str
    name: str
    definition: str

    @property
    def columns(self) -> tuple[str, ...]:
        keys: Final = re.split(r"\s+WHERE\s+", self.definition, maxsplit=1, flags=re.IGNORECASE)[0]
        return tuple(re.findall(r'"([^"]+)"', keys))

    @property
    def predicate(self) -> str | None:
        parts: Final = re.split(r"\s+WHERE\s+", self.definition, maxsplit=1, flags=re.IGNORECASE)
        return parts[1] if len(parts) == 2 else None

    def partition_index_name(self, partition: str) -> str:
        """The child index name for one partition, built the way Postgres names the
        children of a partitioned index, and kept within the 63 byte identifier limit."""
        name: Final = f"{partition}_{self.name.removeprefix(f'{self.table}_')}"
        if len(name.encode()) <= _IDENTIFIER_MAX_BYTES:
            return name
        digest: Final = hashlib.sha256(name.encode()).hexdigest()[:_DIGEST_LENGTH]
        budget: Final = _IDENTIFIER_MAX_BYTES - _DIGEST_LENGTH - 1
        kept: Final = next(name[:length] for length in range(len(name), 0, -1) if len(name[:length].encode()) <= budget)
        return f"{kept}_{digest}"


@dataclass(frozen=True, slots=True)
class RedundantIndex:
    table: str
    name: str


REDUNDANT_INDEXES: Final = (
    RedundantIndex("LiteLLM_ManagedFileTable", "LiteLLM_ManagedFileTable_unified_file_id_idx"),
    RedundantIndex("LiteLLM_ManagedObjectTable", "LiteLLM_ManagedObjectTable_unified_object_id_idx"),
    RedundantIndex("LiteLLM_ManagedObjectTable", "LiteLLM_ManagedObjectTable_model_object_id_idx"),
    RedundantIndex("LiteLLM_ManagedVectorStoreTable", "LiteLLM_ManagedVectorStoreTable_unified_resource_id_idx"),
    RedundantIndex("LiteLLM_WorkflowRun", "LiteLLM_WorkflowRun_session_id_idx"),
    RedundantIndex("LiteLLM_DailyUserSpend", "LiteLLM_DailyUserSpend_user_id_date_idx"),
    RedundantIndex("LiteLLM_DailyUserSpend", "LiteLLM_DailyUserSpend_api_key_idx"),
    RedundantIndex("LiteLLM_DailyTeamSpend", "LiteLLM_DailyTeamSpend_team_id_date_idx"),
    RedundantIndex("LiteLLM_DailyOrganizationSpend", "LiteLLM_DailyOrganizationSpend_organization_id_date_idx"),
    RedundantIndex("LiteLLM_DailyEndUserSpend", "LiteLLM_DailyEndUserSpend_end_user_id_date_idx"),
    RedundantIndex("LiteLLM_DailyAgentSpend", "LiteLLM_DailyAgentSpend_agent_id_date_idx"),
    RedundantIndex("LiteLLM_DailyTagSpend", "LiteLLM_DailyTagSpend_tag_date_idx"),
    RedundantIndex("LiteLLM_DailyGlobalSpend", "LiteLLM_DailyGlobalSpend_date_idx"),
    RedundantIndex("LiteLLM_DailyModelUsage", "LiteLLM_DailyModelUsage_date_idx"),
    RedundantIndex("LiteLLM_DailyGatewayRequests", "LiteLLM_DailyGatewayRequests_date_idx"),
    RedundantIndex("LiteLLM_DailyGatewayFailedRequests", "LiteLLM_DailyGatewayFailedRequests_date_idx"),
    RedundantIndex("LiteLLM_DailyRequestErrors", "LiteLLM_DailyRequestErrors_date_idx"),
    RedundantIndex("LiteLLM_DailyGuardrailMetrics", "LiteLLM_DailyGuardrailMetrics_guardrail_id_idx"),
    RedundantIndex("LiteLLM_DailyPolicyMetrics", "LiteLLM_DailyPolicyMetrics_policy_id_idx"),
    RedundantIndex("LiteLLM_MCPUserEnvVars", "LiteLLM_MCPUserEnvVars_user_id_idx"),
    RedundantIndex("LiteLLM_PromptTable", "LiteLLM_PromptTable_prompt_id_idx"),
    RedundantIndex("LiteLLM_WorkflowEvent", "LiteLLM_WorkflowEvent_run_id_idx"),
    RedundantIndex("LiteLLM_WorkflowMessage", "LiteLLM_WorkflowMessage_run_id_idx"),
)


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
    RequestLogIndex(
        "LiteLLM_SpendLogDelivery", "LiteLLM_SpendLogDelivery_batch_idx", '("delivery_id") WHERE is_batch'
    ),
    RequestLogIndex(
        "LiteLLM_SpendLogDelivery",
        "LiteLLM_SpendLogDelivery_fresh_due_idx",
        '("next_attempt_at", "delivery_id") WHERE ((state = \'pending\'::"AccountingDeliveryState") AND (attempts <= 0))',
    ),
)

_IDENTIFIER_MAX_BYTES: Final = 63
_DDL_LOCK_TIMEOUT: Final = "200ms"
_DDL_LOCK_ATTEMPTS: Final = 10
_DDL_RETRY_BASE_SECONDS: Final = 0.25
_DDL_RETRY_MAX_SECONDS: Final = 8.0
_LOCK_HANDOVER_SECONDS: Final = 2.0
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
_INDEX_STATE_SQL: Final = (
    'SELECT x.indisvalid AS valid, t.relname AS "table" '
    "FROM pg_index x JOIN pg_class t ON t.oid = x.indrelid WHERE x.indexrelid = to_regclass(%s)"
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
class _EquivalentIndex:
    name: str
    valid: bool


@dataclass(frozen=True, slots=True)
class _TableKind:
    partitioned: bool


_EXISTING_REDUNDANT_INDEXES_SQL: Final = """SELECT t.relname AS "table", i.relname AS name
FROM pg_index x
JOIN pg_class i ON i.oid = x.indexrelid
JOIN pg_class t ON t.oid = x.indrelid
JOIN pg_namespace n ON n.oid = i.relnamespace
WHERE n.nspname = %s AND i.relname = ANY(%s)
"""
_REDUNDANT_INDEX_COVERAGE_SQL: Final = """SELECT t.relname AS "table",
    i.relkind = 'i' AND am.amname = 'btree'
    AND NOT old.indisunique AND NOT old.indisexclusion AND NOT old.indisreplident
    AND old.indpred IS NULL AND old.indexprs IS NULL
    AND old.indnatts = old.indnkeyatts
    AND NOT EXISTS (SELECT 1 FROM pg_inherits WHERE inhrelid = old.indexrelid)
    AND EXISTS (
        SELECT 1
        FROM pg_index covering
        JOIN pg_class ci ON ci.oid = covering.indexrelid
        JOIN pg_am ca ON ca.oid = ci.relam
        WHERE covering.indrelid = old.indrelid AND covering.indexrelid <> old.indexrelid
            AND covering.indisvalid AND covering.indisready AND covering.indislive
            AND covering.indpred IS NULL AND covering.indexprs IS NULL
            AND ca.amname = 'btree' AND covering.indnkeyatts >= old.indnkeyatts
            AND NOT EXISTS (
                SELECT 1 FROM generate_series(0, old.indnkeyatts - 1) AS key(position)
                WHERE covering.indkey[key.position] IS DISTINCT FROM old.indkey[key.position]
                    OR covering.indclass[key.position] IS DISTINCT FROM old.indclass[key.position]
                    OR covering.indcollation[key.position] IS DISTINCT FROM old.indcollation[key.position]
                    OR covering.indoption[key.position] IS DISTINCT FROM old.indoption[key.position]
            )
    ) AS covered
FROM pg_index old
JOIN pg_class i ON i.oid = old.indexrelid
JOIN pg_class t ON t.oid = old.indrelid
JOIN pg_namespace n ON n.oid = i.relnamespace
JOIN pg_am am ON am.oid = i.relam
WHERE n.nspname = %s AND i.relname = %s
"""


@dataclass(frozen=True, slots=True)
class _RedundantIndexCoverage:
    table: str
    covered: bool


def filter_request_log_index_diff(
    diff_sql: str,
    indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES,
    redundant_indexes: tuple[RedundantIndex, ...] = REDUNDANT_INDEXES,
) -> str:
    """Leave builder-owned index creation and cleanup out of the Prisma drift script."""
    names: Final = frozenset(index.name for index in indexes)
    partial_names: Final = frozenset(index.name for index in indexes if index.predicate is not None)
    redundant_names: Final = frozenset(index.name for index in redundant_indexes)
    statements: Final = diff_sql.split(";")
    kept: Final = tuple(
        statement
        for statement in statements
        if not _changes_owned_index(statement, names, partial_names, redundant_names)
    )
    return ";".join(kept) if any(part.strip() for part in kept) else ""


def _changes_owned_index(
    statement: str, names: frozenset[str], partial_names: frozenset[str], redundant_names: frozenset[str]
) -> bool:
    sql: Final = _without_comments(statement)
    create: Final = _CREATE_INDEX_STATEMENT.match(sql)
    drop: Final = _DROP_INDEX_STATEMENT.match(sql)
    return (create is not None and create["index"] in names) or (
        drop is not None and drop["index"] in partial_names | redundant_names
    )


def _without_comments(statement: str) -> str:
    return "\n".join(line for line in statement.splitlines() if not line.lstrip().startswith("--"))


def _connect(database_url: str) -> "psycopg.Connection[tuple[object, ...]]":
    import psycopg

    return psycopg.connect(database_url, connect_timeout=10, autocommit=True, client_encoding="utf8")


def drop_redundant_indexes(
    database_url: str,
    schema: str = "public",
    indexes: tuple[RedundantIndex, ...] = REDUNDANT_INDEXES,
    connect: "Callable[[str], psycopg.Connection[tuple[object, ...]]]" = _connect,
) -> bool:
    """Drop known redundant indexes concurrently only when a valid covering index remains. Never raises."""
    try:
        import psycopg
        from psycopg.rows import class_row
    except ImportError as exc:
        logger.warning(
            "psycopg could not be imported (%s), skipping redundant-index cleanup. %s",
            exc,
            PSYCOPG_UNAVAILABLE_HINT,
        )
        return True

    try:
        with connect(database_url) as connection:
            with connection.cursor(row_factory=class_row(RedundantIndex)) as cursor:
                existing: Final = frozenset(
                    found.name
                    for found in cursor.execute(
                        _EXISTING_REDUNDANT_INDEXES_SQL, (schema, [index.name for index in indexes])
                    ).fetchall()
                )
            if not existing:
                return True
            connection.execute("SET statement_timeout = 0")
            results: Final = tuple(
                _drop_redundant_index(connection, schema, index) for index in indexes if index.name in existing
            )
            return all(results)
    except psycopg.Error as exc:
        logger.warning("Could not clean up redundant indexes, leaving them for the next index build: %s", exc)
        return False


def _drop_redundant_index(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, index: RedundantIndex
) -> bool:
    import psycopg
    from psycopg import sql
    from psycopg.rows import class_row

    try:
        with held_migration_lock(connection) as held:
            if not held:
                logger.warning("Could not acquire the migration lock to clean up redundant index %s", index.name)
                return False
            with connection.cursor(row_factory=class_row(_RedundantIndexCoverage)) as cursor:
                coverage: Final = cursor.execute(_REDUNDANT_INDEX_COVERAGE_SQL, (schema, index.name)).fetchone()
            if coverage is None:
                return True
            if coverage.table != index.table or not coverage.covered:
                logger.warning(
                    "Preserving redundant index %s on %s because no safe valid covering index was found",
                    index.name,
                    index.table,
                )
                return False
            connection.execute(
                sql.SQL("DROP INDEX CONCURRENTLY IF EXISTS {}").format(sql.Identifier(schema, index.name))
            )
            return True
    except psycopg.Error as exc:
        logger.warning("Could not drop redundant index %s, leaving it for the next index build: %s", index.name, exc)
        return False


def ensure_request_log_indexes(
    database_url: str,
    schema: str,
    indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES,
    connect: "Callable[[str], psycopg.Connection[tuple[object, ...]]]" = _connect,
) -> bool:
    """Build every listed index that is missing or invalid. Each build step runs under
    the migration coordinator lock, held per statement so a resolver booting on another
    replica gets in between partitions rather than waiting for the whole table. Any
    failure is logged and left for the next index build; the result says whether
    every index ended up valid. True without building when psycopg cannot be imported,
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
            results: Final = tuple(_ensure_index(connection, schema, index) for index in indexes)
    except psycopg.Error as exc:
        logger.warning("Could not build the request-log indexes, leaving them for the next index build: %s", exc)
        return False
    if not all(results):
        logger.warning("Some request-log indexes are not in place yet, leaving them for the next index build")
        return False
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


def _ensure_index(connection: "psycopg.Connection[tuple[object, ...]]", schema: str, index: RequestLogIndex) -> bool:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_TableKind)) as cursor:
        table: Final = cursor.execute(_TABLE_KIND_SQL, (_regclass_name(connection, schema, index.table),)).fetchone()
    if table is None:
        logger.info("Table %s does not exist yet, skipping index %s", index.table, index.name)
        return True
    if table.partitioned:
        return build_index_on_partitioned_table(connection, schema, index)
    return _build_leaf_index(connection, schema, index.table, index.name, index)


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
    opclass or collation, and not attached under a partitioned index. Valid ones first."""
    from psycopg.rows import class_row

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
    leaves it. An invalid index left by an interrupted build is dropped and rebuilt; a
    valid index of the same definition under another name is renamed rather than
    duplicated; an index of that name on another table is a collision this code will
    not touch."""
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
    if current is None or not current.valid or current.table != table:
        if not _under_migration_lock(connection, build):
            return False
        time.sleep(_LOCK_HANDOVER_SECONDS)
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
