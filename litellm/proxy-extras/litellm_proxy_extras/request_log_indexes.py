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
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from itertools import accumulate, chain
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeVar

from litellm_proxy_extras._logging import logger
from litellm_proxy_extras.migration_data_checks import (
    MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR,
    NO_MIGRATION_DATA_CHECK_TIMEOUT,
    CouldNotVerify,
    checks_for_index,
    find_blockers,
    migration_data_check_timeout_seconds,
    report,
    set_statement_timeout,
)
from litellm_proxy_extras.migration_lock import PSYCOPG_UNAVAILABLE_HINT, held_migration_lock, no_db_push_running

if TYPE_CHECKING:
    import psycopg
    from psycopg import sql

_Outcome = TypeVar("_Outcome")


class IndexBuild(Enum):
    """How one index build ended: in place, cut off by the migration job's time limit, which a rerun would
    run into again, left for an operator on a table over its `max_bytes`, held back while another process
    holds the migration lock or a db push is running, or not built for a reason the next index build can
    get past."""

    IN_PLACE = "in_place"
    OUT_OF_TIME = "out_of_time"
    LEFT_FOR_OPERATOR = "left_for_operator"
    BUSY = "busy"
    NOT_BUILT = "not_built"


BACKGROUND_RETRY_SECONDS: Final = 30.0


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
    RequestLogIndex("LiteLLM_SpendLogs", "LiteLLM_SpendLogs_user_startTime_idx", '("user", "startTime")'),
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
_SHORTEST_STATEMENT_SECONDS: Final = 0.1
_DIGEST_LENGTH: Final = 8
_CREATE_INDEX_STATEMENT: Final = re.compile(
    r'^\s*CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"(?P<index>[^"]+)"\s+ON\b',
    re.IGNORECASE,
)
_DROP_INDEX_STATEMENT: Final = re.compile(
    r'^\s*DROP\s+INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+EXISTS\s+)?(?:"[^"]+"\.)?"(?P<index>[^"]+)"\s*(?:CASCADE|RESTRICT)?\s*$',
    re.IGNORECASE,
)
_PRISMA_MODEL: Final = re.compile(r"^model\s+(?P<model>\w+)\s*\{")
_PRISMA_INDEX: Final = re.compile(r'^\s*@@index\(\[(?P<fields>[^\]]*)\](?:\s*,\s*map:\s*"(?P<map>[^"]+)")?\s*\)\s*$')
_PRISMA_FIELD: Final = re.compile(r"(\w+)(?:\([^)]*\))?")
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


@dataclass(frozen=True, slots=True)
class _TableBytes:
    total: int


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


def _connect(database_url: str) -> "psycopg.Connection[tuple[object, ...]]":
    import psycopg

    return psycopg.connect(database_url, connect_timeout=10, autocommit=True, client_encoding="utf8")


def schema_without_indexes(schema_text: str, names: frozenset[str]) -> str:
    """`schema_text` without the `@@index` declarations Prisma would name as one of `names`."""
    lines: Final = schema_text.splitlines(keepends=True)
    models: Final = tuple(accumulate(lines, _model_of, initial=""))[1:]
    return "".join(
        line for line, model in zip(lines, models, strict=True) if _declared_index_name(model, line) not in names
    )


def _model_of(current: str, line: str) -> str:
    match: Final = _PRISMA_MODEL.match(line)
    return match["model"] if match else current


def _declared_index_name(model: str, line: str) -> str | None:
    match: Final = _PRISMA_INDEX.match(line)
    if match is None:
        return None
    if match["map"]:
        return match["map"]
    return "_".join((model, *_PRISMA_FIELD.findall(match["fields"]), "idx"))


def request_log_indexes_on_their_tables(
    database_url: str,
    schema: str,
    indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES,
    connect: "Callable[[str], psycopg.Connection[tuple[object, ...]]]" = _connect,
) -> frozenset[str] | None:
    """The names of `indexes` the database already has on their own tables, valid or still being built,
    None when it cannot be read."""
    try:
        import psycopg
    except ImportError:
        return None
    try:
        with connect(database_url) as connection:
            states: Final = tuple((index, _index_state(connection, schema, index.name)) for index in indexes)
    except psycopg.Error as exc:
        logger.warning("Could not read which request-log indexes are in place: %s", exc)
        return None
    return frozenset(index.name for index, state in states if state is not None and state.table == index.table)


@contextmanager
def db_push_schema_arguments(
    schema_path: Path,
    database_url: str,
    schema: str,
    indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES,
    connect: "Callable[[str], psycopg.Connection[tuple[object, ...]]]" = _connect,
) -> Iterator[tuple[str, ...]]:
    """Extra `prisma db push` arguments that keep it from building a request-log index. db push
    creates a missing declared index with a plain CREATE INDEX that blocks writes to its table for
    the whole build, so it gets a copy of the schema without the ones the database does not have
    yet, and the concurrent index build owns them as it does under migrate deploy. One the database
    has keeps its declaration even while another replica is still building it, since db push drops
    an undeclared index with a plain DROP INDEX that waits behind that build and stalls every read
    and write of the table. No arguments when they are all there or the database cannot be read."""
    present: Final = request_log_indexes_on_their_tables(database_url, schema, indexes, connect)
    declared: Final = schema_path.read_text()
    left_out: Final = frozenset() if present is None else frozenset(index.name for index in indexes) - present
    pushed: Final = schema_without_indexes(declared, left_out)
    if pushed == declared:
        yield ()
        return
    with tempfile.TemporaryDirectory(prefix="litellm-db-push-") as directory:
        copy: Final = Path(directory) / schema_path.name
        copy.write_text(pushed)
        logger.info(
            "prisma db push leaves %s to the concurrent index build, which never blocks writes",
            ", ".join(sorted(left_out)),
        )
        yield ("--schema", str(copy))


def ensure_request_log_indexes(
    database_url: str,
    schema: str,
    indexes: tuple[RequestLogIndex, ...] = REQUEST_LOG_INDEXES,
    connect: "Callable[[str], psycopg.Connection[tuple[object, ...]]]" = _connect,
    time_limit_seconds: Callable[[], float] = migration_data_check_timeout_seconds,
    retry_while_busy_seconds: float | None = None,
) -> bool:
    """Build every listed index that is missing or invalid. Each build step runs under
    the migration coordinator lock, held per statement so a resolver booting on another
    replica gets in between partitions rather than waiting for the whole table. The size
    checks and builds of every index share one `time_limit_seconds` budget, 0 for no limit,
    so a run missing several indexes still ends within it. An index held back while another
    process holds the migration lock or a db push is running is tried again every
    `retry_while_busy_seconds`, or left for the next index build when that is None. An index
    on a table over its `max_bytes` is logged and left for an operator. Any failure is logged
    and left for the next index build. The result says whether every other index ended up
    valid or ran out of time, since a rerun would only run out of time again, and the
    statement that builds such an index is logged. True without building when psycopg cannot
    be imported, since it is an optional dependency and no rerun on this node can change
    that. Never raises."""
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
            limit: Final = time_limit_seconds()
            deadline: Final = _deadline_after(limit)
            results: Final = tuple(
                _ensure_index_when_free(connection, schema, index, deadline, limit, retry_while_busy_seconds)
                for index in indexes
            )
    except psycopg.Error as exc:
        logger.warning("Could not build the request-log indexes, leaving them for the next index build: %s", exc)
        return False
    if IndexBuild.NOT_BUILT in results or IndexBuild.BUSY in results:
        logger.warning("Some request-log indexes are not in place yet, leaving them for the next index build")
        return False
    left_for_operator: Final = tuple(
        index.name for index, outcome in zip(indexes, results, strict=True) if outcome is IndexBuild.LEFT_FOR_OPERATOR
    )
    if left_for_operator:
        logger.warning(
            "Request-log indexes are in place except %s, left for an operator to build", ", ".join(left_for_operator)
        )
    if IndexBuild.OUT_OF_TIME in results:
        logger.warning("Request-log indexes are in place apart from the ones above that ran out of time")
    if left_for_operator or IndexBuild.OUT_OF_TIME in results:
        return True
    logger.info("Request-log indexes are all in place")
    return True


def _ensure_index_when_free(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    index: RequestLogIndex,
    deadline: float | None,
    time_limit_seconds: float,
    retry_seconds: float | None,
) -> IndexBuild:
    attempts: Final = (
        _ensure_index(connection, schema, index, deadline, time_limit_seconds) for _ in _attempts(retry_seconds)
    )
    return next(outcome for outcome in attempts if outcome is not IndexBuild.BUSY or retry_seconds is None)


def _attempts(retry_seconds: float | None) -> Iterator[None]:
    yield None
    while retry_seconds is not None:
        time.sleep(retry_seconds)
        yield None


def _under_migration_lock(
    connection: "psycopg.Connection[tuple[object, ...]]", step: Callable[[], _Outcome], held_elsewhere: _Outcome
) -> _Outcome:
    with held_migration_lock(connection) as held:
        if not held:
            logger.info(
                "Another process holds the migration lock or a db push is running, so this request-log index "
                "build step waits for a later attempt"
            )
            return held_elsewhere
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
            return _under_migration_lock(connection, step, held_elsewhere=False)
        except psycopg.errors.LockNotAvailable:
            logger.info("Waiting for open transactions before %s", what)
        finally:
            connection.execute("SET lock_timeout = 0")
    logger.warning(
        "Could not get the lock for %s without holding writes back, leaving it for the next index build", what
    )
    return False


def _ensure_index(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    index: RequestLogIndex,
    deadline: float | None,
    time_limit_seconds: float,
) -> IndexBuild:
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(_TableKind)) as cursor:
        table: Final = cursor.execute(_TABLE_KIND_SQL, (_regclass_name(connection, schema, index.table),)).fetchone()
    if table is None:
        logger.info("Table %s does not exist yet, skipping index %s", index.table, index.name)
        return IndexBuild.IN_PLACE
    if _too_large_to_build(connection, schema, index, partitioned=table.partitioned):
        return IndexBuild.LEFT_FOR_OPERATOR
    built: Final = (
        build_index_on_partitioned_table(connection, schema, index, deadline=deadline)
        if table.partitioned
        else _build_leaf_index(connection, schema, index.table, index.name, index, deadline)
    )
    if built is IndexBuild.OUT_OF_TIME:
        _report_out_of_time(connection, schema, index, time_limit_seconds, table.partitioned)
    return built


def _deadline_after(seconds: float) -> float | None:
    return None if seconds <= NO_MIGRATION_DATA_CHECK_TIMEOUT else time.monotonic() + seconds


def _is_past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _seconds_left(deadline: float | None) -> float:
    """The statement timeout the next step gets, never under a tenth of a second, so it cannot round to
    Postgres's 0, which means no limit, and the SET that lifts it afterwards has time to run."""
    if deadline is None:
        return NO_MIGRATION_DATA_CHECK_TIMEOUT
    return max(deadline - time.monotonic(), _SHORTEST_STATEMENT_SECONDS)


def _report_out_of_time(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    index: RequestLogIndex,
    time_limit_seconds: float,
    partitioned: bool,
) -> None:
    from psycopg import sql

    if partitioned:
        logger.warning(
            "Index %s on the partitions of %s did not finish within the %g s this run has for its request-log "
            "indexes, so it leaves the rest for later instead of failing. Each run picks up where the last one "
            "stopped. A proxy that runs its own migrations finishes it in the background, but one started with "
            "DISABLE_SCHEMA_UPDATE, as the Helm chart's are, never does. Raise %s and the migration job's "
            "deadline to let this job build more of it",
            index.name,
            index.table,
            time_limit_seconds,
            MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR,
        )
        return
    prefix: Final = sql.SQL("CREATE INDEX CONCURRENTLY IF NOT EXISTS {} ON {} ").format(
        sql.Identifier(index.name), sql.Identifier(schema, index.table)
    )
    logger.warning(
        "Index %s on %s did not finish within the %g s this run has for its request-log indexes, so it leaves "
        "it for later instead of failing. Queries "
        "that need it stay slow until it exists. Build it without blocking writes with: %s; or raise %s, and the "
        "migration job's deadline, so the job builds it",
        index.name,
        index.table,
        time_limit_seconds,
        _create_index_statement(connection, prefix, index.definition).decode(),
        MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR,
    )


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


def _build_leaf_index(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    table: str,
    name: str,
    index: RequestLogIndex,
    deadline: float | None,
) -> IndexBuild:
    """Build one plain table's or partition's index with CONCURRENTLY so writes keep
    flowing. The catalog is read under the migration lock, so a replica that saw an
    invalid index before the lock finds the valid one another replica just built and
    leaves it. An invalid index left by an interrupted build is dropped and rebuilt; a
    valid index of the same definition under another name is renamed rather than
    duplicated; an index of that name on another table is a collision this code will
    not touch. The size check and the build stop at `deadline`, None for no limit."""
    from psycopg import sql

    def build() -> IndexBuild:
        existing: Final = _index_state(connection, schema, name)
        if existing is not None and existing.table != table:
            logger.warning(
                "Index %s already exists on %s rather than %s, leaving it alone", name, existing.table, table
            )
            return IndexBuild.NOT_BUILT
        if existing is not None and existing.valid:
            return IndexBuild.IN_PLACE
        if existing is not None:
            logger.info("Dropping the invalid index %s left by an interrupted build on %s", name, table)
            connection.execute(sql.SQL("DROP INDEX CONCURRENTLY {}").format(sql.Identifier(schema, name)))
        elif _adopt_equivalent_index(connection, schema, table, name, index):
            return IndexBuild.IN_PLACE
        if _is_past(deadline):
            return IndexBuild.OUT_OF_TIME
        blockers: Final = find_blockers(
            connection, schema, checks_for_index(table, name, index.columns), _seconds_left(deadline)
        )
        if blockers and all(isinstance(blocker, CouldNotVerify) for blocker in blockers):
            return IndexBuild.OUT_OF_TIME
        if blockers:
            logger.warning("Not building index %s on %s. %s", name, table, report(blockers))
            return IndexBuild.NOT_BUILT
        if not no_db_push_running(connection):
            return IndexBuild.BUSY
        logger.info("Building index %s on %s concurrently", name, table)
        prefix: Final = sql.SQL("CREATE INDEX CONCURRENTLY IF NOT EXISTS {} ON {} ").format(
            sql.Identifier(name), sql.Identifier(schema, table)
        )
        if not _finished_before(connection, _create_index_statement(connection, prefix, index.definition), deadline):
            return _drop_unfinished_index(connection, schema, table, name)
        built: Final = _index_state(connection, schema, name)
        return IndexBuild.IN_PLACE if built is not None and built.valid else IndexBuild.NOT_BUILT

    current: Final = _index_state(connection, schema, name)
    if current is None or not current.valid or current.table != table:
        outcome: Final = _under_migration_lock(connection, build, held_elsewhere=IndexBuild.BUSY)
        if outcome is not IndexBuild.IN_PLACE:
            return outcome
        time.sleep(_LOCK_HANDOVER_SECONDS)
    _report_second_copies(connection, schema, table, name, index, concurrently=True)
    return IndexBuild.IN_PLACE


def _finished_before(
    connection: "psycopg.Connection[tuple[object, ...]]", statement: bytes, deadline: float | None
) -> bool:
    """Run `statement` with the time left before `deadline` as its statement timeout. False when Postgres
    cancelled it there."""
    import psycopg

    set_statement_timeout(connection, int(_seconds_left(deadline) * 1000))
    try:
        connection.execute(statement)
    except psycopg.errors.QueryCanceled:
        return False
    else:
        return True
    finally:
        set_statement_timeout(connection, 0)


def _drop_unfinished_index(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, table: str, name: str
) -> IndexBuild:
    """Drop the invalid index a build cancelled at its time limit leaves behind, which every write to the table
    would otherwise keep updating, unless the build finished just as it was cancelled."""
    from psycopg import sql

    left: Final = _index_state(connection, schema, name)
    if left is not None and left.valid:
        return IndexBuild.IN_PLACE
    if left is not None:
        logger.info("Dropping the unfinished index %s on %s", name, table)
        connection.execute(sql.SQL("DROP INDEX CONCURRENTLY IF EXISTS {}").format(sql.Identifier(schema, name)))
    return IndexBuild.OUT_OF_TIME


def build_index_on_partitioned_table(
    connection: "psycopg.Connection[tuple[object, ...]]",
    schema: str,
    index: RequestLogIndex,
    table: "str | None" = None,
    name: "str | None" = None,
    *,
    deadline: float | None = None,
) -> IndexBuild:
    """Build the index the way Postgres allows on a partitioned parent: a metadata-only
    parent index ON ONLY the parent, one CONCURRENTLY build per partition, and ATTACH
    PARTITION for each child. Partitions that are themselves partitioned get the same
    treatment one level down. Every step checks the catalog before acting, so an
    interrupted run resumes where it stopped and a second run finds nothing to do; a
    parent or child index of the same definition under another name is renamed and
    used rather than duplicated. The connection must be in autocommit mode. IN_PLACE when
    the parent index ends up valid, OUT_OF_TIME when the partition builds reached
    `deadline` first."""

    parent_table: Final = index.table if table is None else table
    parent_index: Final = index.name if name is None else name
    existing: Final = _index_state(connection, schema, parent_index)
    if existing is not None and existing.table != parent_table:
        logger.warning(
            "Index %s already exists on %s rather than %s, leaving it alone", parent_index, existing.table, parent_table
        )
        return IndexBuild.NOT_BUILT
    if existing is None and not _with_bounded_lock(
        connection,
        lambda: (
            _adopt_equivalent_index(connection, schema, parent_table, parent_index, index)
            or _create_parent_index(connection, schema, parent_index, parent_table, index)
        ),
        f"creating the parent index {parent_index}",
    ):
        return IndexBuild.BUSY
    children: Final = _children_without_the_index(connection, schema, parent_table, parent_index)
    attached: Final = (
        _attach_child_index(connection, schema, parent_index, child, index, deadline) for child in children
    )
    unfinished: Final = next((outcome for outcome in attached if outcome is not IndexBuild.IN_PLACE), None)
    if unfinished is not None:
        return unfinished
    final: Final = _index_state(connection, schema, parent_index)
    if final is None or not final.valid:
        return IndexBuild.NOT_BUILT
    _report_second_copies(connection, schema, parent_table, parent_index, index, concurrently=False)
    return IndexBuild.IN_PLACE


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
    deadline: float | None,
) -> IndexBuild:
    from psycopg import sql

    child_index: Final = index.partition_index_name(child.name)
    built: Final = (
        build_index_on_partitioned_table(connection, child.schema, index, child.name, child_index, deadline=deadline)
        if child.partitioned
        else _build_leaf_index(connection, child.schema, child.name, child_index, index, deadline)
    )
    if built is not IndexBuild.IN_PLACE:
        return built

    def attach() -> bool:
        connection.execute(
            sql.SQL("ALTER INDEX {} ATTACH PARTITION {}").format(
                sql.Identifier(schema, parent_index), sql.Identifier(child.schema, child_index)
            )
        )
        logger.info("Attached index %s on partition %s to %s", child_index, child.name, parent_index)
        return True

    if not _with_bounded_lock(connection, attach, f"attaching {child_index}"):
        return IndexBuild.BUSY
    return IndexBuild.IN_PLACE
