import hashlib
import itertools
import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from uuid import uuid4

from litellm_proxy_extras import prisma_toolchain
from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.migration_lock import MIGRATION_SESSION_PREFIX, MigrationCoordinator

if TYPE_CHECKING:
    import psycopg


# SHA-256 of earlier shipped files whose successful run applied everything the current file does,
# and whose failed run the current file can replay.
SUPERSEDED_CHECKSUMS: Final = MappingProxyType(
    {
        "20260226120000_add_spend_log_tool_index": frozenset(
            {"019ae3e4e71f35763d6d515e1d463d97e75b8c50e7637c842e4e16ce59009a4b"}
        ),
        "20261219000000_agent_revisions": frozenset(
            {"9a095378bc358eab0e1bf2fb432e13d77cbcab2db6951390f473470d8be6841b"}
        ),
    }
)


@dataclass(frozen=True, slots=True)
class MigrationProgress:
    checksum: str
    applied_steps_count: int
    logs: str
    id: str = ""
    finished: bool = False

    def confirms_completion(self, checksums: frozenset[str]) -> bool:
        return self.applied_steps_count == 1 and not self.logs.strip() and self.checksum in checksums


def _migration_records(
    connection: "psycopg.Connection[tuple[object, ...]]", schema: str, migration: Path
) -> tuple[MigrationProgress, ...]:
    from psycopg import sql
    from psycopg.rows import class_row

    with connection.cursor(row_factory=class_row(MigrationProgress)) as cursor:
        records: Final = cursor.execute(
            sql.SQL(
                "SELECT id, checksum, applied_steps_count, coalesce(logs, '') AS logs, "
                "finished_at IS NOT NULL AS finished FROM {} "
                "WHERE migration_name = %s AND rolled_back_at IS NULL"
            ).format(sql.Identifier(schema, "_prisma_migrations")),
            (migration.parent.name,),
        ).fetchall()
    return tuple(records)


def recover_completed_migration(coordinator: MigrationCoordinator, schema: str, migration: Path) -> bool:
    """Finish a proven successful row without erasing its durable completion evidence.

    The caller commits this checkpoint before running another Prisma command.
    """
    from psycopg import sql

    coordinator.acquire_prisma_lock()
    records: Final = _migration_records(coordinator.connection, schema, migration)
    unfinished: Final = tuple(record for record in records if not record.finished)
    script: Final = migration.read_bytes()
    checksums: Final = frozenset({hashlib.sha256(script).hexdigest()}) | SUPERSEDED_CHECKSUMS.get(
        migration.parent.name, frozenset()
    )
    if not unfinished:
        return any(record.checksum in checksums for record in records)
    if len(unfinished) != 1 or not unfinished[0].confirms_completion(checksums):
        return False
    progress: Final = unfinished[0]
    result: Final = coordinator.connection.execute(
        sql.SQL(
            "UPDATE {} SET finished_at = current_timestamp "
            "WHERE id = %s AND checksum = %s AND applied_steps_count = 1 "
            "AND finished_at IS NULL AND rolled_back_at IS NULL AND coalesce(logs, '') = %s"
        ).format(sql.Identifier(schema, "_prisma_migrations")),
        (progress.id, progress.checksum, progress.logs),
    )
    if result.rowcount != 1:
        raise RuntimeError("Could not complete the confirmed migration history row; retry startup.")
    logger.info("Completed migration %s using its successful SQL step and matching checksum", migration.parent.name)
    return True


def migration_files(directory: Path) -> tuple[tuple[str, str], ...]:
    return tuple(
        (path.parent.name, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted((directory / "migrations").glob("*/migration.sql"))
    )


def has_packaged_history(migrations_dir: Path) -> bool:
    """Whether `migrations_dir` carries exactly the migration files and schema.prisma this package ships,
    the only history the boot baselines an existing database onto."""
    packaged_dir: Final = Path(__file__).parent
    migrations: Final = migration_files(migrations_dir)
    return (
        bool(migrations)
        and migrations == migration_files(packaged_dir)
        and (migrations_dir / "schema.prisma").read_bytes() == (packaged_dir / "schema.prisma").read_bytes()
    )


def baseline_current_schema(
    coordinator: MigrationCoordinator,
    schema: str,
    migrations_dir: Path,
    prisma_command: str,
    prisma_env: Mapping[str, str],
) -> None:
    from psycopg import sql

    if not has_packaged_history(migrations_dir):
        raise RuntimeError("Cannot automatically baseline an existing database with custom migration history.")
    migrations: Final = migration_files(migrations_dir)

    coordinator.acquire_prisma_lock()
    existing: Final = coordinator.connection.execute(
        "SELECT to_regclass(%s)", (sql.Identifier(schema, "_prisma_migrations").as_string(coordinator.connection),)
    ).fetchone()
    if existing is not None and existing[0] is not None:
        return
    try:
        prisma_toolchain.run_prisma(
            (
                prisma_command,
                "migrate",
                "diff",
                "--from-schema-datasource",
                str(migrations_dir / "schema.prisma"),
                "--to-schema-datamodel",
                str(migrations_dir / "schema.prisma"),
                "--exit-code",
            ),
            timeout=prisma_toolchain.prisma_command_timeout(),
            env=prisma_env,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "Cannot automatically baseline this database: its schema has not been verified to match this build. "
            "Establish the existing migration history before retrying. No schema reconciliation was performed. "
            "If using a transaction pooler, configure DIRECT_URL to reach the same database without the pooler. "
            f"Schema verification detail: {exc.stderr}"
        ) from exc

    coordinator.check_connection()
    ledger: Final = sql.Identifier(schema, "_prisma_migrations")
    coordinator.connection.execute(
        sql.SQL(
            "CREATE TABLE {} (id varchar(36) PRIMARY KEY NOT NULL, checksum varchar(64) NOT NULL, "
            "finished_at timestamptz, migration_name varchar(255) NOT NULL, logs text, rolled_back_at timestamptz, "
            "started_at timestamptz NOT NULL DEFAULT now(), applied_steps_count integer NOT NULL DEFAULT 0)"
        ).format(ledger)
    )
    with coordinator.connection.cursor() as cursor:
        cursor.executemany(
            sql.SQL(
                "INSERT INTO {} (id, checksum, migration_name, logs, started_at, finished_at) "
                "VALUES (%s, %s, %s, '', current_timestamp, current_timestamp)"
            ).format(ledger),
            tuple((str(uuid4()), checksum, name) for name, checksum in migrations),
        )
    logger.warning(
        "Legacy migration history was missing. The existing Prisma schema matches this build; "
        "adopted %s packaged migrations as a baseline. No schema changes were applied, and "
        "historical data backfills were not replayed or verified. Continuing startup; "
        "review any feature-specific backfill requirements.",
        len(migrations),
    )


_SQL_TOKEN_RE: Final = re.compile(
    r"(?P<comment>--[^\n\r]*|/\*(?:(?!/\*).)*?\*/)|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|[;,()]|[^'\";,()/-]+|[/-]",
    re.DOTALL,
)
_UNSCANNED_CHARACTERS: Final = frozenset("$\\\0")
_COMMENT_MARKER_RE: Final = re.compile(r"/\*|\*/")
_SEPARATOR: Final = "\0"
_NAME: Final = r'(?:"(?:[^"]|"")*"|\w+)'
_ADD_COLUMN_IF_NOT_EXISTS: Final = r"ADD\s+(?:COLUMN\s+)?IF\s+NOT\s+EXISTS\b.*"
_ADD_COLUMN_RE: Final = re.compile(_ADD_COLUMN_IF_NOT_EXISTS, re.IGNORECASE)
_ADD_COLUMNS_RE: Final = re.compile(
    rf"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?{_NAME}(?:\.{_NAME})?\s+{_ADD_COLUMN_IF_NOT_EXISTS}",
    re.IGNORECASE,
)
_SELECT_ONE_RE: Final = re.compile(r"SELECT\s+1", re.IGNORECASE)
_TOP_LEVEL_AS_RE: Final = re.compile(r"\bAS\b", re.IGNORECASE)
_ADDITIVE_STATEMENT_RE: Final = re.compile(
    r"SET\s+LOCAL\b.*|SELECT\s+1|CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\b.*|CREATE\s+(?:UNIQUE\s+)?INDEX\s+IF\s+NOT\s+EXISTS\b.*",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _Clause:
    text: str
    top_level: str


def _top_level(text: str, depth: int) -> str:
    """The part of a token outside every parenthesis and quote, so `AS` in a column definition never counts."""
    return text if depth == 0 and text not in ("(", ")") and text[:1] not in ("'", '"') else " "


def _statements(script: str) -> tuple[tuple[_Clause, ...], ...] | None:
    """Each statement as its top-level comma-separated clauses, comments dropped and whitespace collapsed.
    None when the script has dollar quotes, backslash escapes, a nested comment, unbalanced parentheses or text
    outside the tokens read here, so a statement Postgres would run is never hidden inside what looks like a string,
    a comment or a parenthesis."""
    if not _UNSCANNED_CHARACTERS.isdisjoint(script):
        return None
    tokens: Final = tuple(_SQL_TOKEN_RE.finditer(script))
    if sum(len(token.group(0)) for token in tokens) != len(script):
        return None
    texts: Final = tuple(" " if token.lastgroup == "comment" else token.group(0) for token in tokens)
    if _COMMENT_MARKER_RE.search("".join(texts)):
        return None
    depths: Final = tuple(itertools.accumulate(int(text == "(") - int(text == ")") for text in texts))
    if any(depth < 0 or (text == ";" and depth != 0) for text, depth in zip(texts, depths, strict=True)):
        return None
    separators: Final = tuple(text in (";", ",") and depth == 0 for text, depth in zip(texts, depths, strict=True))
    marked: Final = "".join(
        _SEPARATOR + text if separator else text for text, separator in zip(texts, separators, strict=True)
    )
    marked_top_level: Final = "".join(
        _SEPARATOR + text if separator else _top_level(text, depth)
        for text, depth, separator in zip(texts, depths, separators, strict=True)
    )
    statements: Final = tuple(
        tuple(
            _Clause(" ".join(clause.split()), " ".join(top_level.split()))
            for clause, top_level in zip(
                statement.split(_SEPARATOR + ","), statement_top_level.split(_SEPARATOR + ","), strict=True
            )
        )
        for statement, statement_top_level in zip(
            marked.split(_SEPARATOR + ";"), marked_top_level.split(_SEPARATOR + ";"), strict=True
        )
    )
    return tuple(statement for statement in statements if statement[0].text or len(statement) > 1)


def _is_additive(clauses: tuple[_Clause, ...]) -> bool:
    if _ADD_COLUMNS_RE.fullmatch(clauses[0].text):
        return all(_ADD_COLUMN_RE.fullmatch(clause.text) for clause in clauses[1:])
    return (
        len(clauses) == 1
        and _ADDITIVE_STATEMENT_RE.fullmatch(clauses[0].text) is not None
        and _TOP_LEVEL_AS_RE.search(clauses[0].top_level) is None
    )


def is_inert_migration(script: str) -> bool:
    """Whether a migration file changes nothing: only comments and `SELECT 1`, so
    applying it can neither repeat nor skip a database change."""
    statements: Final = _statements(script)
    return statements is not None and all(
        len(statement) == 1 and _SELECT_ONE_RE.fullmatch(statement[0].text) for statement in statements
    )


def is_additive_migration(script: str) -> bool:
    """Whether every statement only creates a table, index or column that is not there yet, or sets a value for
    its own transaction, so running the file after a run that committed changes nothing, and after a run that
    rolled back applies all of it."""
    statements: Final = _statements(script)
    return statements is not None and all(_is_additive(statement) for statement in statements)


def roll_back_replayable_failed_migration(coordinator: MigrationCoordinator, schema: str, migration: Path) -> bool:
    """Roll back the failed ledger row of a migration this build can safely replay, so
    `migrate deploy` applies the current file on its next pass. Either the file is now
    inert, or the row recorded an earlier shipped file listed in SUPERSEDED_CHECKSUMS
    whose index the migration job now builds. A failed run of the current file is left
    for the operator. The caller commits this checkpoint before the next Prisma command.
    """
    from psycopg import sql

    inert: Final = is_inert_migration(migration.read_text(encoding="utf-8"))
    superseded: Final = SUPERSEDED_CHECKSUMS.get(migration.parent.name, frozenset())
    if not inert and not superseded:
        return False
    coordinator.acquire_prisma_lock()
    records: Final = _migration_records(coordinator.connection, schema, migration)
    unfinished: Final = tuple(record for record in records if not record.finished)
    if len(unfinished) != 1 or not (inert or unfinished[0].checksum in superseded):
        return False
    result: Final = coordinator.connection.execute(
        sql.SQL(
            "UPDATE {} SET rolled_back_at = current_timestamp "
            "WHERE id = %s AND finished_at IS NULL AND rolled_back_at IS NULL"
        ).format(sql.Identifier(schema, "_prisma_migrations")),
        (unfinished[0].id,),
    )
    if result.rowcount != 1:
        raise RuntimeError("Could not roll back the failed migration history row; rerun the database setup.")
    logger.info(
        "Rolled back the failed history row of %s: this build replays it safely, "
        "its index is built by the migration job",
        migration.parent.name,
    )
    return True


KILLED_SESSION_WAIT_SECONDS: Final = 30.0


def roll_back_killed_migration(
    database_url: str, schema: str, application_name: str, attempt_started: float
) -> tuple[str, ...]:
    """Roll back the history row of a migration that was still running when its `prisma migrate deploy`
    was killed at the deploy time limit, and return its name.

    Postgres keeps running a killed client's statement, so the session Prisma left behind can still
    commit the migration once the lock it waits on is released. Every session named `application_name`
    is terminated and confirmed gone before the row is touched, otherwise nothing is changed. The
    caller holds Prisma's migration lock and `attempt_started` is its `time.monotonic()` from before
    the deploy, so the unfinished row is the killed command's own.
    """
    try:
        import psycopg
    except ImportError:
        return ()
    from psycopg import sql

    unchanged: Final = "Its migration history row was left unchanged."
    try:
        with psycopg.connect(database_url, connect_timeout=10, autocommit=True, client_encoding="utf8") as connection:
            if not _sessions_ended(connection, application_name):
                logger.warning(
                    "The database session of the prisma migrate deploy that was stopped at its time limit "
                    "is still running after %ss. %s",
                    KILLED_SESSION_WAIT_SECONDS,
                    unchanged,
                )
                return ()
            rolled_back: Final = connection.execute(
                sql.SQL(
                    "UPDATE {} SET rolled_back_at = current_timestamp "
                    "WHERE finished_at IS NULL AND rolled_back_at IS NULL AND logs IS NULL "
                    "AND applied_steps_count = 0 AND started_at >= current_timestamp - make_interval(secs => %s) "
                    "RETURNING migration_name"
                ).format(sql.Identifier(schema, "_prisma_migrations")),
                (time.monotonic() - attempt_started,),
            ).fetchall()
    except psycopg.Error as exc:
        logger.warning(
            "Could not confirm that the database session of the prisma migrate deploy that was stopped at its "
            "time limit is gone (%s). %s",
            _redact_credentials(str(exc)).strip(),
            unchanged,
        )
        return ()
    names: Final = tuple(str(row[0]) for row in rolled_back)
    for name in names:
        logger.warning(
            "Migration %s was still running when prisma migrate deploy was stopped at its time limit. "
            "Its database session was ended and its migration history row was marked rolled back so it can be "
            "applied again.",
            name,
        )
    return names


def roll_back_interrupted_additive_migration(
    coordinator: MigrationCoordinator, database_url: str, schema: str, migration: Path
) -> bool:
    """Roll back the history row of an additive migration whose `prisma migrate deploy` died before it recorded
    any outcome, so the next pass applies the file again.

    A proxy killed while migrating (a probe, a rollout, the OOM killer) leaves a row with no finish, no logs and
    no applied step, and whether its SQL committed is unknown. Running an additive file again is right either
    way. The killed command's database session can outlive it and commit later, so every migration session is
    ended first: the caller holds Prisma's migration lock, so no live deploy owns one. The caller commits this
    checkpoint before the next Prisma command.
    """
    import psycopg
    from psycopg import sql

    script: Final = migration.read_bytes()
    if not is_additive_migration(script.decode("utf-8")):
        return False
    coordinator.acquire_prisma_lock()
    records: Final = _migration_records(coordinator.connection, schema, migration)
    unfinished: Final = tuple(record for record in records if not record.finished)
    if (
        len(unfinished) != 1
        or unfinished[0].applied_steps_count != 0
        or unfinished[0].logs
        or unfinished[0].checksum != hashlib.sha256(script).hexdigest()
    ):
        return False
    try:
        with psycopg.connect(database_url, connect_timeout=10, autocommit=True, client_encoding="utf8") as connection:
            ended: Final = _sessions_ended(connection, f"{MIGRATION_SESSION_PREFIX}%")
    except psycopg.Error as exc:
        logger.warning(
            "Could not end the database sessions a killed prisma migrate deploy may have left behind (%s).",
            _redact_credentials(str(exc)).strip(),
        )
        return False
    if not ended:
        return False
    result: Final = coordinator.connection.execute(
        sql.SQL(
            "UPDATE {} SET rolled_back_at = current_timestamp WHERE id = %s AND finished_at IS NULL "
            "AND rolled_back_at IS NULL AND applied_steps_count = 0 AND coalesce(logs, '') = ''"
        ).format(sql.Identifier(schema, "_prisma_migrations")),
        (unfinished[0].id,),
    )
    if result.rowcount != 1:
        return False
    logger.warning(
        "Migration %s stopped before Prisma recorded whether it succeeded, as when its process is killed. It only "
        "adds tables, indexes and columns that do not exist yet, so its history row was marked rolled back and it "
        "is applied again.",
        migration.parent.name,
    )
    return True


def _sessions_ended(connection: "psycopg.Connection[tuple[object, ...]]", application_name: str) -> bool:
    """End every other session whose name matches the `application_name` LIKE pattern, and say whether all of
    them were gone within KILLED_SESSION_WAIT_SECONDS."""
    deadline: Final = time.monotonic() + KILLED_SESSION_WAIT_SECONDS
    while _terminate_sessions(connection, application_name):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


def _terminate_sessions(connection: "psycopg.Connection[tuple[object, ...]]", application_name: str) -> bool:
    """Signal every other session whose name matches the `application_name` LIKE pattern to end, and say whether
    any was still there."""
    return connection.execute(
        "SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity "
        "WHERE datname = current_database() AND application_name LIKE %s AND pid <> pg_backend_pid()",
        (application_name,),
    ).fetchone() != (0,)
