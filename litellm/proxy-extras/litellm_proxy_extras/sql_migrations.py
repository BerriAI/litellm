"""PostgreSQL migration diagnostics and the Python interface to the Rust migration engine."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm_proxy_extras._redaction import _redact_credentials
from litellm_proxy_extras.migration_lock import MigrationConnectionError, MissingDatabase
from litellm_proxy_extras.prisma_toolchain import (
    MIGRATION_LOCK_TIMEOUT_ENV_VAR,
    migration_data_check_timeout,
    migration_lock_timeout,
)

if TYPE_CHECKING:
    from litellm.rust_bridge.database import NativeClientIdentity


def baseline_required() -> str:
    from litellm.rust_bridge import _native

    return _native.MIGRATION_BASELINE_REQUIRED


class ExistingSchema(RuntimeError):
    pass


class InvalidMigrationHistory(RuntimeError):
    pass


class UnfinishedMigration(RuntimeError):
    def __init__(self, name: str, started_at: str, logs: str) -> None:
        super().__init__(f"Migration {name} started at {started_at} has no completion record. {logs}")
        self.name = name
        self.started_at = started_at
        self.logs = logs


class MigrationFailed(RuntimeError):
    def __init__(self, name: str, sqlstate: str | None, detail: str) -> None:
        super().__init__(f"Migration {name} failed ({sqlstate}): {detail}")
        self.name = name
        self.sqlstate = sqlstate
        self.detail = detail


_FAILURE: Final = TypeAdapter(tuple[str, str, str | None, str | None, str | None, str | None, str | None])


@contextmanager
def _migration_errors() -> Iterator[None]:
    from litellm.rust_bridge import _native

    try:
        yield
    except _native.RustMigrationError as exc:
        kind, rendered, migration, sqlstate, started_at, logs, database = _FAILURE.validate_python(exc.args)
        message: Final = _redact_credentials(rendered)
        match kind:
            case "existing_schema":
                raise ExistingSchema(message) from None
            case "unrecognized_checksum":
                raise InvalidMigrationHistory(message) from None
            case "unfinished":
                raise UnfinishedMigration(migration or "", started_at or "", _redact_credentials(logs or "")) from None
            case "migration_failed":
                raise MigrationFailed(migration or "", sqlstate, _redact_credentials(logs or "")) from None
            case "missing_database":
                name: Final = database or ""
                raise MissingDatabase(name, f"Database {name!r} does not exist") from None
            case "connection":
                raise MigrationConnectionError(message) from None
            case "writer_route":
                raise MigrationConnectionError(
                    f"{message}. Set DIRECT_URL to the PostgreSQL writer to run migrations in this schema."
                ) from None
            case "timeout":
                raise TimeoutError(message) from None
            case "lock_timeout":
                raise RuntimeError(
                    f"{message}. Check the running migration or increase {MIGRATION_LOCK_TIMEOUT_ENV_VAR}."
                ) from None
            case _:
                raise RuntimeError(message) from None


def _client_identity(url: str) -> NativeClientIdentity | None:
    from litellm.proxy.db.native_database import client_identity

    return client_identity(url)


def deploy(database_url: str, migrations_dir: Path, timeout: float, *, direct_url: str | None = None) -> int:
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_deploy(
            database_url,
            direct_url,
            str(migrations_dir),
            timeout,
            migration_lock_timeout(),
            _client_identity(direct_url or database_url),
        )


def resolve(
    database_url: str,
    migrations_dir: Path,
    name: str,
    *,
    applied: bool,
    expected_started_at: str | None = None,
    direct_url: str | None = None,
) -> None:
    from litellm.rust_bridge import _native

    with _migration_errors():
        _native.migration_resolve(
            database_url,
            direct_url,
            str(migrations_dir),
            name,
            applied,
            expected_started_at,
            migration_lock_timeout(),
            _client_identity(direct_url or database_url),
        )


def recover(
    database_url: str,
    migrations_dir: Path,
    name: str,
    started_at: str | None,
    *,
    direct_url: str | None = None,
) -> bool:
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_recover(
            database_url,
            direct_url,
            str(migrations_dir),
            name,
            started_at,
            migration_lock_timeout(),
            _client_identity(direct_url or database_url),
        )


def dry_run(
    database_url: str, migrations_dir: Path, timeout: float, *, direct_url: str | None = None
) -> tuple[bool, str]:
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_dry_run(
            database_url, direct_url, str(migrations_dir), timeout, _client_identity(direct_url or database_url)
        )


def build_request_log_indexes(database_url: str, direct_url: str | None) -> bool:
    """Build the request-log indexes that are missing or invalid. Failures are logged, not raised: whether every
    index is in place."""
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_build_request_log_indexes(
            database_url, direct_url, migration_data_check_timeout(), _client_identity(direct_url or database_url)
        )


def repair_invalid_indexes(database_url: str, direct_url: str | None, lock_timeout: float) -> bool:
    """Rebuild the indexes an interrupted concurrent build left invalid. Failures are logged, not raised: whether
    no invalid index remains."""
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_repair_invalid_indexes(
            database_url, direct_url, lock_timeout, _client_identity(direct_url or database_url)
        )


def apply_replica_identity_full(database_url: str, direct_url: str | None, timeout: float) -> bool:
    """Set REPLICA IDENTITY FULL on the LiteLLM tables. A failure is logged, not raised: whether it applied."""
    from litellm.rust_bridge import _native

    with _migration_errors():
        return _native.migration_apply_replica_identity_full(
            database_url, direct_url, timeout, _client_identity(direct_url or database_url)
        )
