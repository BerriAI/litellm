from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import psycopg


class MigrationConnectionError(RuntimeError):
    pass


class MissingDatabase(MigrationConnectionError):
    def __init__(self, name: str, message: str) -> None:
        super().__init__(message)
        self.name = name


def missing_database(error: psycopg.Error) -> str | None:
    target: Final = error.pgconn.db.decode("utf-8", errors="replace") if error.pgconn else None
    if target and (error.sqlstate == "3D000" or f'database "{target}" does not exist' in str(error)):
        return target
    return None
