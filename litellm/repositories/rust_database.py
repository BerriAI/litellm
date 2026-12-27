"""The worker's Rust database and the Rust repositories built over it, used only by the Python repositories.

``Database.open`` installs the ``RustDatabase`` it opened and ``Database.aclose`` clears it. A Python repository
asks ``required_repository`` (or ``repository``) for its Rust repository and turns the answer into a domain model
with ``decode``; nothing outside ``litellm/repositories/`` touches a Rust repository. Each one is built once per
installed database, so its own memory tier lives as long as the pool does.
"""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, Literal, NoReturn, TypeVar

from pydantic import BaseModel

from litellm.repositories.strict_cache_refill import strict_cache_refill
from litellm.rust_bridge._rust import RustDatabase
from litellm.rust_bridge._rust import RustDatabaseFailure as QueryFailure

RepositoryT = TypeVar("RepositoryT")
ModelT = TypeVar("ModelT", bound=BaseModel)


class _Installed:
    __slots__ = ("database", "repositories")

    def __init__(self) -> None:
        self.database: RustDatabase | None = None
        self.repositories: Final[dict[Callable[[RustDatabase], object], object]] = {}  # mutable-ok: one per kind


_installed: Final = _Installed()


def install(database: RustDatabase) -> None:
    _installed.repositories.clear()
    _installed.database = database


def clear(database: RustDatabase) -> None:
    """Forgets ``database`` and its repositories, unless another database was installed since."""
    if _installed.database is database:
        _installed.repositories.clear()
        _installed.database = None


def current() -> RustDatabase | None:
    return _installed.database


def repository(kind: Callable[[RustDatabase], RepositoryT]) -> RepositoryT | None:
    """The ``kind`` Rust repository over the installed database, or None when no Rust database is open."""
    database: Final = _installed.database
    if database is None:
        return None
    existing: Final = _installed.repositories.get(kind)
    if existing is not None:
        return existing  # pyright: ignore[reportReturnType]  # stored under its own kind
    built: Final = kind(database)
    _installed.repositories[kind] = built
    return built


class NoDatabaseConnected(Exception):
    """A Python repository needed the Rust database before ``Database.open`` installed one."""

    def __init__(self) -> None:
        super().__init__("No db connected")


def _raise_no_db_connected() -> NoReturn:
    raise NoDatabaseConnected()


def required_repository(kind: Callable[[RustDatabase], RepositoryT]) -> RepositoryT:
    """The ``kind`` Rust repository, raising the proxy's "No db connected" error when no Rust database is open."""
    found: Final = repository(kind)
    if found is None:
        _raise_no_db_connected()
    return found


@dataclass(frozen=True, slots=True)
class QueryTransaction:
    database: RustDatabase


@asynccontextmanager
async def transaction(
    client: object,
    *,
    mode: Literal["write", "read", "snapshot"] = "write",
    max_wait_ms: int = 2000,
    timeout_ms: int = 5000,
) -> AsyncGenerator[QueryTransaction, None]:
    database: Final = current()
    if client is None or database is None:
        _raise_no_db_connected()
    if isinstance(client, QueryTransaction):
        raise TypeError("Pass the existing transaction to the repository")
    native: Final = await database.begin_transaction(mode, max_wait_ms, timeout_ms)
    try:
        yield QueryTransaction(native)
    except BaseException:
        with suppress(QueryFailure):
            await native.finish_transaction(False)
        raise
    else:
        await native.finish_transaction(True)


def read_from_writer(requested: bool) -> bool:
    return requested or strict_cache_refill()


def connected_repository(kind: Callable[[RustDatabase], RepositoryT], client: object) -> RepositoryT:
    if client is None:
        raise RuntimeError("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")
    return kind(client.database) if isinstance(client, QueryTransaction) else required_repository(kind)


def decode(model_class: type[ModelT], payload: str | None) -> ModelT | None:
    """The domain model a Rust repository's JSON answer describes, or None when it found no row."""
    return None if payload is None else model_class.model_validate_json(payload)


def utc(value: datetime) -> datetime:
    instant: Final = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return instant.replace(microsecond=instant.microsecond // 1000 * 1000)
