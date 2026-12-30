"""Prisma test doubles."""

from collections.abc import Awaitable, Callable
from typing import Final
from unittest.mock import AsyncMock, MagicMock


def prisma_with_empty_config() -> MagicMock:
    database: Final = MagicMock()
    database.litellm_config.find_unique = AsyncMock(return_value=None)
    return MagicMock(db=database, writer_db=database)


class _QueuedTable:
    def __init__(self, actions: object, queued: list[Callable[[], Awaitable[object]]]) -> None:
        self._actions: Final = actions
        self._queued: Final = queued

    def __getattr__(self, action: str) -> Callable[..., None]:
        def queue(**arguments: object) -> None:
            self._queued.append(lambda: getattr(self._actions, action)(**arguments))

        return queue


class QueuedBatch:
    def __init__(self, database: object) -> None:
        self._database: Final = database
        self._queued: Final[list[Callable[[], Awaitable[object]]]] = []

    def __getattr__(self, table: str) -> _QueuedTable:
        return _QueuedTable(getattr(self._database, table), self._queued)

    def execute_raw(self, query: str, *arguments: object) -> None:
        self._queued.append(lambda: getattr(self._database, "execute_raw")(query, *arguments))

    async def commit(self) -> None:
        for write in self._queued:
            _ = await write()

    async def __aenter__(self) -> "QueuedBatch":
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc is None:
            await self.commit()
