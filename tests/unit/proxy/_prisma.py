"""Prisma test doubles."""

import json
from collections.abc import Awaitable, Callable, Mapping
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


_TOOL_BLOCK_STATEMENT_TABLES: Final = (
    ('"LiteLLM_UserTable"', "litellm_usertable", "user_id"),
    ('"LiteLLM_TeamTable"', "litellm_teamtable", "team_id"),
)


def metadata_after_tool_block_statement(sent_json: str | None, key: str, stored: object) -> object:
    sent: Final = None if sent_json is None else json.loads(sent_json)
    block: Final = stored.get(key) if isinstance(stored, Mapping) else None
    kept: Final = [entry for entry in block if isinstance(entry, str)] if isinstance(block, list) else []
    return {**(sent or {}), key: kept} if kept else sent


class _RowFields:
    def __init__(self, fields: dict[str, object]) -> None:
        self._fields: Final = fields

    def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> None:
        self._fields.update(data)


class ToolBlockStatementBatch:
    def __init__(self, prisma: MagicMock, stored_metadata: object) -> None:
        self._prisma: Final = prisma
        self._stored_metadata: Final = stored_metadata
        self._fields: Final[dict[str, object]] = {}
        self._statements: Final[list[tuple[str, str | None, str, str]]] = []

    def __getattr__(self, table: str) -> _RowFields:
        return _RowFields(self._fields)

    def execute_raw(self, query: str, sent_json: str | None, key: str, row_id: str) -> None:
        self._statements.append((query, sent_json, key, row_id))

    async def _write(self, query: str, sent_json: str | None, key: str, row_id: str) -> None:
        table, id_column = next(
            (table, column) for name, table, column in _TOOL_BLOCK_STATEMENT_TABLES if name in query
        )
        metadata: Final = metadata_after_tool_block_statement(sent_json, key, self._stored_metadata)
        written: Final = await getattr(self._prisma.db, table).update(
            where={id_column: row_id}, data={**self._fields, "metadata": json.dumps(metadata)}
        )
        getattr(self._prisma.writer_db, table).find_unique = AsyncMock(return_value=written)

    async def __aenter__(self) -> "ToolBlockStatementBatch":
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc is None:
            for statement in self._statements:
                await self._write(*statement)


def keeping_stored_tool_block(prisma: MagicMock, stored_metadata: object = None) -> MagicMock:
    prisma.db.batch_ = lambda: ToolBlockStatementBatch(prisma, stored_metadata)
    return prisma
