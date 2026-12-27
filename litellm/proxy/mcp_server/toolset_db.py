import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, Protocol

from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.proxy.utils import PrismaClient
from litellm.repositories import rows as database_rows
from litellm.repositories.strict_cache_refill import strict_cache_refill
from litellm.repositories.table_repositories import MCPToolsetRepository
from litellm.types.mcp_server.mcp_toolset import (
    MCPToolset,
    MCPToolsetTool,
    NewMCPToolsetRequest,
    UpdateMCPToolsetRequest,
)

# An audited edit waits for a busy database as an unaudited one does. The first limit is LiteLLM's default pool timeout.
_WRITE_MAX_WAIT: Final = timedelta(seconds=60)
_WRITE_TIMEOUT: Final = timedelta(minutes=2)


class MCPToolsetFields(TypedDict):
    """The ``MCPToolset`` constructor keywords a toolset row expands into."""

    toolset_id: ReadOnly[str]
    toolset_name: ReadOnly[str]
    description: NotRequired[ReadOnly[str | None]]
    tools: NotRequired[ReadOnly[list[MCPToolsetTool]]]
    created_at: NotRequired[ReadOnly[datetime | None]]
    created_by: NotRequired[ReadOnly[str | None]]
    updated_at: NotRequired[ReadOnly[datetime | None]]
    updated_by: NotRequired[ReadOnly[str | None]]


class MCPToolsetRowData(TypedDict):
    """A toolset table row, whose ``tools`` column is stored as JSON."""

    toolset_id: ReadOnly[str]
    toolset_name: ReadOnly[str]
    description: NotRequired[ReadOnly[str | None]]
    tools: NotRequired[ReadOnly[str | list[MCPToolsetTool]]]
    created_at: NotRequired[ReadOnly[datetime | None]]
    created_by: NotRequired[ReadOnly[str | None]]
    updated_at: NotRequired[ReadOnly[datetime | None]]
    updated_by: NotRequired[ReadOnly[str | None]]


class MCPToolsetRow(Protocol):
    """A row of the toolset table, as the prisma client returns it."""

    def model_dump(self) -> MCPToolsetRowData: ...


class MCPToolsetTable(Protocol):
    """The prisma table actions this module runs against the toolset table."""

    async def create(self, data: Mapping[str, object]) -> MCPToolsetRow: ...

    async def find_unique(self, where: Mapping[str, object]) -> MCPToolsetRow | None: ...

    async def find_first(self, where: Mapping[str, object]) -> MCPToolsetRow | None: ...

    async def find_many(self, where: Mapping[str, object]) -> Sequence[MCPToolsetRow]: ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> MCPToolsetRow | None: ...

    async def delete(self, where: Mapping[str, object]) -> MCPToolsetRow | None: ...


def _toolset_table(prisma_client: PrismaClient, *, use_writer: bool = False) -> MCPToolsetTable:
    """The toolset table actions of the prisma client."""
    return MCPToolsetRepository(prisma_client, use_writer=use_writer or strict_cache_refill()).table


def _toolset_from_row(row: MCPToolsetRow) -> MCPToolset:
    data: Final = row.model_dump()
    tools: Final = data.get("tools") or []
    resolved: Final[MCPToolsetFields] = {
        **data,
        "tools": json.loads(tools) if isinstance(tools, str) else tools,
    }
    return MCPToolset(**resolved)


async def create_mcp_toolset(
    prisma_client: PrismaClient,
    data: NewMCPToolsetRequest,
    touched_by: str,
) -> MCPToolset:
    data_dict: Final = data.model_dump(exclude_none=True)
    data_dict["toolset_id"] = str(uuid.uuid4())
    data_dict["tools"] = json.dumps(data_dict.get("tools", []))
    data_dict["created_by"] = touched_by
    data_dict["updated_by"] = touched_by
    row: Final = await _toolset_table(prisma_client).create(data=data_dict)
    return _toolset_from_row(row)


async def get_mcp_toolset(
    prisma_client: PrismaClient,
    toolset_id: str,
) -> MCPToolset | None:
    row: Final = await database_rows.McpToolsetRowsRepository(prisma_client).record_by_toolset_id(toolset_id)
    if row is None:
        return None
    return _toolset_from_row(row)


async def list_mcp_toolsets(
    prisma_client: PrismaClient,
    toolset_ids: Sequence[str] | None = None,
    *,
    use_writer: bool = False,
) -> Sequence[MCPToolset]:
    strict_writer: Final = use_writer or strict_cache_refill()
    try:
        where: Final[Mapping[str, object]] = {} if toolset_ids is None else {"toolset_id": {"in": toolset_ids}}
        rows: Final = await _toolset_table(prisma_client, use_writer=strict_writer).find_many(where=where)
        return [_toolset_from_row(r) for r in rows]
    except Exception as e:
        if strict_writer:
            raise
        verbose_proxy_logger.warning("litellm.proxy.mcp_server.toolset_db::list_mcp_toolsets - %s", e)
        return []


async def get_mcp_toolset_by_name(
    prisma_client: PrismaClient,
    toolset_name: str,
) -> MCPToolset | None:
    row: Final = await database_rows.McpToolsetRowsRepository(prisma_client).first_record_by_toolset_name(toolset_name)
    if row is None:
        return None
    return _toolset_from_row(row)


def _set_fields(data: UpdateMCPToolsetRequest) -> Mapping[str, object]:
    return data.model_dump(exclude_unset=True)


@dataclass(frozen=True, slots=True)
class _SnapshotUnavailable:
    error_type: str


async def _update_with_snapshot(
    prisma_client: PrismaClient,
    toolset_id: str,
    changes: Mapping[str, object],
    snapshot_before: Callable[[MCPToolset], None] | None,
    check_before: Callable[[MCPToolset], None] | None,
) -> MCPToolsetRow | _SnapshotUnavailable | None:
    """Locks the row first, so the snapshot and the check see what this write replaces and not another writer's
    starting point. With a check, a failure is raised and nothing is written."""
    where: Final = {"toolset_id": toolset_id}
    writing = False  # rebind-ok: the fallback is safe only until the first write attempt
    try:
        async with prisma_client.tx(max_wait=_WRITE_MAX_WAIT, timeout=_WRITE_TIMEOUT) as tx:
            table: Final[MCPToolsetTable] = getattr(tx, MCPToolsetRepository.table_name)
            await tx.execute_raw(
                'SELECT toolset_id FROM "LiteLLM_MCPToolsetTable" WHERE toolset_id = $1 FOR UPDATE', toolset_id
            )
            before: Final = await table.find_unique(where=where)
            if before is not None:
                stored: Final = _toolset_from_row(before)
                if check_before is not None:
                    check_before(stored)
                if snapshot_before is not None:
                    snapshot_before(stored)
            writing = True  # rebind-ok: an update or commit failure must propagate without a second write
            return await table.update(where=where, data=changes)
    except Exception as error:
        if writing or check_before is not None:
            raise
        return _SnapshotUnavailable(type(error).__name__)


async def update_mcp_toolset(
    prisma_client: PrismaClient,
    data: UpdateMCPToolsetRequest,
    touched_by: str,
    *,
    snapshot_before: Callable[[MCPToolset], None] | None = None,
    check_before: Callable[[MCPToolset], None] | None = None,
) -> MCPToolset | None:
    """A partial update: absent keeps, null clears. A toolset always has a name and a
    tool list, so a null ``toolset_name`` or ``tools`` is a no-op rather than a clear;
    emptying the tool selection is an explicit ``[]``, which cannot be mistaken for a
    caller that left the field out."""
    data_dict: Final = dict(
        (
            (field, json.dumps(value) if field == "tools" else value)
            for field, value in _set_fields(data).items()
            if field != "toolset_id" and (field not in ("toolset_name", "tools") or value is not None)
        ),
        updated_by=touched_by,
    )
    try:
        if snapshot_before is not None or check_before is not None:
            saved: Final = await _update_with_snapshot(
                prisma_client, data.toolset_id, data_dict, snapshot_before, check_before
            )
            if not isinstance(saved, _SnapshotUnavailable):
                return _toolset_from_row(saved) if saved is not None else None
            verbose_proxy_logger.warning(
                "Cannot snapshot MCP toolset %s for audit: %s", data.toolset_id, saved.error_type
            )
        row: Final = await _toolset_table(prisma_client).update(
            where={"toolset_id": data.toolset_id},
            data=data_dict,
        )
    except Exception as e:
        from prisma.errors import RecordNotFoundError

        if isinstance(e, RecordNotFoundError):
            return None
        raise
    return _toolset_from_row(row) if row is not None else None


async def delete_mcp_toolset(
    prisma_client: PrismaClient,
    toolset_id: str,
) -> MCPToolset | None:
    try:
        row: Final = await database_rows.McpToolsetRowsRepository(prisma_client).delete_by_toolset_id(toolset_id)
    except Exception as e:
        from prisma.errors import RecordNotFoundError

        if isinstance(e, RecordNotFoundError):
            return None
        raise
    return _toolset_from_row(row) if row is not None else None
