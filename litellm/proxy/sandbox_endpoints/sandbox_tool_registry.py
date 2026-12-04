"""
Stores sandbox tools (a name mapped to a sandbox provider, its credentials, and its fallbacks) in the DB.
"""

from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from typing import Final, Protocol

from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy.db.exception_handler import call_with_db_reconnect_retry
from litellm.proxy.search_endpoints.search_tool_registry import (
    decrypt_search_tool_litellm_params,
    encrypt_search_tool_litellm_params,
)
from litellm.proxy.utils import PrismaClient
from litellm.repositories.table_repositories import SandboxToolsRepository


class SandboxToolLiteLLMParams(TypedDict):
    sandbox_provider: ReadOnly[str]
    api_key: ReadOnly[NotRequired[str | None]]
    api_base: ReadOnly[NotRequired[str | None]]
    fallbacks: ReadOnly[NotRequired[Sequence[str]]]


class SandboxToolInfo(TypedDict, total=False):
    description: ReadOnly[str]


class SandboxTool(TypedDict):
    sandbox_tool_name: ReadOnly[str]
    litellm_params: ReadOnly[SandboxToolLiteLLMParams]
    sandbox_tool_info: ReadOnly[NotRequired[SandboxToolInfo | None]]
    sandbox_tool_id: ReadOnly[NotRequired[str]]
    created_at: ReadOnly[NotRequired[str]]
    updated_at: ReadOnly[NotRequired[str]]


class _SandboxToolRecord(Protocol):
    sandbox_tool_id: str
    sandbox_tool_name: str
    created_at: datetime
    updated_at: datetime

    def __iter__(self) -> Iterator[tuple[str, object]]: ...


class _SandboxToolTableClient(Protocol):
    async def create(self, data: Mapping[str, object]) -> _SandboxToolRecord: ...

    async def find_unique(self, where: Mapping[str, object]) -> _SandboxToolRecord | None: ...

    async def find_many(self, order: Mapping[str, str] | None = None) -> Sequence[_SandboxToolRecord]: ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> _SandboxToolRecord: ...

    async def delete(self, where: Mapping[str, object]) -> _SandboxToolRecord: ...


class _SandboxToolsRepositoryView(Protocol):
    @property
    def table(self) -> _SandboxToolTableClient: ...


def _table_of(repository: _SandboxToolsRepositoryView) -> _SandboxToolTableClient:
    return repository.table


def _table(prisma_client: PrismaClient) -> _SandboxToolTableClient:
    return _table_of(SandboxToolsRepository(prisma_client))


_STORED_PARAMS: Final = TypeAdapter(Mapping[str, object])
_SANDBOX_TOOL: Final = TypeAdapter(SandboxTool)


def _stored_tool(row: _SandboxToolRecord) -> SandboxTool | None:
    fields: Final = dict(row)
    try:
        return _SANDBOX_TOOL.validate_python(
            {
                "sandbox_tool_id": row.sandbox_tool_id,
                "sandbox_tool_name": row.sandbox_tool_name,
                "litellm_params": decrypt_search_tool_litellm_params(
                    _STORED_PARAMS.validate_python(fields.get("litellm_params"))
                ),
                "sandbox_tool_info": fields.get("sandbox_tool_info"),
                "created_at": row.created_at.isoformat(),
                "updated_at": row.updated_at.isoformat(),
            }
        )
    except ValidationError:
        return None


def _row_data(sandbox_tool: SandboxTool) -> Mapping[str, object]:
    return {
        "sandbox_tool_name": sandbox_tool["sandbox_tool_name"],
        "litellm_params": safe_dumps(encrypt_search_tool_litellm_params(sandbox_tool["litellm_params"])),
        "sandbox_tool_info": safe_dumps(sandbox_tool.get("sandbox_tool_info") or {}),
        "updated_at": datetime.now(timezone.utc),
    }


async def add_sandbox_tool_to_db(sandbox_tool: SandboxTool, prisma_client: PrismaClient) -> SandboxTool | None:
    return _stored_tool(await _table(prisma_client).create(data=_row_data(sandbox_tool)))


async def update_sandbox_tool_in_db(
    sandbox_tool_id: str, sandbox_tool: SandboxTool, prisma_client: PrismaClient
) -> SandboxTool | None:
    table: Final = _table(prisma_client)
    where: Final = {"sandbox_tool_id": sandbox_tool_id}
    if await table.find_unique(where=where) is None:
        return None
    return _stored_tool(await table.update(where=where, data=_row_data(sandbox_tool)))


async def delete_sandbox_tool_from_db(sandbox_tool_id: str, prisma_client: PrismaClient) -> bool:
    table: Final = _table(prisma_client)
    where: Final = {"sandbox_tool_id": sandbox_tool_id}
    if await table.find_unique(where=where) is None:
        return False
    await table.delete(where=where)
    return True


async def get_all_sandbox_tools_from_db(prisma_client: PrismaClient) -> tuple[SandboxTool, ...]:
    rows: Final = await call_with_db_reconnect_retry(
        prisma_client,
        lambda: _table(prisma_client).find_many(order={"created_at": "desc"}),
        reason="get_all_sandbox_tools_from_db_lookup_failure",
    )
    return tuple(tool for tool in (_stored_tool(row) for row in rows) if tool is not None)
