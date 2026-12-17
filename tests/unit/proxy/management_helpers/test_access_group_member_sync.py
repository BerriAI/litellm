from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.management_helpers.access_group_member_sync import (
    drop_agent_from_access_groups,
    drop_mcp_server_from_access_groups,
)


def _executor_touching(groups_by_member: dict[str, tuple[str, ...]]) -> MagicMock:
    async def query_raw(_sql: str, member_id: str) -> list[dict[str, str]]:
        return [{"access_group_id": group_id} for group_id in groups_by_member.get(member_id, ())]

    executor: Final = MagicMock(name="prisma")
    executor.query_raw = AsyncMock(side_effect=query_raw)
    return executor


@pytest.mark.asyncio
async def test_dropping_an_agent_reports_the_groups_that_listed_it():
    executor: Final = _executor_touching({"agent-1": ("ag-1", "ag-2")})

    assert await drop_agent_from_access_groups(executor, "agent-1") == ("ag-1", "ag-2")
    assert await drop_agent_from_access_groups(executor, "agent-unlisted") == ()


@pytest.mark.asyncio
async def test_dropping_an_mcp_server_reports_each_group_that_listed_any_of_its_identifiers_once():
    executor: Final = _executor_touching({"server-1": ("ag-1", "ag-2"), "docs-alias": ("ag-2", "ag-3")})
    prisma_client: Final = SimpleNamespace(db=PrismaWrapper(original_prisma=executor, iam_token_db_auth=False))

    touched: Final = await drop_mcp_server_from_access_groups(prisma_client, ("server-1", "docs-alias"))

    assert touched == ("ag-1", "ag-2", "ag-3")
