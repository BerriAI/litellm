from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.management_helpers.access_group_member_sync import (
    sync_access_groups_for_deleted_agent,
    sync_access_groups_for_deleted_mcp_server,
)

_INVALIDATE = "litellm.proxy.management_helpers.access_group_member_sync.invalidate_access_group_caches"


def _prisma_client(touched_group_ids: tuple[str, ...]):
    inner = MagicMock(name="prisma")
    inner.query_raw = AsyncMock(return_value=[{"access_group_id": group_id} for group_id in touched_group_ids])
    return SimpleNamespace(db=PrismaWrapper(original_prisma=inner, iam_token_db_auth=False)), inner


@pytest.mark.asyncio
async def test_deleted_agent_is_removed_from_groups_and_their_cached_copies_are_evicted():
    prisma_client, inner = _prisma_client(("ag-1", "ag-2"))

    with patch(_INVALIDATE, new=AsyncMock()) as invalidate:
        await sync_access_groups_for_deleted_agent(prisma_client, agent_id="agent-1")

    (update_call,) = inner.query_raw.await_args_list
    assert 'array_remove("access_agent_ids", $1)' in update_call.args[0]
    assert update_call.args[1:] == ("agent-1",)
    invalidate.assert_awaited_once_with(("ag-1", "ag-2"))


@pytest.mark.asyncio
async def test_deleted_mcp_server_loses_its_group_membership_and_tool_permissions_together():
    prisma_client, inner = _prisma_client(("ag-1",))

    with patch(_INVALIDATE, new=AsyncMock()) as invalidate:
        await sync_access_groups_for_deleted_mcp_server(prisma_client, server_id="server-1")

    (update_call,) = inner.query_raw.await_args_list
    assert 'array_remove("access_mcp_server_ids", $1)' in update_call.args[0]
    assert '"mcp_tool_permissions" - $1' in update_call.args[0]
    assert update_call.args[1:] == ("server-1",)
    invalidate.assert_awaited_once_with(("ag-1",))
