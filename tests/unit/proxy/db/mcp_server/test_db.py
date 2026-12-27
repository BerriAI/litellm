from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.mcp_server.db import approve_mcp_server, reject_mcp_server

pytestmark = pytest.mark.usefixtures("row_stores")


def _prisma_client_returning(team_record: object) -> MagicMock:
    prisma_client = MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_record)
    return prisma_client


def _prisma_client_with_missing_mcp_server_row() -> MagicMock:
    prisma_client = MagicMock()
    prisma_client.db.litellm_mcpservertable.update = AsyncMock(return_value=None)
    return prisma_client


@pytest.mark.asyncio
async def test_approve_mcp_server_raises_value_error_when_row_missing():
    prisma_client = _prisma_client_with_missing_mcp_server_row()

    with pytest.raises(ValueError, match=r"^MCP server not found, passed server_id=server-gone$"):
        await approve_mcp_server(prisma_client, "server-gone", touched_by="admin")


@pytest.mark.asyncio
async def test_reject_mcp_server_raises_value_error_when_row_missing():
    prisma_client = _prisma_client_with_missing_mcp_server_row()

    with pytest.raises(ValueError, match=r"^MCP server not found, passed server_id=server-gone$"):
        await reject_mcp_server(
            prisma_client,
            "server-gone",
            touched_by="admin",
            review_notes="spam",
        )
