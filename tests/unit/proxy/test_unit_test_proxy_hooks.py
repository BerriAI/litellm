import asyncio
from unittest.mock import Mock, patch, AsyncMock
import pytest
from fastapi import Request
from litellm.proxy.utils import get_redoc_url, get_docs_url
from datetime import datetime

import litellm


@pytest.mark.asyncio
async def test_disable_spend_logs():
    """
    With disable_spend_logs and the ledger on, the request is queued only for its charge, flagged so no SpendLogs row is written
    """
    # Mock the necessary components

    mock_prisma_client = Mock()
    mock_prisma_client.spend_log_transactions = []
    # Add lock for spend_log_transactions (matches real PrismaClient)
    mock_prisma_client._spend_log_transactions_lock = asyncio.Lock()

    with (
        patch("litellm.proxy.proxy_server.disable_spend_logs", True),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch.dict("litellm.proxy.proxy_server.general_settings", {"use_spend_logs_ledger": True}),
    ):
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter

        db_spend_update_writer = DBSpendUpdateWriter()

        # Call update_database with disable_spend_logs=True
        await db_spend_update_writer.update_database(
            token="fake-token",
            response_cost=0.1,
            user_id="user123",
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
            end_user_id="end_user_id",
            team_id="team_id",
            org_id="org_id",
            kwargs={},
        )
        assert [row["accounting_log_disabled"] for row in mock_prisma_client.spend_log_transactions] == [True]
