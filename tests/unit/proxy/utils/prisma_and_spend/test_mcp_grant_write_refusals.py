import asyncio
from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from litellm.proxy.utils import PrismaClient


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("55P03", 409),
        ("57014", 409),
        ("40001", 409),
        ("40P01", 409),
        ("23503", 400),
        ("P2003", 400),
        ("P2028", 503),
        ("08P01", 503),
        ("25006", 503),
        ("53100", 503),
        ("42703", 500),
        ("42P01", 500),
        ("42501", 500),
    ],
)
async def test_grant_write_refusals(prisma_client: PrismaClient, code: str, expected: int) -> None:
    from prisma.errors import DataError

    from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import grant_transaction

    failure: Final = DataError(
        {"user_facing_error": {"error_code": code if code.startswith("P") else "P2010", "meta": {"code": code}}}
    )
    writer: Final = MagicMock()
    writer.tx.side_effect = failure

    async def refused(data: Mapping[str, object]) -> None:
        async with grant_transaction(writer_client):
            pytest.fail("a refused transaction cannot run a write")

    writer_client: Final = MagicMock(writer_db=writer)
    insert: Final = AsyncMock(side_effect=refused)
    with pytest.raises(HTTPException) as caught:
        await prisma_client.insert_data(data={"token": "test-grant"}, table_name="key", key_writer=insert)
    assert caught.value.status_code == expected
    assert bool((caught.value.headers or {}).get("Retry-After")) == (expected == 503)
    insert.assert_awaited_once()
    await asyncio.sleep(0)
    assert prisma_client.proxy_logging_obj.failure_handler.call_count == int(expected >= 500)
