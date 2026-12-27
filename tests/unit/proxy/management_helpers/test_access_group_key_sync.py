from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.proxy.management_helpers.access_group_key_sync import (
    sync_key_access_group_membership,
    sync_key_regeneration_access_group_membership,
)

pytestmark = pytest.mark.usefixtures("row_stores")


def _routed_prisma_client(writer_unavailable: bool = False):
    writer_inner = MagicMock(name="writer_prisma")
    reader_inner = MagicMock(name="reader_prisma")
    writer_inner.query_raw = AsyncMock(return_value=[])
    reader_inner.query_raw = AsyncMock(side_effect=RuntimeError("cannot execute UPDATE in a read-only transaction"))
    writer = PrismaWrapper(original_prisma=writer_inner, iam_token_db_auth=False)
    reader = PrismaWrapper(original_prisma=reader_inner, iam_token_db_auth=False)
    routing = RoutingPrismaWrapper(writer=writer, reader=reader)
    routing._writer_unavailable = writer_unavailable
    return SimpleNamespace(db=routing), writer_inner, reader_inner


@pytest.mark.asyncio
async def test_regeneration_repoint_update_runs_on_the_writer():
    prisma_client, writer_inner, reader_inner = _routed_prisma_client()

    await sync_key_regeneration_access_group_membership(
        prisma_client=prisma_client,
        previous_key_token="old-token",
        new_key_token="new-token",
        data=None,
        existing_key_row=MagicMock(),
    )

    writer_inner.query_raw.assert_awaited_once()
    assert 'UPDATE "LiteLLM_AccessGroupTable"' in writer_inner.query_raw.await_args.args[0]
    reader_inner.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_regeneration_repoint_update_stays_on_the_writer_while_writer_flagged_unavailable():
    prisma_client, writer_inner, reader_inner = _routed_prisma_client(writer_unavailable=True)

    await sync_key_regeneration_access_group_membership(
        prisma_client=prisma_client,
        previous_key_token="old-token",
        new_key_token="new-token",
        data=None,
        existing_key_row=MagicMock(),
    )

    writer_inner.query_raw.assert_awaited_once()
    assert 'UPDATE "LiteLLM_AccessGroupTable"' in writer_inner.query_raw.await_args.args[0]
    assert writer_inner.query_raw.await_args.args[1:] == ("old-token", "new-token")
    reader_inner.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_membership_attach_and_detach_updates_stay_on_the_writer_while_writer_flagged_unavailable():
    prisma_client, writer_inner, reader_inner = _routed_prisma_client(writer_unavailable=True)

    await sync_key_access_group_membership(
        prisma_client=prisma_client,
        key_token="token",
        previous_access_group_ids=["ag-old"],
        updated_access_group_ids=["ag-new"],
    )

    assert writer_inner.query_raw.await_count == 2
    reader_inner.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_membership_attach_and_detach_updates_run_on_the_writer():
    prisma_client, writer_inner, reader_inner = _routed_prisma_client()

    await sync_key_access_group_membership(
        prisma_client=prisma_client,
        key_token="token",
        previous_access_group_ids=["ag-old"],
        updated_access_group_ids=["ag-new"],
    )

    assert writer_inner.query_raw.await_count == 2
    assert all('UPDATE "LiteLLM_AccessGroupTable"' in call.args[0] for call in writer_inner.query_raw.await_args_list)
    reader_inner.query_raw.assert_not_awaited()
