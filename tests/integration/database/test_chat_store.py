import os
from collections.abc import AsyncIterator
from typing import Final
from uuid import uuid4

import pytest
import pytest_asyncio

from litellm.chat.models import ChatSummary
from litellm.proxy.chat_store import PrismaChatStore
from litellm.proxy.proxy_server import proxy_logging_obj
from litellm.proxy.utils import PrismaClient
from tests.unit.chat.test_stores import ChatStoreConformance


@pytest.mark.asyncio
class TestPrismaChatStore(ChatStoreConformance):
    @pytest_asyncio.fixture(loop_scope="function")
    async def store(self) -> AsyncIterator[PrismaChatStore]:
        client: Final = PrismaClient(os.environ["DATABASE_URL"], proxy_logging_obj)
        await client.connect()
        owner_prefix: Final = uuid4().hex

        class IsolatedStore(PrismaChatStore):
            async def _mutate(self, owner: str, chat_id: str, mutate):
                return await super()._mutate(owner_prefix + owner, chat_id, mutate)

            async def _read(self, owner: str, chat_id: str):
                return await super()._read(owner_prefix + owner, chat_id)

            async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
                return await super()._list(owner_prefix + owner, cursor, limit)

        try:
            yield IsolatedStore(client)
        finally:
            await client.writer_db.execute_raw(
                'DELETE FROM "LiteLLM_ChatConversation" WHERE owner IN ($1, $2)',
                owner_prefix + "owner",
                owner_prefix + "other",
            )
            await client.disconnect()
