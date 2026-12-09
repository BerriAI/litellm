import os
from collections.abc import AsyncIterator
from typing import Final
from uuid import uuid4

import pytest
import pytest_asyncio

from litellm.chat.models import ChatDraft, ChatSummary, Message, StoredTurn, TextPart
from litellm.proxy.chat_store import PrismaChatStore
from litellm.proxy.proxy_server import proxy_logging_obj
from litellm.proxy.utils import PrismaClient
from tests.unit.chat.test_stores import ChatStoreConformance


@pytest.mark.asyncio
class TestPrismaChatStore(ChatStoreConformance):
    async def test_messages_append_and_cascade_on_conversation_delete(self, store: PrismaChatStore) -> None:
        from tests.integration._support.database import read_rows

        chat: Final = await store.create_chat("owner", ChatDraft(a2a_agent_id="agent"))
        query: Final = """SELECT m.seq, m.role, m.parts, m.xmin::text AS version
            FROM "LiteLLM_ChatMessage" m WHERE conversation_id = %s ORDER BY m.seq"""
        for turn in (1, 2):
            user = Message(id=f"prompt-{turn}", role="user", parts=(TextPart(text=f"Question {turn}"),))
            assistant = Message(id=f"answer-{turn}", role="assistant", parts=(TextPart(text=f"Answer {turn}"),))
            await store.save_turn(
                "owner",
                chat.id,
                StoredTurn(
                    status="complete", user=user, assistant=assistant, a2a_context_id="context", a2a_task_id="task"
                ),
            )
            if turn == 1:
                first_rows = read_rows(query, (chat.id,))
        rows: Final = read_rows(query, (chat.id,))
        assert len(rows) == 4
        assert rows[:2] == first_rows
        assert [(row["seq"], row["role"]) for row in rows] == [
            (1, "user"),
            (2, "assistant"),
            (3, "user"),
            (4, "assistant"),
        ]
        restored: Final = await store.load("owner", chat.id)
        assert restored is not None
        assert (restored.a2a_context_id, restored.a2a_task_id) == ("context", "task")
        await store.delete_chat("owner", chat.id)
        assert read_rows(query, (chat.id,)) == []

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
