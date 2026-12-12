import os
from collections.abc import AsyncIterator
from typing import Final
from uuid import uuid4

import pytest
import pytest_asyncio

from litellm.chat.models import ChatDraft, ChatPatch, ChatSummary, Message, StoredTurn, TextPart
from litellm.chat.stores import _Mutation, _State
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
            FROM "LiteLLM_ChatUIMessage" m WHERE conversation_id = %s ORDER BY m.seq"""
        for turn in (1, 2):
            user: Final = Message(id=f"prompt-{turn}", role="user", parts=(TextPart(text=f"Question {turn}"),))
            assistant: Final = Message(id=f"answer-{turn}", role="assistant", parts=(TextPart(text=f"Answer {turn}"),))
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
    async def client(self) -> AsyncIterator[PrismaClient]:
        client: Final = PrismaClient(os.environ["DATABASE_URL"], proxy_logging_obj)
        await client.connect()
        try:
            yield client
        finally:
            await client.disconnect()

    async def test_deleting_a_user_deletes_their_chats_so_a_recreated_user_starts_empty(
        self, client: PrismaClient
    ) -> None:
        user_id: Final = uuid4().hex
        insert: Final = 'INSERT INTO "LiteLLM_UserTable" (user_id, updated_at) VALUES ($1, CURRENT_TIMESTAMP)'
        delete: Final = 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = $1'
        db: Final = client.writer_db
        store: Final = PrismaChatStore(client)
        other_owner: Final = uuid4().hex
        await db.execute_raw(insert, user_id)
        try:
            old_owner: Final = await store.user_owner(user_id)
            assert old_owner is not None
            old_chat: Final = await store.create_chat(old_owner, ChatDraft(default_model="model"))
            other_chat: Final = await store.create_chat(other_owner, ChatDraft(default_model="model"))
            await db.execute_raw(delete, user_id)
            await store.delete_for_principals(user_ids=(user_id,))
            await db.execute_raw(insert, user_id)
            new_owner: Final = await store.user_owner(user_id)
            assert new_owner is not None and new_owner == old_owner
            assert await store.load(new_owner, old_chat.id) is None
            assert (await store.list_chats(new_owner)).items == ()
            assert await store.load(other_owner, other_chat.id) is not None
        finally:
            await db.execute_raw(delete, user_id)
            await db.execute_raw('DELETE FROM "LiteLLM_ChatUIConversation" WHERE owner = $1', other_owner)

    async def test_user_owner_is_none_for_an_unknown_user(self, client: PrismaClient) -> None:
        assert await PrismaChatStore(client).user_owner(uuid4().hex) is None

    async def test_rename_and_delete_do_not_deserialize_message_rows(self, client: PrismaClient) -> None:
        store: Final = PrismaChatStore(client)
        owner: Final = uuid4().hex
        chat: Final = await store.create_chat(owner, ChatDraft(default_model="model"))
        db: Final = client.writer_db
        try:
            await db.execute_raw(
                """INSERT INTO "LiteLLM_ChatUIMessage" (conversation_id, seq, id, role, parts, status)
                   VALUES ($1, 1, 'message', 'user', '{}'::jsonb, 'complete')""",
                chat.id,
            )
            renamed: Final = await store.update_chat_metadata(owner, chat.id, ChatPatch(title="Renamed"))
            assert renamed.title == "Renamed"
            assert (await store.list_chats(owner)).items[0].title == "Renamed"
            await store.delete_chat(owner, chat.id)
            assert (await store.list_chats(owner)).items == ()
        finally:
            await db.execute_raw('DELETE FROM "LiteLLM_ChatUIConversation" WHERE id = $1', chat.id)

    @pytest_asyncio.fixture(loop_scope="function")
    async def store(self, client: PrismaClient) -> AsyncIterator[PrismaChatStore]:
        owner_prefix: Final = uuid4().hex

        class IsolatedStore(PrismaChatStore):
            async def _mutate(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
                return await super()._mutate(owner_prefix + owner, chat_id, mutate)

            async def _mutate_metadata(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
                return await super()._mutate_metadata(owner_prefix + owner, chat_id, mutate)

            async def _read(self, owner: str, chat_id: str) -> _State | None:
                return await super()._read(owner_prefix + owner, chat_id)

            async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
                return await super()._list(owner_prefix + owner, cursor, limit)

        try:
            yield IsolatedStore(client)
        finally:
            await client.writer_db.execute_raw(
                'DELETE FROM "LiteLLM_ChatUIConversation" WHERE owner IN ($1, $2)',
                owner_prefix + "owner",
                owner_prefix + "other",
            )
