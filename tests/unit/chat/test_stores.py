import asyncio
import os
import sqlite3
import stat
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from litellm.chat.models import (
    ChatDraft,
    ChatPatch,
    ChatSummary,
    Message,
    StoredTurn,
    TextPart,
    TurnRequest,
    TurnReservation,
)
from litellm.chat.stores import ChatNotFound, ChatStore, InMemoryChatStore, SQLiteChatStore, TurnConflict


class ChatStoreConformance:
    async def test_abandoned_turn_allows_send_and_delete_after_lease(
        self, store: ChatStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.chat import stores

        now = datetime(2026, 1, 1, tzinfo=UTC)
        monkeypatch.setattr(stores, "_now", lambda: now)
        chat = await store.create_chat("owner", ChatDraft(default_model="default"))
        delete_chat = await store.create_chat("owner", ChatDraft(default_model="default"))
        request = TurnRequest(message_id="prompt", text="Hello")
        abandoned = await store.begin_turn("owner", chat.id, request=request)
        await store.begin_turn("owner", delete_chat.id, request=request)
        with pytest.raises(TurnConflict, match="active turn"):
            await store.delete_chat("owner", delete_chat.id)

        now += timedelta(hours=2)
        replacement = await store.begin_turn("owner", chat.id, request=request)
        assert replacement.id != abandoned.id
        turn = StoredTurn(status="complete", assistant=Message(id="answer", role="assistant", parts=()))
        with pytest.raises(TurnConflict, match="no longer active"):
            await store.commit_turn("owner", chat.id, reservation=abandoned, turn=turn)
        committed = await store.commit_turn("owner", chat.id, reservation=replacement, turn=turn)
        assert [message.id for message in committed.messages] == ["prompt", "answer"]
        await store.delete_chat("owner", delete_chat.id)
        assert await store.load("owner", delete_chat.id) is None

    async def test_load_and_save_without_reservation(self, store: ChatStore) -> None:
        chat = await store.create_chat("owner", ChatDraft(default_model="default"))
        user = Message(id="prompt", role="user", parts=(TextPart(text="Hello"),))
        assistant = Message(id="answer", role="assistant", parts=(TextPart(text="Hi"),))
        await store.save_turn("owner", chat.id, StoredTurn(status="complete", user=user, assistant=assistant))
        restored = await store.load("owner", chat.id)
        assert restored is not None
        assert [(message.id, message.status) for message in restored.messages] == [
            ("prompt", "complete"),
            ("answer", "complete"),
        ]
        assert await store.load("other", chat.id) is None

    async def test_owner_scope_pagination_patch_and_delete(self, store: ChatStore) -> None:
        draft = ChatDraft(default_model="default")
        first = await store.create_chat("owner", draft)
        second = await store.create_chat("owner", draft)
        other = await store.create_chat("other", draft)
        page = await store.list_chats("owner", cursor=None, limit=1)
        assert page.next_cursor == page.items[0].id
        tail = await store.list_chats("owner", cursor=page.next_cursor, limit=1)
        assert tail.next_cursor is None
        assert {item.id for item in page.items + tail.items} == {first.id, second.id}
        assert await store.get_chat("owner", other.id) is None
        with pytest.raises(ChatNotFound):
            await store.delete_chat("owner", other.id)
        changed = await store.update_chat("owner", first.id, ChatPatch(title="Renamed", pinned=True))
        assert (changed.title, changed.pinned, changed.default_model) == ("Renamed", True, "default")
        await store.delete_chat("owner", first.id)
        assert await store.get_chat("owner", first.id) is None

    @pytest.mark.parametrize("initial_title", ["New chat", "Custom title"])
    async def test_first_user_message_titles_default_conversations(self, store: ChatStore, initial_title: str) -> None:
        chat = await store.create_chat("owner", ChatDraft(title=initial_title, a2a_agent_id="agent"))
        expected = f"First prompt {'x' * 52}" if initial_title == "New chat" else initial_title
        for i, text in enumerate((f" \tFirst\n   prompt {'x' * 75}", "Second prompt")):
            reservation = await store.begin_turn(
                "owner", chat.id, request=TurnRequest(message_id=f"prompt-{i}", text=text)
            )
            await store.commit_turn(
                "owner",
                chat.id,
                reservation=reservation,
                turn=StoredTurn(status="complete", assistant=Message(id=f"answer-{i}", role="assistant", parts=())),
            )
        restored = await store.load("owner", chat.id)
        assert restored is not None
        assert restored.title == expected
        page = await store.list_chats("owner", cursor=None, limit=50)
        assert [item.title for item in page.items] == [expected]

    async def test_reservation_is_exclusive_and_commit_consumes_message_id(self, store: ChatStore) -> None:
        chat = await store.create_chat("owner", ChatDraft(default_model="default"))
        request = TurnRequest(message_id="prompt", text="Hello")
        outcomes = await asyncio.gather(
            store.begin_turn("owner", chat.id, request=request),
            store.begin_turn("owner", chat.id, request=request),
            return_exceptions=True,
        )
        reservations = [outcome for outcome in outcomes if isinstance(outcome, TurnReservation)]
        assert len(reservations) == 1
        assert sum(isinstance(outcome, TurnConflict) for outcome in outcomes) == 1
        reservation = reservations[0]
        await store.update_chat("owner", chat.id, ChatPatch(default_model="new"))
        assert reservation.requested_model == "default"
        assistant = Message(id="answer", role="assistant", parts=(TextPart(text="Hi"),))
        committed = await store.commit_turn(
            "owner", chat.id, reservation=reservation, turn=StoredTurn(status="complete", assistant=assistant)
        )
        assert committed.default_model == "new"
        assert [(message.id, message.role) for message in committed.messages] == [
            ("prompt", "user"),
            ("answer", "assistant"),
        ]
        with pytest.raises(TurnConflict, match="already been used"):
            await store.begin_turn("owner", chat.id, request=request)


@pytest.mark.asyncio
class TestMemoryStore(ChatStoreConformance):
    @pytest.fixture
    def store(self) -> ChatStore:
        return InMemoryChatStore()


@pytest.mark.asyncio
class TestSQLiteStore(ChatStoreConformance):
    @pytest.fixture
    def store(self, tmp_path: Path) -> ChatStore:
        return SQLiteChatStore(tmp_path / "chats.db")

    async def test_delete_overwrites_transcript_content(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "chats.db"
        connect = sqlite3.connect

        def connect_with_secure_delete_disabled(db: Path) -> sqlite3.Connection:
            connection = connect(db)
            connection.execute("PRAGMA secure_delete = OFF")
            return connection

        monkeypatch.setattr(sqlite3, "connect", connect_with_secure_delete_disabled)
        store = SQLiteChatStore(path)
        chat = await store.create_chat("owner", ChatDraft(default_model="default"))
        request = TurnRequest(message_id="prompt", text="Distinct transcript content")
        reservation = await store.begin_turn("owner", chat.id, request=request)
        assistant = Message(id="answer", role="assistant", parts=(TextPart(text="Hi"),))
        await store.commit_turn(
            "owner", chat.id, reservation=reservation, turn=StoredTurn(status="complete", assistant=assistant)
        )
        assert request.text.encode() in path.read_bytes()

        await store.delete_chat("owner", chat.id)

        assert request.text.encode() not in path.read_bytes()

    async def test_listing_does_not_deserialize_the_transcript(self, tmp_path: Path) -> None:
        path = tmp_path / "chats.db"
        store = SQLiteChatStore(path)
        chat = await store.create_chat("owner", ChatDraft(default_model="default"))
        await store.update_chat("owner", chat.id, ChatPatch(title="Renamed", pinned=True, archived=True))
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(
                "UPDATE litellm_chats SET state = json_set(state, '$.chat.messages', 'invalid transcript')"
            )

        page = await store.list_chats("owner")

        assert page.items == (
            ChatSummary(id=chat.id, title="Renamed", default_model="default", pinned=True, archived=True),
        )

    async def test_reservation_survives_a_new_instance(self, tmp_path: Path) -> None:
        path = tmp_path / "durable.db"
        store = SQLiteChatStore(path)
        chat = await store.create_chat("owner", ChatDraft(default_model="default"))
        request = TurnRequest(message_id="prompt", text="Hello")
        await store.begin_turn("owner", chat.id, request=request)
        with pytest.raises(TurnConflict, match="active turn"):
            await SQLiteChatStore(path).begin_turn("owner", chat.id, request=request)

    @pytest.mark.skipif(os.name != "posix", reason="requires POSIX file permissions")
    @pytest.mark.parametrize("existing_mode", [None, 0o640])
    async def test_database_permissions(self, tmp_path: Path, existing_mode: int | None) -> None:
        path = tmp_path / "private.db"
        if existing_mode is not None:
            path.touch()
            path.chmod(existing_mode)

        await SQLiteChatStore(path).create_chat("owner", ChatDraft(default_model="default"))

        assert stat.S_IMODE(path.stat().st_mode) == (0o600 if existing_mode is None else existing_mode)
