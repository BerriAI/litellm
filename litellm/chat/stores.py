import asyncio
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final, Protocol, TypeAlias, runtime_checkable
from uuid import uuid4

from .models import (
    DEFAULT_CHAT_TITLE,
    ChatDraft,
    ChatPage,
    ChatPatch,
    ChatRecord,
    ChatSummary,
    Message,
    Record,
    StoredTurn,
    TextPart,
    TurnRequest,
    TurnReservation,
)


class ChatNotFound(LookupError):
    pass


class TurnConflict(RuntimeError):
    pass


class ChatStore(Protocol):
    async def load(self, owner: str, chat_id: str) -> ChatRecord | None: ...
    async def save_turn(self, owner: str, chat_id: str, turn: StoredTurn) -> None: ...


@runtime_checkable
class ChatCreation(Protocol):
    async def create_chat(self, owner: str, draft: ChatDraft) -> ChatRecord: ...


@runtime_checkable
class ConversationStore(ChatStore, ChatCreation, Protocol):
    async def list_chats(self, owner: str, *, cursor: str | None, limit: int) -> ChatPage: ...
    async def update_chat(self, owner: str, chat_id: str, patch: ChatPatch) -> ChatRecord: ...
    async def delete_chat(self, owner: str, chat_id: str) -> None: ...


@runtime_checkable
class ChatMetadataUpdates(Protocol):
    async def update_chat_metadata(self, owner: str, chat_id: str, patch: ChatPatch) -> ChatRecord: ...


@runtime_checkable
class TurnReservations(Protocol):
    async def begin_turn(self, owner: str, chat_id: str, *, request: TurnRequest) -> TurnReservation: ...
    async def commit_turn(
        self, owner: str, chat_id: str, *, reservation: TurnReservation, turn: StoredTurn
    ) -> ChatRecord: ...


class _State(Record):
    chat: ChatRecord
    active: TurnReservation | None = None


_Mutation: TypeAlias = Callable[[_State | None], _State | None]
_TURN_LEASE: Final = timedelta(hours=1)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _has_active_turn(state: _State) -> bool:
    return state.active is not None and state.active.expires_at is not None and state.active.expires_at > _now()


def _require(state: _State | None) -> _State:
    if state is None:
        raise ChatNotFound("Conversation not found")
    return state


async def create_conversation(store: ChatStore, owner: str, draft: ChatDraft) -> ChatRecord:
    if not isinstance(store, ChatCreation):
        raise NotImplementedError("This store does not create conversations")
    return await store.create_chat(owner, draft)


async def reserve_turn(store: ChatStore, owner: str, chat: ChatRecord, request: TurnRequest) -> TurnReservation:
    if isinstance(store, TurnReservations):
        return await store.begin_turn(owner, chat.id, request=request)
    if any(message.id == request.message_id for message in chat.messages):
        raise TurnConflict("Message id has already been used")
    return TurnReservation(id=uuid4().hex, requested_model=request.model or chat.default_model, request=request)


def _user_message(reservation: TurnReservation, turn: StoredTurn) -> Message:
    return Message(
        id=reservation.request.message_id,
        role="user",
        parts=(TextPart(text=reservation.request.text),),
        status=turn.status,
    )


async def persist_turn(
    store: ChatStore, owner: str, chat_id: str, reservation: TurnReservation, turn: StoredTurn
) -> None:
    if isinstance(store, TurnReservations):
        await store.commit_turn(owner, chat_id, reservation=reservation, turn=turn)
    else:
        await store.save_turn(owner, chat_id, turn.model_copy(update={"user": _user_message(reservation, turn)}))


def _append_turn(chat: ChatRecord, user: Message, turn: StoredTurn) -> _State:
    assistant: Final = turn.assistant.model_copy(update={"status": turn.status})
    title: Final = (
        " ".join(
            " ".join(part.text for part in user.parts if isinstance(part, TextPart) and part.type == "text").split()
        )[:65].rstrip()
        if not chat.messages and chat.title == DEFAULT_CHAT_TITLE
        else ""
    )
    a2a_state: Final = (
        {"a2a_context_id": turn.a2a_context_id, "a2a_task_id": turn.a2a_task_id}
        if chat.a2a_agent_id is not None
        else {}
    )
    return _State(
        chat=chat.model_copy(
            update={
                "title": title or chat.title,
                "messages": (*chat.messages, user, assistant),
                "revision": chat.revision + 1,
                **a2a_state,
            }
        )
    )


class _Store:
    async def _mutate(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        raise NotImplementedError

    async def _mutate_metadata(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        return await self._mutate(owner, chat_id, mutate)

    async def _read(self, owner: str, chat_id: str) -> _State | None:
        raise NotImplementedError

    async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
        raise NotImplementedError

    async def create_chat(self, owner: str, draft: ChatDraft) -> ChatRecord:
        chat: Final = ChatRecord(
            id=uuid4().hex, title=draft.title, default_model=draft.default_model, a2a_agent_id=draft.a2a_agent_id
        )
        await self._mutate(owner, chat.id, lambda _: _State(chat=chat))
        return chat

    async def get_chat(self, owner: str, chat_id: str) -> ChatRecord | None:
        return await self.load(owner, chat_id)

    async def load(self, owner: str, chat_id: str) -> ChatRecord | None:
        state: Final = await self._read(owner, chat_id)
        return state.chat if state else None

    async def save_turn(self, owner: str, chat_id: str, turn: StoredTurn) -> None:
        user: Final = turn.user
        if user is None or user.role != "user":
            raise ValueError("A stored turn requires its user message")

        def save(state: _State | None) -> _State:
            current: Final = _require(state)
            if _has_active_turn(current) or any(message.id == user.id for message in current.chat.messages):
                raise TurnConflict("Conversation already has an active turn or message")
            return _append_turn(current.chat, user, turn)

        await self._mutate(owner, chat_id, save)

    async def list_chats(self, owner: str, *, cursor: str | None = None, limit: int = 50) -> ChatPage:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        summaries: Final = await self._list(owner, cursor or "", limit + 1)
        items: Final = summaries[:limit]
        return ChatPage(items=items, next_cursor=items[-1].id if len(summaries) > limit else None)

    async def update_chat(self, owner: str, chat_id: str, patch: ChatPatch) -> ChatRecord:
        return await self._update_chat(owner, chat_id, patch, metadata_only=False)

    async def update_chat_metadata(self, owner: str, chat_id: str, patch: ChatPatch) -> ChatRecord:
        return await self._update_chat(owner, chat_id, patch, metadata_only=True)

    async def _update_chat(self, owner: str, chat_id: str, patch: ChatPatch, *, metadata_only: bool) -> ChatRecord:
        def update(state: _State | None) -> _State:
            current: Final = _require(state)
            if current.chat.a2a_agent_id is not None and patch.default_model is not None:
                raise TurnConflict("A2A conversations do not support model overrides")
            chat: Final = current.chat.model_copy(update=patch.model_dump(exclude_none=True))
            return _State(chat=chat, active=current.active)

        mutate: Final = self._mutate_metadata if metadata_only else self._mutate
        return _require(await mutate(owner, chat_id, update)).chat

    async def delete_chat(self, owner: str, chat_id: str) -> None:
        def delete(state: _State | None) -> None:
            if _has_active_turn(_require(state)):
                raise TurnConflict("Conversation already has an active turn")

        await self._mutate_metadata(owner, chat_id, delete)

    async def begin_turn(self, owner: str, chat_id: str, *, request: TurnRequest) -> TurnReservation:
        def reserve(state: _State | None) -> _State:
            current: Final = _require(state)
            if _has_active_turn(current):
                raise TurnConflict("Conversation already has an active turn")
            if current.chat.a2a_agent_id is not None and request.model is not None:
                raise TurnConflict("A2A conversations do not support model overrides")
            if any(message.id == request.message_id for message in current.chat.messages):
                raise TurnConflict("Message id has already been used")
            model: Final = current.chat.default_model if request.model is None else request.model
            return _State(
                chat=current.chat,
                active=TurnReservation(
                    id=uuid4().hex, request=request, requested_model=model, expires_at=_now() + _TURN_LEASE
                ),
            )

        active: Final = _require(await self._mutate(owner, chat_id, reserve)).active
        if active is None:
            raise RuntimeError("Store did not reserve the turn")
        return active

    async def commit_turn(
        self, owner: str, chat_id: str, *, reservation: TurnReservation, turn: StoredTurn
    ) -> ChatRecord:
        def commit(state: _State | None) -> _State:
            current: Final = _require(state)
            if current.active != reservation or not _has_active_turn(current):
                raise TurnConflict("Turn reservation is no longer active")
            return _append_turn(current.chat, _user_message(reservation, turn), turn)

        return _require(await self._mutate(owner, chat_id, commit)).chat


class InMemoryChatStore(_Store):
    def __init__(self) -> None:
        self._states: dict[tuple[str, str], _State] = {}  # mutable-ok: in-memory backing state

    async def _mutate(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        key: Final = (owner, chat_id)
        result: Final = mutate(self._states.get(key))
        if result is None:
            self._states.pop(key, None)
        else:
            self._states[key] = result
        return result

    async def _read(self, owner: str, chat_id: str) -> _State | None:
        return self._states.get((owner, chat_id))

    async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
        owned: Final = (key for key in self._states if key[0] == owner)
        keys: Final = sorted(key for key in owned if key[1] > cursor)
        return tuple(
            ChatSummary(
                id=chat.id,
                title=chat.title,
                default_model=chat.default_model,
                a2a_agent_id=chat.a2a_agent_id,
                pinned=chat.pinned,
                archived=chat.archived,
            )
            for chat in (self._states[key].chat for key in keys[:limit])
        )


class SQLiteChatStore(_Store):
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path).absolute()

    def _connect(self) -> sqlite3.Connection:
        try:
            fd: Final = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        return sqlite3.connect(self._path)

    @staticmethod
    def _initialize(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS litellm_chats (owner TEXT, id TEXT, state TEXT NOT NULL, PRIMARY KEY (owner, id))"
        )

    @staticmethod
    def _load(connection: sqlite3.Connection, owner: str, chat_id: str) -> _State | None:
        rows: Final = connection.execute(
            "SELECT state FROM litellm_chats WHERE owner = ? AND id = ?", (owner, chat_id)
        ).fetchall()
        return next(map(_state_from_row, rows), None)

    async def _mutate(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        def transaction() -> _State | None:
            with closing(self._connect()) as connection, connection:
                connection.execute("PRAGMA secure_delete = ON")
                self._initialize(connection)
                connection.execute("BEGIN IMMEDIATE")
                state: Final = mutate(self._load(connection, owner, chat_id))
                if state is None:
                    connection.execute("DELETE FROM litellm_chats WHERE owner = ? AND id = ?", (owner, chat_id))
                else:
                    connection.execute(
                        "INSERT INTO litellm_chats VALUES (?, ?, ?) ON CONFLICT (owner, id) "
                        "DO UPDATE SET state = excluded.state",
                        (owner, chat_id, state.model_dump_json()),
                    )
                return state

        return await asyncio.to_thread(transaction)

    async def _read(self, owner: str, chat_id: str) -> _State | None:
        def read() -> _State | None:
            with closing(self._connect()) as connection:
                self._initialize(connection)
                return self._load(connection, owner, chat_id)

        return await asyncio.to_thread(read)

    async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
        def read() -> tuple[ChatSummary, ...]:
            with closing(self._connect()) as connection:
                self._initialize(connection)
                rows: Final = connection.execute(
                    "SELECT json_object("
                    "'id', id, 'title', json_extract(state, '$.chat.title'), "
                    "'default_model', json_extract(state, '$.chat.default_model'), "
                    "'a2a_agent_id', json_extract(state, '$.chat.a2a_agent_id'), "
                    "'pinned', json_extract(state, '$.chat.pinned'), "
                    "'archived', json_extract(state, '$.chat.archived')) "
                    "FROM litellm_chats WHERE owner = ? AND id > ? ORDER BY id LIMIT ?",
                    (owner, cursor, limit),
                ).fetchall()
                return tuple(map(_summary_from_row, rows))

        return await asyncio.to_thread(read)


def _summary_from_row(row: object) -> ChatSummary:
    match row:
        case (str(payload),):
            return ChatSummary.model_validate_json(payload)
        case _:
            raise TypeError("Expected a SQLite chat summary")


def _state_from_row(row: object) -> _State:
    match row:
        case (str(payload),):
            return _State.model_validate_json(payload)
        case _:
            raise TypeError("Expected a SQLite chat state")
