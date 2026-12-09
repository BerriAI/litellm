import asyncio
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Final, Protocol, TypeAlias
from uuid import uuid4

from .models import (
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
    async def create_chat(self, owner: str, draft: ChatDraft) -> ChatRecord: ...
    async def get_chat(self, owner: str, chat_id: str) -> ChatRecord | None: ...
    async def list_chats(self, owner: str, *, cursor: str | None, limit: int) -> ChatPage: ...
    async def update_chat(self, owner: str, chat_id: str, patch: ChatPatch) -> ChatRecord: ...
    async def delete_chat(self, owner: str, chat_id: str) -> None: ...
    async def begin_turn(self, owner: str, chat_id: str, *, request: TurnRequest) -> TurnReservation: ...
    async def commit_turn(
        self, owner: str, chat_id: str, *, reservation: TurnReservation, turn: StoredTurn
    ) -> ChatRecord: ...


class _State(Record):
    chat: ChatRecord
    active: TurnReservation | None = None


_Mutation: TypeAlias = Callable[[_State | None], _State | None]


def _require(state: _State | None) -> _State:
    if state is None:
        raise ChatNotFound("Conversation not found")
    return state


class _Store:
    async def _mutate(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        raise NotImplementedError

    async def _read(self, owner: str, chat_id: str) -> _State | None:
        raise NotImplementedError

    async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
        raise NotImplementedError

    async def create_chat(self, owner: str, draft: ChatDraft) -> ChatRecord:
        chat: Final = ChatRecord(id=uuid4().hex, title=draft.title, default_model=draft.default_model)
        await self._mutate(owner, chat.id, lambda _: _State(chat=chat))
        return chat

    async def get_chat(self, owner: str, chat_id: str) -> ChatRecord | None:
        state: Final = await self._read(owner, chat_id)
        return state.chat if state else None

    async def list_chats(self, owner: str, *, cursor: str | None = None, limit: int = 50) -> ChatPage:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        summaries: Final = await self._list(owner, cursor or "", limit + 1)
        items: Final = summaries[:limit]
        return ChatPage(items=items, next_cursor=items[-1].id if len(summaries) > limit else None)

    async def update_chat(self, owner: str, chat_id: str, patch: ChatPatch) -> ChatRecord:
        def update(state: _State | None) -> _State:
            current: Final = _require(state)
            chat: Final = current.chat.model_copy(update=patch.model_dump(exclude_none=True))
            return _State(chat=chat, active=current.active)

        return _require(await self._mutate(owner, chat_id, update)).chat

    async def delete_chat(self, owner: str, chat_id: str) -> None:
        def delete(state: _State | None) -> None:
            if _require(state).active is not None:
                raise TurnConflict("Conversation already has an active turn")

        await self._mutate(owner, chat_id, delete)

    async def begin_turn(self, owner: str, chat_id: str, *, request: TurnRequest) -> TurnReservation:
        def reserve(state: _State | None) -> _State:
            current: Final = _require(state)
            if current.active is not None:
                raise TurnConflict("Conversation already has an active turn")
            if any(message.id == request.message_id for message in current.chat.messages):
                raise TurnConflict("Message id has already been used")
            model: Final = current.chat.default_model if request.model is None else request.model
            return _State(
                chat=current.chat, active=TurnReservation(id=uuid4().hex, request=request, requested_model=model)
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
            if current.active != reservation:
                raise TurnConflict("Turn reservation is no longer active")
            user: Final = Message(
                id=reservation.request.message_id,
                role="user",
                parts=(TextPart(text=reservation.request.text),),
                status=turn.status,
            )
            assistant: Final = turn.assistant.model_copy(update={"status": turn.status})
            chat: Final = current.chat.model_copy(
                update={
                    "messages": (*current.chat.messages, user, assistant),
                    "revision": current.chat.revision + 1,
                }
            )
            return _State(chat=chat)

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
