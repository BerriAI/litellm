import json
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.chat.models import ChatSummary, Message
from litellm.chat.stores import (
    _Mutation,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store operation.
    _State,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store state.
    _Store,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store implementation.
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.utils import PrismaClient
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions
from litellm.types.proxy.auth.user_api_key_auth import hash_token

_MESSAGES: Final = TypeAdapter(tuple[Message, ...])


async def _load(
    db: transactions.QueryTransaction, owner: str, chat_id: str, *, for_update: bool, include_messages: bool = True
) -> _State | None:
    async with db_span("load_chat", "LiteLLM_ChatUIConversation"):
        conversations: Final = database_rows.ChatUiConversationRowsRepository(db)
        rows: Final = (
            await conversations.chat_for_update(owner, chat_id)
            if for_update
            else await conversations.chat_for_share(owner, chat_id)
        )
    if not rows:
        return None
    payload: Final = rows[0]["state"]
    if not isinstance(payload, str):
        raise TypeError("Expected a JSON chat state")
    state: Final = _State.model_validate_json(payload)
    if not include_messages:
        return state
    async with db_span("load_chat_messages", "LiteLLM_ChatUIMessage"):
        messages: Final = await database_rows.ChatUiMessageRowsRepository(db).load_messages(chat_id)
    return _State(
        chat=state.chat.model_copy(update={"messages": tuple(_message(row) for row in messages)}),
        active=state.active,
    )


def _message(row: Mapping[str, object]) -> Message:
    payload: Final = row["message"]
    if not isinstance(payload, str):
        raise TypeError("Expected a JSON chat message")
    return Message.model_validate_json(payload)


class PrismaChatStore(_Store):
    def __init__(self, prisma_client: PrismaClient) -> None:
        self._client = prisma_client

    async def user_owner(self, user_id: str) -> str | None:
        async with db_span("chat_user_identity", "LiteLLM_UserTable"):
            users: Final = await database_rows.UserRowsRepository(self._client).chat_user(user_id)
        return json.dumps(("user", user_id)) if users else None

    async def delete_for_principals(self, *, user_ids: Sequence[str] = (), key_hashes: Sequence[str] = ()) -> None:
        if user_ids or key_hashes:
            try:
                async with db_span("delete_chats", "LiteLLM_ChatUIConversation"):
                    await database_rows.ChatUiConversationRowsRepository(self._client).delete_chats_for_principals(
                        [f"user:{user_id}" for user_id in user_ids],
                        [*key_hashes, *(hash_token(key_hash) for key_hash in key_hashes)],
                        list(user_ids),
                    )
            except Exception as exc:  # noqa: BLE001  # cleanup must not fail a completed revocation
                verbose_proxy_logger.warning("Persistent chat cleanup failed after revocation (%s)", type(exc).__name__)

    async def _mutate(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        return await self._mutate_state(owner, chat_id, mutate, include_messages=True)

    async def _mutate_metadata(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        return await self._mutate_state(owner, chat_id, mutate, include_messages=False)

    async def _mutate_state(
        self, owner: str, chat_id: str, mutate: _Mutation, *, include_messages: bool
    ) -> _State | None:
        async with transactions.transaction(self._client) as tx:
            previous: Final = await _load(tx, owner, chat_id, for_update=True, include_messages=include_messages)
            state: Final = mutate(previous)
            if state is None:
                async with db_span("delete_chat", "LiteLLM_ChatUIConversation"):
                    await database_rows.ChatUiConversationRowsRepository(tx).delete_owned_chat(owner, chat_id)
            else:
                chat: Final = state.chat
                async with db_span("save_chat", "LiteLLM_ChatUIConversation"):
                    await database_rows.ChatUiConversationRowsRepository(tx).save_chat(
                        owner,
                        chat_id,
                        chat.title,
                        chat.default_model,
                        chat.a2a_agent_id,
                        chat.pinned,
                        chat.archived,
                        chat.revision,
                        chat.a2a_context_id,
                        chat.a2a_task_id,
                        state.active.model_dump_json() if state.active is not None else None,
                    )
                offset: Final = len(previous.chat.messages) if previous else 0
                if new_messages := chat.messages[offset:]:
                    async with db_span("append_chat_messages", "LiteLLM_ChatUIMessage"):
                        await database_rows.ChatUiMessageRowsRepository(tx).append_messages(
                            chat_id, offset, _MESSAGES.dump_json(new_messages).decode()
                        )
            return state

    async def _read(self, owner: str, chat_id: str) -> _State | None:
        async with transactions.transaction(self._client) as tx:
            return await _load(tx, owner, chat_id, for_update=False)

    async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
        async with db_span("list_chats", "LiteLLM_ChatUIConversation"):
            rows: Final = await database_rows.ChatUiConversationRowsRepository(self._client).chat_page(
                owner, cursor, limit
            )
        return tuple(ChatSummary.model_validate(row) for row in rows)
