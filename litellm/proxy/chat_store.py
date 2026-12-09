import json
from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.chat.models import ChatSummary, Message
from litellm.chat.stores import (
    _Mutation,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store operation.
    _State,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store state.
    _Store,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store implementation.
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.utils import PrismaClient
from litellm.types.proxy.auth.user_api_key_auth import hash_token


class _Queries(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


_MESSAGES: Final = TypeAdapter(tuple[Message, ...])
_SELECT_STATE: Final = """SELECT jsonb_build_object(
        'chat', to_jsonb(c) - ARRAY['owner', 'active', 'created_at', 'updated_at'],
        'active', active
    )::text AS state FROM "LiteLLM_ChatConversation" c WHERE owner = $1 AND id = $2"""
_SELECT_MESSAGES: Final = """SELECT (to_jsonb(m) - ARRAY['conversation_id', 'seq', 'created_at'])::text AS message
    FROM "LiteLLM_ChatMessage" m WHERE conversation_id = $1 ORDER BY seq"""
_INSERT_MESSAGES: Final = """INSERT INTO "LiteLLM_ChatMessage" (conversation_id, seq, id, role, parts, model, a2a_agent_id, status)
    SELECT $1, ($2::integer + n)::integer, value->>'id', value->>'role', value->'parts',
           NULLIF(value->'model', 'null'::jsonb), value->>'a2a_agent_id', value->>'status'
    FROM jsonb_array_elements($3::jsonb) WITH ORDINALITY AS items(value, n)"""
_SAVE_STATE: Final = """INSERT INTO "LiteLLM_ChatConversation" (
        owner, id, title, default_model, a2a_agent_id, pinned, archived, revision,
        a2a_context_id, a2a_task_id, active
    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb)
    ON CONFLICT (id) DO UPDATE SET
        title = EXCLUDED.title, default_model = EXCLUDED.default_model,
        pinned = EXCLUDED.pinned, archived = EXCLUDED.archived, revision = EXCLUDED.revision,
        a2a_context_id = EXCLUDED.a2a_context_id, a2a_task_id = EXCLUDED.a2a_task_id,
        active = EXCLUDED.active, updated_at = CURRENT_TIMESTAMP
    WHERE "LiteLLM_ChatConversation".owner = EXCLUDED.owner"""
_DELETE_OWNERS: Final = (
    'DELETE FROM "LiteLLM_ChatConversation" WHERE owner = ANY($1::text[]) OR CASE '
    """WHEN owner LIKE '["key",%' THEN owner::jsonb->>1 = ANY($2::text[]) OR owner::jsonb->>2 = ANY($3::text[]) """
    """WHEN owner LIKE '["user",%' THEN owner::jsonb->>1 = ANY($3::text[]) AND NOT EXISTS (
        SELECT 1 FROM "LiteLLM_UserTable" u WHERE u.user_id = owner::jsonb->>1
        AND u.chat_owner_id::text = owner::jsonb->>2) """
    "ELSE FALSE END"
)


async def _load(
    db: _Queries, query: LiteralString, owner: str, chat_id: str, *, include_messages: bool = True
) -> _State | None:
    async with db_span("load_chat", "LiteLLM_ChatConversation"):
        rows: Final = await db.query_raw(query, owner, chat_id)
    if not rows:
        return None
    payload: Final = rows[0]["state"]
    if not isinstance(payload, str):
        raise TypeError("Expected a JSON chat state")
    state: Final = _State.model_validate_json(payload)
    if not include_messages:
        return state
    async with db_span("load_chat_messages", "LiteLLM_ChatMessage"):
        messages: Final = await db.query_raw(_SELECT_MESSAGES, chat_id)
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
        db: Final = self._client.writer_db
        async with db_span("chat_user_identity", "LiteLLM_UserTable"):
            users: Final = await db.query_raw(
                'SELECT chat_owner_id::text FROM "LiteLLM_UserTable" WHERE user_id = $1', user_id
            )
            if not users:
                return None
            if isinstance(identity := users[0]["chat_owner_id"], str):
                return json.dumps(("user", user_id, identity))
            initialized: Final = await db.query_raw(
                'UPDATE "LiteLLM_UserTable" SET chat_owner_id = COALESCE(chat_owner_id, gen_random_uuid()) '
                "WHERE user_id = $1 RETURNING chat_owner_id::text",
                user_id,
            )
            if initialized and isinstance(new_identity := initialized[0]["chat_owner_id"], str):
                return json.dumps(("user", user_id, new_identity))
        return None

    async def delete_for_principals(self, *, user_ids: Sequence[str] = (), key_hashes: Sequence[str] = ()) -> None:
        if user_ids or key_hashes:
            try:
                async with db_span("delete_chats", "LiteLLM_ChatConversation"):
                    await self._client.writer_db.execute_raw(
                        _DELETE_OWNERS,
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
        async with self._client.tx() as tx:
            previous: Final = await _load(
                tx, _SELECT_STATE + " FOR UPDATE", owner, chat_id, include_messages=include_messages
            )
            state: Final = mutate(previous)
            if state is None:
                async with db_span("delete_chat", "LiteLLM_ChatConversation"):
                    await tx.execute_raw(
                        'DELETE FROM "LiteLLM_ChatConversation" WHERE owner = $1 AND id = $2', owner, chat_id
                    )
            else:
                chat: Final = state.chat
                async with db_span("save_chat", "LiteLLM_ChatConversation"):
                    await tx.execute_raw(
                        _SAVE_STATE,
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
                    async with db_span("append_chat_messages", "LiteLLM_ChatMessage"):
                        await tx.execute_raw(
                            _INSERT_MESSAGES,
                            chat_id,
                            offset,
                            _MESSAGES.dump_json(new_messages).decode(),
                        )
            return state

    async def _read(self, owner: str, chat_id: str) -> _State | None:
        async with self._client.tx() as tx:
            return await _load(tx, _SELECT_STATE + " FOR SHARE", owner, chat_id)

    async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
        async with db_span("list_chats", "LiteLLM_ChatConversation"):
            rows: Final = await self._client.writer_db.query_raw(
                "SELECT id, title, default_model, a2a_agent_id, pinned, archived "
                'FROM "LiteLLM_ChatConversation" WHERE owner = $1 AND id > $2 ORDER BY id LIMIT $3',
                owner,
                cursor,
                limit,
            )
        return tuple(ChatSummary.model_validate(row) for row in rows)
