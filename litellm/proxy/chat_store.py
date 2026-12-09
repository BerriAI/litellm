from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from typing_extensions import LiteralString

from litellm.chat.models import ChatSummary
from litellm.chat.stores import (
    _Mutation,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store operation.
    _State,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store state.
    _Store,  # pyright: ignore[reportPrivateUsage]  # Shared SDK store implementation.
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.utils import PrismaClient


class _Queries(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


_SELECT_STATE: Final = 'SELECT state::text AS state FROM "LiteLLM_ChatConversation" WHERE owner = $1 AND id = $2'


async def _load(db: _Queries, query: LiteralString, owner: str, chat_id: str) -> _State | None:
    async with db_span("load_chat", "LiteLLM_ChatConversation"):
        rows: Final = await db.query_raw(query, owner, chat_id)
    if not rows:
        return None
    payload: Final = rows[0]["state"]
    if not isinstance(payload, str):
        raise TypeError("Expected a JSON chat state")
    return _State.model_validate_json(payload)


class PrismaChatStore(_Store):
    def __init__(self, prisma_client: PrismaClient) -> None:
        self._client = prisma_client

    async def _mutate(self, owner: str, chat_id: str, mutate: _Mutation) -> _State | None:
        async with self._client.tx() as tx:
            state: Final = mutate(await _load(tx, _SELECT_STATE + " FOR UPDATE", owner, chat_id))
            if state is None:
                async with db_span("delete_chat", "LiteLLM_ChatConversation"):
                    await tx.execute_raw(
                        'DELETE FROM "LiteLLM_ChatConversation" WHERE owner = $1 AND id = $2', owner, chat_id
                    )
            else:
                async with db_span("save_chat", "LiteLLM_ChatConversation"):
                    await tx.execute_raw(
                        'INSERT INTO "LiteLLM_ChatConversation" (owner, id, state) VALUES ($1, $2, $3::jsonb) '
                        "ON CONFLICT (owner, id) DO UPDATE SET state = EXCLUDED.state, updated_at = CURRENT_TIMESTAMP",
                        owner,
                        chat_id,
                        state.model_dump_json(),
                    )
            return state

    async def _read(self, owner: str, chat_id: str) -> _State | None:
        return await _load(self._client.writer_db, _SELECT_STATE, owner, chat_id)

    async def _list(self, owner: str, cursor: str, limit: int) -> tuple[ChatSummary, ...]:
        async with db_span("list_chats", "LiteLLM_ChatConversation"):
            rows: Final = await self._client.writer_db.query_raw(
                "SELECT id, state->'chat'->>'title' AS title, state->'chat'->>'default_model' AS default_model, "
                "state->'chat'->>'a2a_agent_id' AS a2a_agent_id, "
                "state->'chat'->'pinned' AS pinned, state->'chat'->'archived' AS archived "
                'FROM "LiteLLM_ChatConversation" WHERE owner = $1 AND id > $2 ORDER BY id LIMIT $3',
                owner,
                cursor,
                limit,
            )
        return tuple(ChatSummary.model_validate(row) for row in rows)
