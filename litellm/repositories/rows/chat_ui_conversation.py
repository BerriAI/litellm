from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustChatUiConversationRepository


class ChatUiConversationRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustChatUiConversationRepository, client)

    async def chat_page(self, owner: str, cursor: str, page_size: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.chat_page(owner, cursor, page_size)
        return rust_database.raw_rows(stored)

    async def delete_chats_for_principals(
        self, owners: Sequence[str], key_hashes: Sequence[str], user_ids: Sequence[str]
    ) -> int:
        return await self._repository.delete_chats_for_principals(list(owners), list(key_hashes), list(user_ids))

    async def chat_for_update(self, owner: str, chat_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.chat_for_update(owner, chat_id)
        return rust_database.raw_rows(stored)

    async def chat_for_share(self, owner: str, chat_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.chat_for_share(owner, chat_id)
        return rust_database.raw_rows(stored)

    async def delete_owned_chat(self, owner: str, chat_id: str) -> int:
        return await self._repository.delete_owned_chat(owner, chat_id)

    async def save_chat(
        self,
        owner: str,
        chat_id: str,
        title: str,
        default_model: str | None,
        agent_id: str | None,
        pinned: bool,
        archived: bool,
        revision: int,
        context_id: str | None,
        task_id: str | None,
        active: str | None,
    ) -> int:
        return await self._repository.save_chat(
            (owner, chat_id),
            (title, default_model, agent_id),
            (pinned, archived, revision),
            (context_id, task_id, active),
        )
