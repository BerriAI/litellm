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
