from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustChatUiMessageRepository


class ChatUiMessageRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustChatUiMessageRepository, client)

    async def append_messages(self, chat_id: str, start: int, messages: str) -> int:
        return await self._repository.append_messages(chat_id, start, messages)

    async def load_messages(self, chat_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.load_messages(chat_id)
        return rust_database.raw_rows(stored)
