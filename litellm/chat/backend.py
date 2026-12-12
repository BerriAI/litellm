from collections.abc import AsyncGenerator
from typing import Protocol

from .models import ChatDraft, ChatEvent, ChatRecord


class ChatBackend(Protocol):
    async def create(self, owner: str, draft: ChatDraft) -> ChatRecord: ...

    async def history(self, owner: str, conversation_id: str) -> ChatRecord | None: ...

    def stream_turn(
        self,
        *,
        owner: str,
        conversation_id: str,
        message_id: str,
        text: str,
        model: str | None = None,
    ) -> AsyncGenerator[ChatEvent, None]: ...
