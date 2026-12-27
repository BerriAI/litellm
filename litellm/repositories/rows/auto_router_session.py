from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAutoRouterSessionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AutoRouterSession


class AutoRouterSessionRowsRepository:
    async def first_record_by_api_key_and_session_id_by_last_turn_at_desc(
        self, api_key: str, session_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AutoRouterSession | None":
        from prisma.models import LiteLLM_AutoRouterSession

        row: Final = await rust_database.required_repository(
            RustAutoRouterSessionRepository
        ).first_record_by_api_key_and_session_id_by_last_turn_at_desc(api_key, session_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_AutoRouterSession, row)
