from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAutoRouterSessionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AutoRouterSession


class AutoRouterSessionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAutoRouterSessionRepository, client)

    async def first_record_by_api_key_and_session_id_by_last_turn_at_desc(
        self, api_key: str, session_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AutoRouterSession | None":
        from prisma.models import LiteLLM_AutoRouterSession

        row: Final = await self._repository.first_record_by_api_key_and_session_id_by_last_turn_at_desc(
            api_key, session_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AutoRouterSession, row)
