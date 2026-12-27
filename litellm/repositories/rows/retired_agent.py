from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustRetiredAgentRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_RetiredAgent


class RetiredAgentRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustRetiredAgentRepository, client)

    async def record_by_original_agent_id(
        self, original_agent_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_RetiredAgent | None":
        from prisma.models import LiteLLM_RetiredAgent

        stored: Final = await self._repository.record_by_original_agent_id(
            original_agent_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_RetiredAgent, stored)

    async def retire_agent(self, agent_id: str) -> int:
        return await self._repository.retire_agent(agent_id)
