from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSkillsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SkillsTable


class SkillsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSkillsRepository, client)

    async def record_by_skill_id(self, skill_id: str, *, use_writer: bool = False) -> "LiteLLM_SkillsTable | None":
        from prisma.models import LiteLLM_SkillsTable

        row: Final = await self._repository.record_by_skill_id(
            skill_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SkillsTable, row)

    async def delete_by_skill_id(self, skill_id: str) -> "LiteLLM_SkillsTable | None":
        from prisma.models import LiteLLM_SkillsTable

        stored: Final = await self._repository.delete_by_skill_id(skill_id)
        return rust_database.decode(LiteLLM_SkillsTable, stored)
