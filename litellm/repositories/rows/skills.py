from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSkillsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SkillsTable


class SkillsRowsRepository:
    async def record_by_skill_id(self, skill_id: str, *, use_writer: bool = False) -> "LiteLLM_SkillsTable | None":
        from prisma.models import LiteLLM_SkillsTable

        row: Final = await rust_database.required_repository(RustSkillsRepository).record_by_skill_id(
            skill_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_SkillsTable, row)
