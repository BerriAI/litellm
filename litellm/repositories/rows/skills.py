from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def create_skill(self, values: Mapping[str, object], file_content: bytes | None) -> "LiteLLM_SkillsTable":
        from prisma.models import LiteLLM_SkillsTable

        stored: Final = await self._repository.create_skill(
            encode_fields(
                values,
                (
                    "skill_id",
                    "display_title",
                    "description",
                    "instructions",
                    "source",
                    "latest_version",
                    "file_name",
                    "file_type",
                    "metadata",
                    "created_by",
                    "updated_by",
                ),
                ("metadata",),
            ),
            file_content,
        )
        return LiteLLM_SkillsTable.model_validate_json(stored)

    async def skills_by_creators(
        self, owners: Sequence[str] | None, skip: int | None, take: int | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_SkillsTable]":
        from prisma.models import LiteLLM_SkillsTable

        stored: Final = await self._repository.skills_by_creators(
            list(owners) if owners is not None else None,
            skip,
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_SkillsTable.model_validate_json(row) for row in stored]
