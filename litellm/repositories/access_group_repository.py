from typing import TYPE_CHECKING, Final

from litellm.models.access_group import LiteLLM_AccessGroupTable
from litellm.repositories import rust_database
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.rust_bridge._rust import RustAccessGroupRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models  # noqa: F401  # used by quoted base-class subscripts


class AccessGroupRepository(PrismaTableRepository["prisma_models.LiteLLM_AccessGroupTable"]):
    table_name = "litellm_accessgrouptable"

    async def find_by_name(self, name: str) -> LiteLLM_AccessGroupTable | None:
        row: Final = await self.table.find_unique(where={"access_group_name": name})
        return LiteLLM_AccessGroupTable.model_validate(row, from_attributes=True) if row is not None else None

    async def find_ids_assigned_to_team(self, team_id: str) -> tuple[str, ...]:
        rows: Final = await self.table.find_many(where={"assigned_team_ids": {"has": team_id}})
        return tuple(row.access_group_id for row in rows)

    async def find_by_access_group_id(
        self, access_group_id: str, *, use_writer: bool = False
    ) -> LiteLLM_AccessGroupTable | None:
        """The access group, from the writer when ``use_writer`` is set."""
        return rust_database.decode(
            LiteLLM_AccessGroupTable,
            await rust_database.required_repository(RustAccessGroupRepository).find_by_access_group_id(
                access_group_id, use_writer=use_writer
            ),
        )
