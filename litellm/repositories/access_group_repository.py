from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.models.access_group import LiteLLM_AccessGroupTable
from litellm.repositories import rust_database
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.rust_bridge._rust import RustAccessGroupRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models


class AccessGroupRepository(PrismaTableRepository["prisma_models.LiteLLM_AccessGroupTable"]):
    table_name = "litellm_accessgrouptable"

    async def find_by_access_group_ids(
        self, group_ids: Sequence[str]
    ) -> "Mapping[str, prisma_models.LiteLLM_AccessGroupTable]":
        rows: Final = await find_many_in(self.table, "access_group_id", group_ids) if group_ids else ()
        return {row.access_group_id: row for row in rows}

    async def find_by_name(self, name: str) -> LiteLLM_AccessGroupTable | None:
        row: Final = await self.table.find_unique(where={"access_group_name": name})
        return LiteLLM_AccessGroupTable.model_validate(row, from_attributes=True) if row is not None else None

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
