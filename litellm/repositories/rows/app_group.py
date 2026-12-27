from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAppGroupRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AppGroupTable


class AppGroupRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAppGroupRepository, client)

    async def record_by_app_group_id(
        self, app_group_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AppGroupTable | None":
        from prisma.models import LiteLLM_AppGroupTable

        row: Final = await self._repository.record_by_app_group_id(
            app_group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppGroupTable, row)

    async def insert_values(self, values: Mapping[str, object]) -> "LiteLLM_AppGroupTable":
        from prisma.models import LiteLLM_AppGroupTable

        stored: Final = await self._repository.insert_values(
            encode_fields(
                values, ("name", "description", "metadata", "budget_id", "created_by", "updated_by"), ("metadata",)
            )
        )
        return LiteLLM_AppGroupTable.model_validate_json(stored)

    async def change_values(self, app_group_id: str, changes: Mapping[str, object]) -> "LiteLLM_AppGroupTable | None":
        from prisma.models import LiteLLM_AppGroupTable

        stored: Final = await self._repository.change_values(
            app_group_id,
            encode_fields(changes, ("name", "description", "metadata", "budget_id", "updated_by"), ("metadata",)),
        )
        return rust_database.decode(LiteLLM_AppGroupTable, stored)

    async def record_by_name(self, name: str, *, use_writer: bool = False) -> "LiteLLM_AppGroupTable | None":
        from prisma.models import LiteLLM_AppGroupTable

        stored: Final = await self._repository.record_by_name(
            name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppGroupTable, stored)

    async def page(self, skip: int, take: int, *, use_writer: bool = False) -> "Sequence[LiteLLM_AppGroupTable]":
        from prisma.models import LiteLLM_AppGroupTable

        stored: Final = await self._repository.page(skip, take, use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_AppGroupTable.model_validate_json(row) for row in stored]

    async def increment_spend(self, app_group_id: str, cost: float) -> int:
        return await self._repository.increment_spend(app_group_id, cost)
