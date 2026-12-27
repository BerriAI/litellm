from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAppRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AppTable


class AppRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAppRepository, client)

    async def record_by_app_id(self, app_id: str, *, use_writer: bool = False) -> "LiteLLM_AppTable | None":
        from prisma.models import LiteLLM_AppTable

        row: Final = await self._repository.record_by_app_id(
            app_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppTable, row)

    async def change_values(self, app_id: str, changes: Mapping[str, object]) -> "LiteLLM_AppTable | None":
        from prisma.models import LiteLLM_AppTable

        stored: Final = await self._repository.change_values(
            app_id,
            encode_fields(
                changes,
                (
                    "app_group_id",
                    "alias",
                    "budget_id",
                    "default_tier_budget_id",
                    "default_customer_member_budget_id",
                    "auto_create_customers",
                    "customer_margin",
                    "updated_by",
                ),
            ),
        )
        return rust_database.decode(LiteLLM_AppTable, stored)

    async def insert_binding(self, values: Mapping[str, object]) -> "LiteLLM_AppTable | None":
        from prisma.models import LiteLLM_AppTable

        stored: Final = await self._repository.insert_binding(
            encode_fields(
                values,
                (
                    "app_group_id",
                    "resource_type",
                    "resource_id",
                    "alias",
                    "budget_id",
                    "default_tier_budget_id",
                    "default_customer_member_budget_id",
                    "auto_create_customers",
                    "customer_margin",
                    "created_by",
                    "updated_by",
                ),
            )
        )
        return rust_database.decode(LiteLLM_AppTable, stored)

    async def records_by_app_group_id(
        self, app_group_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_AppTable]":
        from prisma.models import LiteLLM_AppTable

        stored: Final = await self._repository.records_by_app_group_id(
            app_group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AppTable.model_validate_json(row) for row in stored]

    async def bound_count(self, *, use_writer: bool = False) -> int:
        return await self._repository.bound_count(use_writer=rust_database.read_from_writer(use_writer))

    async def binding(
        self, resource_type: str, resource_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AppTable | None":
        from prisma.models import LiteLLM_AppTable

        stored: Final = await self._repository.binding(
            resource_type, resource_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AppTable, stored)

    async def bindings(
        self, resource_type: str, resource_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_AppTable]":
        from prisma.models import LiteLLM_AppTable

        stored: Final = await self._repository.bindings(
            resource_type, list(resource_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AppTable.model_validate_json(row) for row in stored]

    async def visible_page(
        self, resource_type: str, app_ids: Sequence[str] | None, skip: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_AppTable]":
        from prisma.models import LiteLLM_AppTable

        stored: Final = await self._repository.visible_page(
            resource_type,
            list(app_ids) if app_ids is not None else None,
            skip,
            take,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_AppTable.model_validate_json(row) for row in stored]

    async def increment_spend(self, app_id: str, cost: float) -> int:
        return await self._repository.increment_spend(app_id, cost)
