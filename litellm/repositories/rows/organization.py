from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustOrganizationRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationTable


class OrganizationRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustOrganizationRepository, client)

    async def record_by_organization_id_with_budget(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        row: Final = await self._repository.record_by_organization_id_with_budget(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_OrganizationTable, row)

    async def records_with_budget_by_created_at_desc_take_skip(
        self, take: int, skip: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_OrganizationTable"]:
        from prisma.models import LiteLLM_OrganizationTable

        rows: Final = await self._repository.records_with_budget_by_created_at_desc_take_skip(
            take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationTable.model_validate_json(row) for row in rows]

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await self._repository.count_records(use_writer=rust_database.read_from_writer(use_writer))

    async def record_by_organization_id(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        row: Final = await self._repository.record_by_organization_id(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_OrganizationTable, row)

    async def record_by_organization_id_with_budget_and_members_and_teams(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        row: Final = await self._repository.record_by_organization_id_with_budget_and_members_and_teams(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_OrganizationTable, row)

    async def records_by_organization_id_in(
        self, organization_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_OrganizationTable"]:
        from prisma.models import LiteLLM_OrganizationTable

        rows: Final = await self._repository.records_by_organization_id_in(
            list(organization_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationTable.model_validate_json(row) for row in rows]

    async def delete_by_organization_id(self, organization_id: str) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.delete_by_organization_id(organization_id)
        return rust_database.decode(LiteLLM_OrganizationTable, stored)

    async def records_by_organization_id_in_with_budget(
        self, organization_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_OrganizationTable]":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.records_by_organization_id_in_with_budget(
            list(organization_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationTable.model_validate_json(row) for row in stored]

    async def records(self, *, use_writer: bool = False) -> "Sequence[LiteLLM_OrganizationTable]":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_OrganizationTable.model_validate_json(row) for row in stored]

    async def organizations_with_members_and_teams(
        self, organization_ids: Sequence[str] | None, alias: str | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_OrganizationTable]":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.organizations_with_members_and_teams(
            list(organization_ids) if organization_ids is not None else None,
            alias,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_OrganizationTable.model_validate_json(row) for row in stored]

    async def lock_org_allowlists(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_org_allowlists(model_name)
        return rust_database.raw_rows(stored)

    async def increment_spend(self, organization_id: str, cost: float) -> int:
        return await self._repository.increment_spend(organization_id, cost)

    async def organization_detail(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.organization_detail(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_OrganizationTable, stored)

    async def insert_organization(self, values: Mapping[str, object]) -> "LiteLLM_OrganizationTable":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.insert_organization(
            encode_fields(
                values,
                (
                    "organization_id",
                    "organization_alias",
                    "budget_id",
                    "metadata",
                    "models",
                    "spend",
                    "model_spend",
                    "object_permission_id",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("metadata", "model_spend"),
            )
        )
        return LiteLLM_OrganizationTable.model_validate_json(stored)

    async def change_organization(
        self, organization_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.change_organization(
            organization_id,
            encode_fields(
                changes,
                (
                    "organization_alias",
                    "budget_id",
                    "metadata",
                    "models",
                    "spend",
                    "model_spend",
                    "object_permission_id",
                    "updated_at",
                    "updated_by",
                ),
                ("metadata", "model_spend"),
            ),
        )
        return rust_database.decode(LiteLLM_OrganizationTable, stored)

    async def rows_for_spend_reset(
        self, budget_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_OrganizationTable]":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.rows_for_spend_reset(
            list(budget_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_OrganizationTable.model_validate_json(row) for row in stored]

    async def reset_linked_spend(self, budgets: str) -> int:
        return await self._repository.reset_linked_spend(budgets)

    async def lock_reset_rows(self, budget_ids: Sequence[str]) -> None:
        await self._repository.lock_reset_rows(list(budget_ids))

    async def count_by_id(self, organization_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_by_id(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def first_record_by_organization_alias(
        self, organization_alias: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.first_record_by_organization_alias(
            organization_alias, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_OrganizationTable, stored)

    async def create_organization(self, values: Mapping[str, object]) -> "LiteLLM_OrganizationTable":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.create_organization(
            encode_fields(
                values,
                (
                    "budget_id",
                    "created_by",
                    "metadata",
                    "models",
                    "object_permission_id",
                    "organization_alias",
                    "organization_id",
                    "updated_by",
                ),
                ("metadata",),
            )
        )
        return LiteLLM_OrganizationTable.model_validate_json(stored)

    async def update_organization(
        self, organization_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.update_organization(
            organization_id,
            encode_fields(
                changes,
                (
                    "budget_id",
                    "metadata",
                    "models",
                    "object_permission_id",
                    "organization_alias",
                    "spend",
                    "updated_by",
                ),
                ("metadata",),
            ),
        )
        return rust_database.decode(LiteLLM_OrganizationTable, stored)

    async def delete_organization(self, organization_id: str) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        stored: Final = await self._repository.delete_organization(organization_id)
        return rust_database.decode(LiteLLM_OrganizationTable, stored)
