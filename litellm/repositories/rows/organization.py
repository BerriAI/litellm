from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustOrganizationRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_OrganizationTable


class OrganizationRowsRepository:
    async def record_by_organization_id_with_budget(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        row: Final = await rust_database.required_repository(
            RustOrganizationRepository
        ).record_by_organization_id_with_budget(organization_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_OrganizationTable, row)

    async def records_with_budget_by_created_at_desc_take_skip(
        self, take: int, skip: int, *, use_writer: bool = False
    ) -> list["LiteLLM_OrganizationTable"]:
        from prisma.models import LiteLLM_OrganizationTable

        rows: Final = await rust_database.required_repository(
            RustOrganizationRepository
        ).records_with_budget_by_created_at_desc_take_skip(take, skip, use_writer=use_writer)
        return [LiteLLM_OrganizationTable.model_validate_json(row) for row in rows]

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await rust_database.required_repository(RustOrganizationRepository).count_records(use_writer=use_writer)

    async def record_by_organization_id(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        row: Final = await rust_database.required_repository(RustOrganizationRepository).record_by_organization_id(
            organization_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_OrganizationTable, row)

    async def record_by_organization_id_with_budget_and_members_and_teams(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_OrganizationTable | None":
        from prisma.models import LiteLLM_OrganizationTable

        row: Final = await rust_database.required_repository(
            RustOrganizationRepository
        ).record_by_organization_id_with_budget_and_members_and_teams(organization_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_OrganizationTable, row)
