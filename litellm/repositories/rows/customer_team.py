from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCustomerTeamRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerTeamTable


class CustomerTeamRowsRepository:
    async def record_by_customer_team_id(
        self, customer_team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_CustomerTeamTable | None":
        from prisma.models import LiteLLM_CustomerTeamTable

        row: Final = await rust_database.required_repository(RustCustomerTeamRepository).record_by_customer_team_id(
            customer_team_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_CustomerTeamTable, row)

    async def count_records_by_parent_org_id(self, parent_org_id: str, *, use_writer: bool = False) -> int:
        return await rust_database.required_repository(RustCustomerTeamRepository).count_records_by_parent_org_id(
            parent_org_id, use_writer=use_writer
        )
