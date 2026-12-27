from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCustomerMemberRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerMemberTable


class CustomerMemberRowsRepository:
    async def records_by_parent_team_ids_has_some(
        self, parent_team_ids_has_some: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_CustomerMemberTable"]:
        from prisma.models import LiteLLM_CustomerMemberTable

        rows: Final = await rust_database.required_repository(
            RustCustomerMemberRepository
        ).records_by_parent_team_ids_has_some(list(parent_team_ids_has_some), use_writer=use_writer)
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in rows]
