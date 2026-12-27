from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCustomerMemberRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CustomerMemberTable


class CustomerMemberRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustCustomerMemberRepository, client)

    async def records_by_parent_team_ids_has_some(
        self, parent_team_ids_has_some: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_CustomerMemberTable"]:
        from prisma.models import LiteLLM_CustomerMemberTable

        rows: Final = await self._repository.records_by_parent_team_ids_has_some(
            list(parent_team_ids_has_some), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_CustomerMemberTable.model_validate_json(row) for row in rows]
