from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDeletedTeamRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeletedTeamTable


class DeletedTeamRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDeletedTeamRepository, client)

    async def first_record_by_team_id_by_deleted_at_desc(
        self, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedTeamTable | None":
        from prisma.models import LiteLLM_DeletedTeamTable

        row: Final = await self._repository.first_record_by_team_id_by_deleted_at_desc(
            team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DeletedTeamTable, row)
