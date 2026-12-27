from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDeletedTeamRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeletedTeamTable


class DeletedTeamRowsRepository:
    async def first_record_by_team_id_by_deleted_at_desc(
        self, team_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedTeamTable | None":
        from prisma.models import LiteLLM_DeletedTeamTable

        row: Final = await rust_database.required_repository(
            RustDeletedTeamRepository
        ).first_record_by_team_id_by_deleted_at_desc(team_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_DeletedTeamTable, row)
