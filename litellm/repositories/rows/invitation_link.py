from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustInvitationLinkRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_InvitationLink


class InvitationLinkRowsRepository:
    async def records_by_user_id_by_created_at_desc(
        self, user_id: str, *, use_writer: bool = False
    ) -> list["LiteLLM_InvitationLink"]:
        from prisma.models import LiteLLM_InvitationLink

        rows: Final = await rust_database.required_repository(
            RustInvitationLinkRepository
        ).records_by_user_id_by_created_at_desc(user_id, use_writer=use_writer)
        return [LiteLLM_InvitationLink.model_validate_json(row) for row in rows]

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_InvitationLink | None":
        from prisma.models import LiteLLM_InvitationLink

        row: Final = await rust_database.required_repository(RustInvitationLinkRepository).record_by_id(
            id_value, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_InvitationLink, row)
