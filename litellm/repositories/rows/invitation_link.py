from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustInvitationLinkRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_InvitationLink


class InvitationLinkRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustInvitationLinkRepository, client)

    async def records_by_user_id_by_created_at_desc(
        self, user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_InvitationLink"]:
        from prisma.models import LiteLLM_InvitationLink

        rows: Final = await self._repository.records_by_user_id_by_created_at_desc(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_InvitationLink.model_validate_json(row) for row in rows]

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_InvitationLink | None":
        from prisma.models import LiteLLM_InvitationLink

        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_InvitationLink, row)

    async def delete_by_id(self, id_value: str) -> "LiteLLM_InvitationLink | None":
        from prisma.models import LiteLLM_InvitationLink

        stored: Final = await self._repository.delete_by_id(id_value)
        return rust_database.decode(LiteLLM_InvitationLink, stored)

    async def first_record_by_user_id_by_created_at_desc(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_InvitationLink | None":
        from prisma.models import LiteLLM_InvitationLink

        stored: Final = await self._repository.first_record_by_user_id_by_created_at_desc(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_InvitationLink, stored)

    async def insert_invitation(self, values: Mapping[str, object]) -> "LiteLLM_InvitationLink":
        from prisma.models import LiteLLM_InvitationLink

        stored: Final = await self._repository.insert_invitation(
            encode_fields(values, ("user_id", "created_at", "expires_at", "created_by", "updated_at", "updated_by"))
        )
        return LiteLLM_InvitationLink.model_validate_json(stored)

    async def release_onboarding_claim(self, invite: str, updated_at: datetime, updated_by: str) -> int:
        return await self._repository.release_onboarding_claim(invite, rust_database.utc(updated_at), updated_by)

    async def claim_onboarding_link(self, invite: str, expires: datetime, updated_at: datetime, updated_by: str) -> int:
        return await self._repository.claim_onboarding_link(
            invite, rust_database.utc(expires), rust_database.utc(updated_at), updated_by
        )

    async def complete_onboarding(
        self, invite: str, accepted_at: datetime, updated_by: str
    ) -> "LiteLLM_InvitationLink | None":
        from prisma.models import LiteLLM_InvitationLink

        stored: Final = await self._repository.complete_onboarding(invite, rust_database.utc(accepted_at), updated_by)
        return rust_database.decode(LiteLLM_InvitationLink, stored)

    async def set_invitation_acceptance(
        self, invite: str, accepted: bool, accepted_at: datetime, updated_by: str
    ) -> "LiteLLM_InvitationLink | None":
        from prisma.models import LiteLLM_InvitationLink

        stored: Final = await self._repository.set_invitation_acceptance(
            invite, accepted, rust_database.utc(accepted_at), updated_by
        )
        return rust_database.decode(LiteLLM_InvitationLink, stored)

    async def remove_user_invitations(self, user_ids: Sequence[str]) -> int:
        return await self._repository.remove_user_invitations(list(user_ids))
