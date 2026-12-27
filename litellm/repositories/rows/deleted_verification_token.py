from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDeletedVerificationTokenRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeletedVerificationToken


class DeletedVerificationTokenRowsRepository:
    async def first_record_by_token_by_deleted_at_desc(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedVerificationToken | None":
        from prisma.models import LiteLLM_DeletedVerificationToken

        row: Final = await rust_database.required_repository(
            RustDeletedVerificationTokenRepository
        ).first_record_by_token_by_deleted_at_desc(token, use_writer=use_writer)
        return rust_database.decode(LiteLLM_DeletedVerificationToken, row)

    async def first_record_by_key_id_by_deleted_at_asc(
        self, key_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedVerificationToken | None":
        from prisma.models import LiteLLM_DeletedVerificationToken

        row: Final = await rust_database.required_repository(
            RustDeletedVerificationTokenRepository
        ).first_record_by_key_id_by_deleted_at_asc(key_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_DeletedVerificationToken, row)
