from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDeletedVerificationTokenRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeletedVerificationToken


class DeletedVerificationTokenRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDeletedVerificationTokenRepository, client)

    async def first_record_by_token_by_deleted_at_desc(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedVerificationToken | None":
        from prisma.models import LiteLLM_DeletedVerificationToken

        row: Final = await self._repository.first_record_by_token_by_deleted_at_desc(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DeletedVerificationToken, row)

    async def first_record_by_key_id_by_deleted_at_asc(
        self, key_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeletedVerificationToken | None":
        from prisma.models import LiteLLM_DeletedVerificationToken

        row: Final = await self._repository.first_record_by_key_id_by_deleted_at_asc(
            key_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DeletedVerificationToken, row)

    async def records_by_token_in(
        self, token_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_DeletedVerificationToken"]:
        from prisma.models import LiteLLM_DeletedVerificationToken

        rows: Final = await self._repository.records_by_token_in(
            list(token_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_DeletedVerificationToken.model_validate_json(row) for row in rows]

    async def deleted_digest_details(
        self, digests: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.deleted_digest_details(
            list(digests), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
