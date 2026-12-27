from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustJwtKeyMappingRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_JWTKeyMapping


class JwtKeyMappingRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustJwtKeyMappingRepository, client)

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_JWTKeyMapping | None":
        from prisma.models import LiteLLM_JWTKeyMapping

        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_JWTKeyMapping, row)

    async def records_by_created_at_desc_take_skip(
        self, take: int, skip: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_JWTKeyMapping"]:
        from prisma.models import LiteLLM_JWTKeyMapping

        rows: Final = await self._repository.records_by_created_at_desc_take_skip(
            take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_JWTKeyMapping.model_validate_json(row) for row in rows]

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await self._repository.count_records(use_writer=rust_database.read_from_writer(use_writer))

    async def delete_by_id(self, id_value: str) -> "LiteLLM_JWTKeyMapping | None":
        from prisma.models import LiteLLM_JWTKeyMapping

        stored: Final = await self._repository.delete_by_id(id_value)
        return rust_database.decode(LiteLLM_JWTKeyMapping, stored)

    async def create_mapping(self, values: Mapping[str, object]) -> "LiteLLM_JWTKeyMapping":
        from prisma.models import LiteLLM_JWTKeyMapping

        stored: Final = await self._repository.create_mapping(
            encode_fields(
                values,
                (
                    "id",
                    "jwt_issuer",
                    "jwt_claim_name",
                    "jwt_claim_value",
                    "token",
                    "description",
                    "is_active",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
            )
        )
        return LiteLLM_JWTKeyMapping.model_validate_json(stored)

    async def change_mapping(self, record_id: str, changes: Mapping[str, object]) -> "LiteLLM_JWTKeyMapping | None":
        from prisma.models import LiteLLM_JWTKeyMapping

        stored: Final = await self._repository.change_mapping(
            record_id,
            encode_fields(
                changes,
                (
                    "jwt_issuer",
                    "jwt_claim_name",
                    "jwt_claim_value",
                    "token",
                    "description",
                    "is_active",
                    "updated_at",
                    "updated_by",
                ),
            ),
        )
        return rust_database.decode(LiteLLM_JWTKeyMapping, stored)

    async def records_by_token_in(
        self, tokens: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_JWTKeyMapping]":
        from prisma.models import LiteLLM_JWTKeyMapping

        stored: Final = await self._repository.records_by_token_in(
            list(tokens), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_JWTKeyMapping.model_validate_json(row) for row in stored]
