from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustUserProviderCredentialsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UserProviderCredentials


class UserProviderCredentialsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustUserProviderCredentialsRepository, client)

    async def records_by_credential_name(
        self, credential_name: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserProviderCredentials"]:
        from prisma.models import LiteLLM_UserProviderCredentials

        rows: Final = await self._repository.records_by_credential_name(
            credential_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserProviderCredentials.model_validate_json(row) for row in rows]

    async def records_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserProviderCredentials"]:
        from prisma.models import LiteLLM_UserProviderCredentials

        rows: Final = await self._repository.records_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserProviderCredentials.model_validate_json(row) for row in rows]

    async def records_by_credential_name_in_and_user_id(
        self, credential_name_in: Sequence[str], user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserProviderCredentials"]:
        from prisma.models import LiteLLM_UserProviderCredentials

        rows: Final = await self._repository.records_by_credential_name_in_and_user_id(
            list(credential_name_in), user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserProviderCredentials.model_validate_json(row) for row in rows]

    async def delete_rows_by_user_id_and_credential_name_and_provider(
        self, user_id: str, credential_name: str, provider: str
    ) -> int:
        return await self._repository.delete_rows_by_user_id_and_credential_name_and_provider(
            user_id, credential_name, provider
        )

    async def delete_rows_by_user_id_and_credential_name(self, user_id: str, credential_name: str) -> int:
        return await self._repository.delete_rows_by_user_id_and_credential_name(user_id, credential_name)

    async def delete_rows_by_credential_name(self, credential_name: str) -> int:
        return await self._repository.delete_rows_by_credential_name(credential_name)

    async def upsert_user_credential(
        self, user_id: str, credential_name: str, provider: str, credential_b64: str, new_credential_b64: str
    ) -> "LiteLLM_UserProviderCredentials":
        from prisma.models import LiteLLM_UserProviderCredentials

        stored: Final = await self._repository.upsert_user_credential(
            user_id, credential_name, provider, credential_b64, new_credential_b64
        )
        return LiteLLM_UserProviderCredentials.model_validate_json(stored)

    async def record_by_user_id_and_credential_name(
        self, user_id: str, credential_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserProviderCredentials | None":
        from prisma.models import LiteLLM_UserProviderCredentials

        stored: Final = await self._repository.record_by_user_id_and_credential_name(
            user_id, credential_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserProviderCredentials, stored)
