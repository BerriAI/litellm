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

        rows: Final = await self._repository.records_by_credential_name(credential_name, use_writer=use_writer)
        return [LiteLLM_UserProviderCredentials.model_validate_json(row) for row in rows]

    async def records_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserProviderCredentials"]:
        from prisma.models import LiteLLM_UserProviderCredentials

        rows: Final = await self._repository.records_by_user_id(user_id, use_writer=use_writer)
        return [LiteLLM_UserProviderCredentials.model_validate_json(row) for row in rows]

    async def records_by_credential_name_in_and_user_id(
        self, credential_name_in: Sequence[str], user_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserProviderCredentials"]:
        from prisma.models import LiteLLM_UserProviderCredentials

        rows: Final = await self._repository.records_by_credential_name_in_and_user_id(
            list(credential_name_in), user_id, use_writer=use_writer
        )
        return [LiteLLM_UserProviderCredentials.model_validate_json(row) for row in rows]
