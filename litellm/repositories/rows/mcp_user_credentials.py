from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpUserCredentialsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPUserCredentials


class McpUserCredentialsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustMcpUserCredentialsRepository, client)

    async def records_by_user_id_and_server_id_in(
        self, user_id: str, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await self._repository.records_by_user_id_and_server_id_in(
            user_id, list(server_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]

    async def records_by_server_id(
        self, server_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await self._repository.records_by_server_id(
            server_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await self._repository.records_by_server_id_in(
            list(server_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]

    async def delete_rows_by_user_id_and_server_id_and_credential_b64(
        self, user_id: str, server_id: str, credential_b64: str
    ) -> int:
        return await self._repository.delete_rows_by_user_id_and_server_id_and_credential_b64(
            user_id, server_id, credential_b64
        )

    async def replace_credential_if_unchanged(
        self, user_id: str, server_id: str, credential_b64: str, new_credential_b64: str
    ) -> int:
        return await self._repository.replace_credential_if_unchanged(
            user_id, server_id, credential_b64, new_credential_b64
        )

    async def upsert_user_id_and_server_id_and_credential_b64(
        self, user_id: str, server_id: str, credential_b64: str
    ) -> "LiteLLM_MCPUserCredentials":
        from prisma.models import LiteLLM_MCPUserCredentials

        stored: Final = await self._repository.upsert_user_id_and_server_id_and_credential_b64(
            user_id, server_id, credential_b64
        )
        return LiteLLM_MCPUserCredentials.model_validate_json(stored)

    async def rotate_credential_if_unchanged(
        self, user_id: str, server_id: str, credential_b64: str, new_credential_b64: str, updated_at: datetime
    ) -> int:
        return await self._repository.rotate_credential_if_unchanged(
            user_id, server_id, credential_b64, new_credential_b64, rust_database.utc(updated_at)
        )

    async def delete_by_user_id_and_server_id(
        self, user_id: str, server_id: str
    ) -> "LiteLLM_MCPUserCredentials | None":
        from prisma.models import LiteLLM_MCPUserCredentials

        stored: Final = await self._repository.delete_by_user_id_and_server_id(user_id, server_id)
        return rust_database.decode(LiteLLM_MCPUserCredentials, stored)

    async def delete_rows_by_server_id_and_user_id_in(self, server_id: str, user_id_in: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_server_id_and_user_id_in(server_id, list(user_id_in))

    async def update_credential_b64_by_user_id_and_server_id(
        self, user_id: str, server_id: str, credential_b64: str
    ) -> "LiteLLM_MCPUserCredentials | None":
        from prisma.models import LiteLLM_MCPUserCredentials

        stored: Final = await self._repository.update_credential_b64_by_user_id_and_server_id(
            user_id, server_id, credential_b64
        )
        return rust_database.decode(LiteLLM_MCPUserCredentials, stored)

    async def record_by_user_id_and_server_id(
        self, user_id: str, server_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPUserCredentials | None":
        from prisma.models import LiteLLM_MCPUserCredentials

        stored: Final = await self._repository.record_by_user_id_and_server_id(
            user_id, server_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPUserCredentials, stored)

    async def records(self, *, use_writer: bool = False) -> "Sequence[LiteLLM_MCPUserCredentials]":
        from prisma.models import LiteLLM_MCPUserCredentials

        stored: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in stored]

    async def records_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPUserCredentials]":
        from prisma.models import LiteLLM_MCPUserCredentials

        stored: Final = await self._repository.records_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in stored]

    async def remove_server_rows(self, server_id: str) -> int:
        return await self._repository.remove_server_rows(server_id)
