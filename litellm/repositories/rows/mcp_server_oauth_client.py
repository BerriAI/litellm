from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpServerOauthClientRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPServerOAuthClient


class McpServerOauthClientRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustMcpServerOauthClientRepository, client)

    async def record_by_server_id(
        self, server_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPServerOAuthClient | None":
        from prisma.models import LiteLLM_MCPServerOAuthClient

        row: Final = await self._repository.record_by_server_id(
            server_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPServerOAuthClient, row)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_MCPServerOAuthClient"]:
        from prisma.models import LiteLLM_MCPServerOAuthClient

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_MCPServerOAuthClient.model_validate_json(row) for row in rows]

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerOAuthClient"]:
        from prisma.models import LiteLLM_MCPServerOAuthClient

        rows: Final = await self._repository.records_by_server_id_in(
            list(server_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerOAuthClient.model_validate_json(row) for row in rows]

    async def insert_if_absent(self, server_id: str, credentials: str | None) -> "LiteLLM_MCPServerOAuthClient | None":
        from prisma.models import LiteLLM_MCPServerOAuthClient

        stored: Final = await self._repository.insert_if_absent(server_id, credentials)
        return rust_database.decode(LiteLLM_MCPServerOAuthClient, stored)

    async def update_credentials_by_server_id(
        self, server_id: str, credentials: str | None
    ) -> "LiteLLM_MCPServerOAuthClient | None":
        from prisma.models import LiteLLM_MCPServerOAuthClient

        stored: Final = await self._repository.update_credentials_by_server_id(server_id, credentials)
        return rust_database.decode(LiteLLM_MCPServerOAuthClient, stored)

    async def upsert_server_id_and_credentials(
        self, server_id: str, credentials: str | None
    ) -> "LiteLLM_MCPServerOAuthClient":
        from prisma.models import LiteLLM_MCPServerOAuthClient

        stored: Final = await self._repository.upsert_server_id_and_credentials(server_id, credentials)
        return LiteLLM_MCPServerOAuthClient.model_validate_json(stored)

    async def remove_server_rows(self, server_id: str) -> int:
        return await self._repository.remove_server_rows(server_id)
