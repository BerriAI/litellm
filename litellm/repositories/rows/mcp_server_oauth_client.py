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

        row: Final = await self._repository.record_by_server_id(server_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_MCPServerOAuthClient, row)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_MCPServerOAuthClient"]:
        from prisma.models import LiteLLM_MCPServerOAuthClient

        rows: Final = await self._repository.records(use_writer=use_writer)
        return [LiteLLM_MCPServerOAuthClient.model_validate_json(row) for row in rows]

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerOAuthClient"]:
        from prisma.models import LiteLLM_MCPServerOAuthClient

        rows: Final = await self._repository.records_by_server_id_in(list(server_id_in), use_writer=use_writer)
        return [LiteLLM_MCPServerOAuthClient.model_validate_json(row) for row in rows]
