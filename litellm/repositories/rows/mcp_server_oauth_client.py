from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpServerOauthClientRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPServerOAuthClient


class McpServerOauthClientRowsRepository:
    async def record_by_server_id(
        self, server_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPServerOAuthClient | None":
        from prisma.models import LiteLLM_MCPServerOAuthClient

        row: Final = await rust_database.required_repository(RustMcpServerOauthClientRepository).record_by_server_id(
            server_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_MCPServerOAuthClient, row)

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_MCPServerOAuthClient"]:
        from prisma.models import LiteLLM_MCPServerOAuthClient

        rows: Final = await rust_database.required_repository(RustMcpServerOauthClientRepository).records(
            use_writer=use_writer
        )
        return [LiteLLM_MCPServerOAuthClient.model_validate_json(row) for row in rows]
