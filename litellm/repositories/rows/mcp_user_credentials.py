from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpUserCredentialsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPUserCredentials


class McpUserCredentialsRowsRepository:
    async def records_by_user_id_and_server_id_in(
        self, user_id: str, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await rust_database.required_repository(
            RustMcpUserCredentialsRepository
        ).records_by_user_id_and_server_id_in(user_id, list(server_id_in), use_writer=use_writer)
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]

    async def records_by_server_id(
        self, server_id: str, *, use_writer: bool = False
    ) -> list["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await rust_database.required_repository(RustMcpUserCredentialsRepository).records_by_server_id(
            server_id, use_writer=use_writer
        )
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await rust_database.required_repository(RustMcpUserCredentialsRepository).records_by_server_id_in(
            list(server_id_in), use_writer=use_writer
        )
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]
