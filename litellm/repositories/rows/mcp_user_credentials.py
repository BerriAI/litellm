from collections.abc import Sequence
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
            user_id, list(server_id_in), use_writer=use_writer
        )
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]

    async def records_by_server_id(
        self, server_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await self._repository.records_by_server_id(server_id, use_writer=use_writer)
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPUserCredentials"]:
        from prisma.models import LiteLLM_MCPUserCredentials

        rows: Final = await self._repository.records_by_server_id_in(list(server_id_in), use_writer=use_writer)
        return [LiteLLM_MCPUserCredentials.model_validate_json(row) for row in rows]
