from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpUserEnvVarsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPUserEnvVars


class McpUserEnvVarsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustMcpUserEnvVarsRepository, client)

    async def record_by_user_id_and_server_id(
        self, user_id: str, server_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPUserEnvVars | None":
        from prisma.models import LiteLLM_MCPUserEnvVars

        stored: Final = await self._repository.record_by_user_id_and_server_id(
            user_id, server_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPUserEnvVars, stored)
