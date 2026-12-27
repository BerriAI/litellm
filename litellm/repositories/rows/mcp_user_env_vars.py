from collections.abc import Sequence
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

    async def records(self, *, use_writer: bool = False) -> "Sequence[LiteLLM_MCPUserEnvVars]":
        from prisma.models import LiteLLM_MCPUserEnvVars

        stored: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_MCPUserEnvVars.model_validate_json(row) for row in stored]

    async def records_by_user_id_and_server_id_in(
        self, user_id: str, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPUserEnvVars]":
        from prisma.models import LiteLLM_MCPUserEnvVars

        stored: Final = await self._repository.records_by_user_id_and_server_id_in(
            user_id, list(server_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPUserEnvVars.model_validate_json(row) for row in stored]

    async def remove_server_rows(self, server_id: str) -> int:
        return await self._repository.remove_server_rows(server_id)

    async def remove_env_vars(self, user_id: str, server_id: str) -> int:
        return await self._repository.remove_env_vars(user_id, server_id)

    async def merge_env_vars(self, user_id: str, server_id: str, contents: str) -> int:
        return await self._repository.merge_env_vars(user_id, server_id, contents)

    async def rotate_env_vars(self, user_id: str, server_id: str, contents: str) -> int:
        return await self._repository.rotate_env_vars(user_id, server_id, contents)
