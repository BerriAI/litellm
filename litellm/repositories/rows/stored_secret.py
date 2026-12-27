from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustStoredSecretRepository


class StoredSecretRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustStoredSecretRepository, client)

    async def available_columns(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.available_columns()
        return rust_database.raw_rows(stored)

    async def values_for_rotation(self, table: str, column_name: str, marker: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.values_for_rotation(table, column_name, marker)
        return rust_database.raw_rows(stored)

    async def replace_unchanged(
        self, table: str, column_name: str, replacement: str, record_id: str, original: str
    ) -> int:
        return await self._repository.replace_unchanged(table, column_name, replacement, record_id, original)

    async def model_table_values(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.model_table_values(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def credentials_values(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.credentials_values(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def mcp_server_values(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.mcp_server_values(use_writer=rust_database.read_from_writer(use_writer))
        return rust_database.raw_rows(stored)

    async def mcp_user_credentials_values(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.mcp_user_credentials_values(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def mcp_user_env_vars_values(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.mcp_user_env_vars_values(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def search_tools_values(self, *, use_writer: bool = False) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.search_tools_values(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)
