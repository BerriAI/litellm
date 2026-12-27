from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAccessGroupRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AccessGroupTable


class AccessGroupRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAccessGroupRepository, client)

    async def record_by_access_group_id(
        self, access_group_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AccessGroupTable | None":
        from prisma.models import LiteLLM_AccessGroupTable

        row: Final = await self._repository.record_by_access_group_id(
            access_group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AccessGroupTable, row)

    async def records_by_created_at_desc(self, *, use_writer: bool = False) -> Sequence["LiteLLM_AccessGroupTable"]:
        from prisma.models import LiteLLM_AccessGroupTable

        rows: Final = await self._repository.records_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AccessGroupTable.model_validate_json(row) for row in rows]

    async def records_by_access_group_id_in(
        self, access_group_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_AccessGroupTable"]:
        from prisma.models import LiteLLM_AccessGroupTable

        rows: Final = await self._repository.records_by_access_group_id_in(
            list(access_group_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AccessGroupTable.model_validate_json(row) for row in rows]

    async def record_by_access_group_name(
        self, access_group_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_AccessGroupTable | None":
        from prisma.models import LiteLLM_AccessGroupTable

        row: Final = await self._repository.record_by_access_group_name(
            access_group_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AccessGroupTable, row)

    async def existing_groups(self, group_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.existing_groups(list(group_ids))
        return rust_database.raw_rows(stored)

    async def drop_model_name(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.drop_model_name(model_name)
        return rust_database.raw_rows(stored)

    async def replace_model_name(self, previous: str, replacement: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.replace_model_name(previous, replacement)
        return rust_database.raw_rows(stored)

    async def add_model_name(self, previous: str, replacement: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.add_model_name(previous, replacement)
        return rust_database.raw_rows(stored)

    async def drop_agent(self, agent_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.drop_agent(agent_id)
        return rust_database.raw_rows(stored)

    async def drop_mcp_server(self, identifiers: Sequence[str], empty_marker: str) -> Sequence[str]:
        stored: Final = await self._repository.drop_mcp_server(list(identifiers), empty_marker)
        return stored
