from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustMemoryRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MemoryTable


class MemoryRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustMemoryRepository, client)

    async def agent_key(self, key: str) -> Mapping[str, object] | None:
        stored: Final = await self._repository.agent_key(key)
        return next(iter(rust_database.raw_rows(stored)), None)

    async def remove_fact(
        self, viewer: str | None, agent: str | None, team: str | None, grants: str, configured: bool, key: str
    ) -> Mapping[str, object] | None:
        stored: Final = await self._repository.remove_fact((viewer, agent, team, grants, configured), key)
        return next(iter(rust_database.raw_rows(stored)), None)

    async def visible_fact(
        self, viewer: str | None, agent: str | None, team: str | None, grants: str, configured: bool, key: str
    ) -> Mapping[str, object] | None:
        stored: Final = await self._repository.visible_fact((viewer, agent, team, grants, configured), key)
        return next(iter(rust_database.raw_rows(stored, timestamp_columns=("updated_at",))), None)

    async def insert_fact(
        self,
        viewer: str | None,
        agent: str | None,
        team: str | None,
        grants: str,
        configured: bool,
        memory_id: str,
        content: str,
        scope: str,
        scope_id: str,
        model: str | None,
        embedding: str,
        vector_key: str | None,
    ) -> Mapping[str, object] | None:
        stored: Final = await self._repository.insert_fact(
            (viewer, agent, team, grants, configured),
            (memory_id, content, scope, scope_id),
            (model, embedding, vector_key),
        )
        return next(iter(rust_database.raw_rows(stored)), None)

    async def update_fact(
        self,
        viewer: str | None,
        agent: str | None,
        team: str | None,
        grants: str,
        configured: bool,
        memory_id: str,
        content: str,
        scope: str,
        scope_id: str,
        model: str | None,
        embedding: str,
        vector_key: str | None,
    ) -> Mapping[str, object] | None:
        stored: Final = await self._repository.update_fact(
            (viewer, agent, team, grants, configured),
            (memory_id, content, scope, scope_id),
            (model, embedding, vector_key),
        )
        return next(iter(rust_database.raw_rows(stored)), None)

    async def search_facts(
        self,
        viewer: str | None,
        agent: str | None,
        team: str | None,
        grants: str,
        configured: bool,
        scope: str | None,
        scope_id: str | None,
        query: str,
        embedding: str,
        model: str | None,
        distances: str,
        limit: int,
        offset: int,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.search_facts(
            (viewer, agent, team, grants, configured),
            (scope, scope_id, query),
            (embedding, model, distances),
            (limit, offset),
        )
        return rust_database.raw_rows(stored, timestamp_columns=("updated_at",))

    async def list_spaces(
        self, viewer: str | None, agent: str | None, team: str | None, grants: str, configured: bool
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.list_spaces(viewer, agent, team, grants, configured)
        return rust_database.raw_rows(stored)

    async def legacy_by_key(
        self, admin: bool, user_id: str | None, team_id: str | None, key: str, *, use_writer: bool = False
    ) -> "LiteLLM_MemoryTable | None":
        from prisma.models import LiteLLM_MemoryTable

        stored: Final = await self._repository.legacy_by_key(
            admin, user_id, team_id, key, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MemoryTable, stored)

    async def count_legacy(
        self,
        admin: bool,
        user_id: str | None,
        team_id: str | None,
        search: str | None,
        prefix: str | None,
        key: str | None,
        *,
        use_writer: bool = False,
    ) -> int:
        return await self._repository.count_legacy(
            (admin, user_id, team_id), (search, prefix, key), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def legacy_page(
        self,
        admin: bool,
        user_id: str | None,
        team_id: str | None,
        search: str | None,
        prefix: str | None,
        key: str | None,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_MemoryTable]":
        from prisma.models import LiteLLM_MemoryTable

        stored: Final = await self._repository.legacy_page(
            (admin, user_id, team_id),
            (search, prefix, key),
            (take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_MemoryTable.model_validate_json(row) for row in stored]

    async def create_memory(self, values: Mapping[str, object]) -> "LiteLLM_MemoryTable":
        from prisma.models import LiteLLM_MemoryTable

        stored: Final = await self._repository.create_memory(
            encode_fields(
                values, ("key", "value", "user_id", "team_id", "created_by", "updated_by", "metadata"), ("metadata",)
            )
        )
        return LiteLLM_MemoryTable.model_validate_json(stored)

    async def edit_memory(self, memory_id: str, changes: Mapping[str, object]) -> "LiteLLM_MemoryTable | None":
        from prisma.models import LiteLLM_MemoryTable

        stored: Final = await self._repository.edit_memory(
            memory_id, encode_fields(changes, ("value", "metadata", "updated_by"), ("metadata",))
        )
        return rust_database.decode(LiteLLM_MemoryTable, stored)

    async def delete_memory(self, memory_id: str) -> "LiteLLM_MemoryTable | None":
        from prisma.models import LiteLLM_MemoryTable

        stored: Final = await self._repository.delete_memory(memory_id)
        return rust_database.decode(LiteLLM_MemoryTable, stored)
