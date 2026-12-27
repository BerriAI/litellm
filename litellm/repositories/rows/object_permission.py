from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustObjectPermissionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ObjectPermissionTable


class ObjectPermissionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustObjectPermissionRepository, client)

    async def record_by_object_permission_id(
        self, object_permission_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        row: Final = await self._repository.record_by_object_permission_id(
            object_permission_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ObjectPermissionTable, row)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_ObjectPermissionTable"]:
        from prisma.models import LiteLLM_ObjectPermissionTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in rows]

    async def records_by_blocked_tools_has_with_verification_tokens_and_teams(
        self, blocked_tools_has: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ObjectPermissionTable"]:
        from prisma.models import LiteLLM_ObjectPermissionTable

        rows: Final = await self._repository.records_by_blocked_tools_has_with_verification_tokens_and_teams(
            blocked_tools_has, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in rows]

    async def update_blocked_tools_by_object_permission_id(
        self, object_permission_id: str, blocked_tools: Sequence[str]
    ) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.update_blocked_tools_by_object_permission_id(
            object_permission_id, list(blocked_tools)
        )
        return rust_database.decode(LiteLLM_ObjectPermissionTable, stored)

    async def delete_by_object_permission_id(self, object_permission_id: str) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.delete_by_object_permission_id(object_permission_id)
        return rust_database.decode(LiteLLM_ObjectPermissionTable, stored)

    async def records_by_object_permission_id_in(
        self, object_permission_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ObjectPermissionTable]":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.records_by_object_permission_id_in(
            list(object_permission_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in stored]

    async def lock_permission_for_agent_grant(self, permission_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_permission_for_agent_grant(permission_id)
        return rust_database.raw_rows(stored)

    async def create_agent_grant(self, permission_id: str, agent_id: str) -> int:
        return await self._repository.create_agent_grant(permission_id, agent_id)

    async def append_agent_grant(self, agent_id: str, permission_id: str) -> int:
        return await self._repository.append_agent_grant(agent_id, permission_id)

    async def create_permissions(self, values: Mapping[str, object]) -> int:
        return await self._repository.create_permissions(
            encode_fields(
                values,
                (
                    "object_permission_id",
                    "mcp_servers",
                    "mcp_access_groups",
                    "mcp_tool_permissions",
                    "vector_stores",
                    "agents",
                    "agent_access_groups",
                    "models",
                    "blocked_tools",
                    "mcp_toolsets",
                    "search_tools",
                    "mcp_tool_search_enabled",
                    "mcp_tool_search_ranking",
                    "mcp_tool_search_embedding_model",
                    "skills",
                ),
                ("mcp_tool_permissions",),
            )
        )

    async def edit_permissions(self, object_permission_id: str, changes: Mapping[str, object]) -> int:
        return await self._repository.edit_permissions(
            object_permission_id,
            encode_fields(
                changes,
                (
                    "mcp_servers",
                    "mcp_access_groups",
                    "mcp_tool_permissions",
                    "vector_stores",
                    "agents",
                    "agent_access_groups",
                    "models",
                    "blocked_tools",
                    "mcp_toolsets",
                    "search_tools",
                    "mcp_tool_search_enabled",
                    "mcp_tool_search_ranking",
                    "mcp_tool_search_embedding_model",
                    "skills",
                ),
                ("mcp_tool_permissions",),
            ),
        )

    async def permissions_for_agents(
        self, agent_ids: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ObjectPermissionTable]":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.permissions_for_agents(
            list(agent_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in stored]

    async def replace_agent_grants(self, permission_id: str, snapshot: Sequence[str], translated: Sequence[str]) -> int:
        return await self._repository.replace_agent_grants(permission_id, list(snapshot), list(translated))

    async def insert_permission(self, values: Mapping[str, object]) -> "LiteLLM_ObjectPermissionTable":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.insert_permission(
            encode_fields(
                values,
                (
                    "object_permission_id",
                    "mcp_servers",
                    "mcp_access_groups",
                    "mcp_tool_permissions",
                    "vector_stores",
                    "agents",
                    "agent_access_groups",
                    "models",
                    "blocked_tools",
                    "mcp_toolsets",
                    "search_tools",
                    "mcp_tool_search_enabled",
                    "mcp_tool_search_ranking",
                    "mcp_tool_search_embedding_model",
                    "skills",
                    "apps",
                ),
                ("mcp_tool_permissions",),
            )
        )
        return LiteLLM_ObjectPermissionTable.model_validate_json(stored)

    async def change_permission(
        self, object_permission_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.change_permission(
            object_permission_id,
            encode_fields(
                changes,
                (
                    "mcp_servers",
                    "mcp_access_groups",
                    "mcp_tool_permissions",
                    "vector_stores",
                    "agents",
                    "agent_access_groups",
                    "models",
                    "blocked_tools",
                    "mcp_toolsets",
                    "search_tools",
                    "mcp_tool_search_enabled",
                    "mcp_tool_search_ranking",
                    "mcp_tool_search_embedding_model",
                    "skills",
                    "apps",
                ),
                ("mcp_tool_permissions",),
            ),
        )
        return rust_database.decode(LiteLLM_ObjectPermissionTable, stored)

    async def upsert_permission(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_ObjectPermissionTable":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.upsert_permission(
            encode_fields(
                insert_values,
                (
                    "object_permission_id",
                    "mcp_servers",
                    "mcp_access_groups",
                    "mcp_tool_permissions",
                    "vector_stores",
                    "agents",
                    "agent_access_groups",
                    "models",
                    "blocked_tools",
                    "mcp_toolsets",
                    "search_tools",
                    "mcp_tool_search_enabled",
                    "mcp_tool_search_ranking",
                    "mcp_tool_search_embedding_model",
                    "skills",
                    "apps",
                ),
                ("mcp_tool_permissions",),
            ),
            encode_fields(
                changes,
                (
                    "mcp_servers",
                    "mcp_access_groups",
                    "mcp_tool_permissions",
                    "vector_stores",
                    "agents",
                    "agent_access_groups",
                    "models",
                    "blocked_tools",
                    "mcp_toolsets",
                    "search_tools",
                    "mcp_tool_search_enabled",
                    "mcp_tool_search_ranking",
                    "mcp_tool_search_embedding_model",
                    "skills",
                    "apps",
                ),
                ("mcp_tool_permissions",),
            ),
        )
        return LiteLLM_ObjectPermissionTable.model_validate_json(stored)

    async def write_profile_grants(self, grants: str, permission_id: str) -> int:
        return await self._repository.write_profile_grants(grants, permission_id)
