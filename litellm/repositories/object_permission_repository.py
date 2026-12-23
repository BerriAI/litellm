"""
ObjectPermission repository for database operations on LiteLLM_ObjectPermissionTable.
"""

from typing import TYPE_CHECKING, Final

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.repositories import rust_database
from litellm.repositories.base_repository import BaseRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.rust_bridge._rust import RustObjectPermissionRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models


class _ObjectPermissionTable(PrismaTableRepository["prisma_models.LiteLLM_ObjectPermissionTable"]):
    table_name = "litellm_objectpermissiontable"


class ObjectPermissionRepository(BaseRepository[LiteLLM_ObjectPermissionTable]):
    """Repository for object permission database operations."""

    @property
    def table(self) -> TableActions["prisma_models.LiteLLM_ObjectPermissionTable"]:
        return _ObjectPermissionTable(self._prisma_client).table

    @property
    def writer_table(self) -> TableActions["prisma_models.LiteLLM_ObjectPermissionTable"]:
        """For a read a write is merged over, which a lagging replica would get wrong."""
        return _ObjectPermissionTable(self._prisma_client, use_writer=True).table

    @property
    def model_class(self) -> type[LiteLLM_ObjectPermissionTable]:
        return LiteLLM_ObjectPermissionTable

    async def find_by_object_permission_id(
        self, object_permission_id: str, *, use_writer: bool = False
    ) -> LiteLLM_ObjectPermissionTable | None:
        """The object permission, from the writer when ``use_writer`` is set."""
        return rust_database.decode(
            LiteLLM_ObjectPermissionTable,
            await rust_database.required_repository(RustObjectPermissionRepository).find_by_object_permission_id(
                object_permission_id, use_writer=use_writer
            ),
        )

    async def find_by_id(
        self, object_permission_id: str, id_field: str = "object_permission_id"
    ) -> LiteLLM_ObjectPermissionTable | None:
        return await super().find_by_id(object_permission_id, id_field)

    async def create_permission(
        self,
        mcp_servers: list[str] | None = None,
        mcp_access_groups: list[str] | None = None,
        mcp_tool_permissions: dict[str, list[str]] | None = None,
        vector_stores: list[str] | None = None,
        agents: list[str] | None = None,
        agent_access_groups: list[str] | None = None,
        models: list[str] | None = None,
        blocked_tools: list[str] | None = None,
        mcp_toolsets: list[str] | None = None,
        search_tools: list[str] | None = None,
        skills: list[str] | None = None,
    ) -> LiteLLM_ObjectPermissionTable:
        """Create a new object permission record."""
        data: Final[dict[str, object]] = {}
        if mcp_servers is not None:
            data["mcp_servers"] = mcp_servers
        if mcp_access_groups is not None:
            data["mcp_access_groups"] = mcp_access_groups
        if mcp_tool_permissions is not None:
            data["mcp_tool_permissions"] = mcp_tool_permissions
        if vector_stores is not None:
            data["vector_stores"] = vector_stores
        if agents is not None:
            data["agents"] = agents
        if agent_access_groups is not None:
            data["agent_access_groups"] = agent_access_groups
        if models is not None:
            data["models"] = models
        if blocked_tools is not None:
            data["blocked_tools"] = blocked_tools
        if mcp_toolsets is not None:
            data["mcp_toolsets"] = mcp_toolsets
        if search_tools is not None:
            data["search_tools"] = search_tools
        if skills is not None:
            data["skills"] = skills

        return await self.create(data)

    async def update_permission(
        self,
        object_permission_id: str,
        mcp_servers: list[str] | None = None,
        mcp_access_groups: list[str] | None = None,
        mcp_tool_permissions: dict[str, list[str]] | None = None,
        vector_stores: list[str] | None = None,
        agents: list[str] | None = None,
        agent_access_groups: list[str] | None = None,
        models: list[str] | None = None,
        blocked_tools: list[str] | None = None,
        mcp_toolsets: list[str] | None = None,
        search_tools: list[str] | None = None,
        skills: list[str] | None = None,
    ) -> LiteLLM_ObjectPermissionTable | None:
        """Update an object permission record."""
        data: Final[dict[str, object]] = {}
        if mcp_servers is not None:
            data["mcp_servers"] = mcp_servers
        if mcp_access_groups is not None:
            data["mcp_access_groups"] = mcp_access_groups
        if mcp_tool_permissions is not None:
            data["mcp_tool_permissions"] = mcp_tool_permissions
        if vector_stores is not None:
            data["vector_stores"] = vector_stores
        if agents is not None:
            data["agents"] = agents
        if agent_access_groups is not None:
            data["agent_access_groups"] = agent_access_groups
        if models is not None:
            data["models"] = models
        if blocked_tools is not None:
            data["blocked_tools"] = blocked_tools
        if mcp_toolsets is not None:
            data["mcp_toolsets"] = mcp_toolsets
        if search_tools is not None:
            data["search_tools"] = search_tools
        if skills is not None:
            data["skills"] = skills

        return await self.update(object_permission_id, data, id_field="object_permission_id")

    async def delete_permission(self, object_permission_id: str) -> LiteLLM_ObjectPermissionTable | None:
        """Delete an object permission record."""
        return await self.delete(object_permission_id, id_field="object_permission_id")
