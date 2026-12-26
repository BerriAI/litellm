from collections.abc import Mapping, Sequence
from datetime import datetime

from litellm.types.llms.base import LiteLLMBaseModel


class AccessGroupCreateRequest(LiteLLMBaseModel):
    access_group_name: str
    description: str | None = None
    access_model_names: list[str] | None = None
    access_mcp_server_ids: list[str] | None = None
    mcp_tool_permissions: Mapping[str, Sequence[str]] | None = None
    access_agent_ids: list[str] | None = None
    access_skill_names: tuple[str, ...] | None = None
    access_vector_store_ids: tuple[str, ...] | None = None
    access_service_names: tuple[str, ...] | None = None
    assigned_team_ids: list[str] | None = None
    assigned_key_ids: list[str] | None = None


class AccessGroupUpdateRequest(LiteLLMBaseModel):
    access_group_name: str | None = None
    description: str | None = None
    access_model_names: list[str] | None = None
    access_mcp_server_ids: list[str] | None = None
    mcp_tool_permissions: Mapping[str, Sequence[str]] | None = None
    access_agent_ids: list[str] | None = None
    access_skill_names: tuple[str, ...] | None = None
    access_vector_store_ids: tuple[str, ...] | None = None
    access_service_names: tuple[str, ...] | None = None
    assigned_team_ids: list[str] | None = None
    assigned_key_ids: list[str] | None = None


class AccessGroupResource(LiteLLMBaseModel):
    """A resource referenced by an access group. `name` is null when the id no longer resolves or has no alias."""

    id: str
    name: str | None


class AccessGroupResponse(LiteLLMBaseModel):
    access_group_id: str
    access_group_name: str
    description: str | None = None
    access_model_names: list[str]
    access_mcp_server_ids: list[str]
    mcp_tool_permissions: Mapping[str, Sequence[str]] | None = None
    access_agent_ids: list[str]
    access_skill_names: tuple[str, ...] = ()
    access_vector_store_ids: tuple[str, ...] = ()
    access_service_names: tuple[str, ...] = ()
    assigned_team_ids: list[str]
    assigned_key_ids: list[str]
    access_mcp_servers: tuple[AccessGroupResource, ...]
    access_agents: tuple[AccessGroupResource, ...]
    access_vector_stores: tuple[AccessGroupResource, ...]
    assigned_teams: tuple[AccessGroupResource, ...]
    assigned_keys: tuple[AccessGroupResource, ...]
    created_at: datetime
    created_by: str | None = None
    updated_at: datetime
    updated_by: str | None = None
