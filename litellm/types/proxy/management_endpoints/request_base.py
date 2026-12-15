import typing
from collections.abc import Mapping, Sequence
from typing import Any  # noqa: TID251  # metadata and models stay Any so existing callers keep type-checking

from pydantic import ConfigDict, ModelWrapValidatorHandler, PrivateAttr, field_validator, model_validator
from typing_extensions import Self

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.budget import BudgetLimitList
from litellm.types.mcp import MCPToolSearchEmbeddingModel, MCPToolSearchRanking
from litellm.types.utils import LiteLLMPydanticObjectBase

MCP_AUTH_PROFILES_FIELD: typing.Final = "mcp_auth_profiles"


def carries_auth_profile_grants(fields: Mapping[str, object]) -> bool:
    return fields.get(MCP_AUTH_PROFILES_FIELD) is not None


class LiteLLM_ObjectPermissionBase(LiteLLMPydanticObjectBase):
    mcp_servers: list[str] | None = None
    mcp_access_groups: list[str] | None = None
    mcp_tool_permissions: dict[str, list[str]] | None = None
    mcp_toolsets: list[str] | None = None
    blocked_tools: list[str] | None = None
    vector_stores: list[str] | None = None
    agents: list[str] | None = None
    agent_access_groups: list[str] | None = None
    models: list[str] | None = None
    search_tools: list[str] | None = None
    mcp_tool_search_enabled: bool | None = None
    mcp_tool_search_ranking: MCPToolSearchRanking | None = None
    mcp_tool_search_embedding_model: MCPToolSearchEmbeddingModel | None = None
    skills: list[str] | None = None
    apps: Sequence[str] | None = None
    _auth_profile_grant_fields: Mapping[str, object] = PrivateAttr(default_factory=dict)

    @property
    def sends_auth_profile_grants(self) -> bool:
        return carries_auth_profile_grants(self._auth_profile_grant_fields)

    @property
    def auth_profile_grant_fields(self) -> Mapping[str, object]:
        return self._auth_profile_grant_fields

    @model_validator(mode="wrap")
    @classmethod
    def _set_aside_auth_profile_grants(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        fields: typing.Final = as_str_mapping(data)
        if fields is None or MCP_AUTH_PROFILES_FIELD not in fields:
            return handler(data)
        permission: typing.Final = handler({k: v for k, v in fields.items() if k != MCP_AUTH_PROFILES_FIELD})
        permission._auth_profile_grant_fields = {MCP_AUTH_PROFILES_FIELD: fields[MCP_AUTH_PROFILES_FIELD]}
        return permission


class GenerateRequestBase(LiteLLMPydanticObjectBase):
    """
    Overlapping schema between key and user generate/update requests
    """

    key_alias: str | None = None
    duration: str | None = None
    models: list[Any] | None = []
    spend: float | None = 0
    max_budget: float | None = None
    user_id: str | None = None
    team_id: str | None = None
    agent_id: str | None = None
    max_parallel_requests: int | None = None
    metadata: dict[Any, Any] | None = {}
    tpm_limit: int | None = None
    rpm_limit: int | None = None

    budget_duration: str | None = None
    budget_limits: BudgetLimitList | None = None
    allowed_cache_controls: list[object] | None = []
    config: dict[object, object] | None = {}
    permissions: dict[object, object] | None = {}
    model_max_budget: dict[object, object] | None = {}  # {"gpt-4": 5.0, "gpt-3.5-turbo": 5.0}, defaults to {}
    budget_fallbacks: dict[str, list[str]] | None = None

    model_config = ConfigDict(protected_namespaces=())
    model_rpm_limit: dict[object, object] | None = None
    model_tpm_limit: dict[object, object] | None = None
    mcp_rpm_limit: dict[str, int] | None = None
    tag_rpm_limit: dict[str, int] | None = None
    guardrails: list[str] | None = None
    policies: list[str] | None = None
    prompts: list[str] | None = None
    blocked: bool | None = None
    aliases: dict[object, object] | None = {}
    object_permission: LiteLLM_ObjectPermissionBase | None = None

    @field_validator("max_budget", mode="before")
    @classmethod
    def check_max_budget(cls, v: object) -> object:
        if v == "":
            return None
        return v
