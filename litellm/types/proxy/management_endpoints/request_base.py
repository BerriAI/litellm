from collections.abc import Mapping, Sequence
from typing import (
    Annotated,
    Any,  # noqa: TID251  # metadata and models stay Any so existing callers keep type-checking
    Final,
)

from pydantic import (
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.budget import BudgetLimitList
from litellm.types.mcp import MCPToolSearchEmbeddingModel, MCPToolSearchRanking
from litellm.types.utils import LiteLLMPydanticObjectBase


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

    @model_validator(mode="before")
    @classmethod
    def reject_unsupported_profile_grants(cls, value: object) -> object:
        if cls is LiteLLM_ObjectPermissionBase and (as_str_mapping(value) or {}).get("mcp_auth_profiles") is not None:
            raise ValueError("mcp_auth_profiles can only be set on keys, teams and agents")
        return value


class PermissionWithAccounts(LiteLLM_ObjectPermissionBase):
    # ``exclude`` keeps the map out of ordinary permission writes.

    model_config = ConfigDict(frozen=True)

    mcp_auth_profiles: Mapping[str, str] | None = Field(
        default=None,
        max_length=256,
        exclude=True,
        repr=False,  # management alerts print the request
        description="Proxy admins can map a listed MCP server ID to a configured profile or default. Omit to inherit.",
    )


_SHORT_MAP: Final[TypeAdapter[Mapping[str, str] | None]] = TypeAdapter(
    Mapping[
        Annotated[str, StringConstraints(strict=True, max_length=256)],
        Annotated[str, StringConstraints(strict=True, max_length=64)],
    ]
    | None
)


def parse_account_permission(value: object) -> object:
    """Keep a sent account map on the request. The refusal never repeats the value."""
    sent: Final = as_str_mapping(value)
    if sent is None or "mcp_auth_profiles" not in sent:
        return value
    try:
        _SHORT_MAP.validate_python(sent["mcp_auth_profiles"])
    except ValidationError:
        raise ValueError("mcp_auth_profiles must map MCP server ids to account ids, both short strings") from None
    return PermissionWithAccounts.model_validate(value)


def with_sent_permission(
    dumped: Mapping[str, object], sent: LiteLLM_ObjectPermissionBase | None
) -> Mapping[str, object]:
    """A dumped request with the sent permission itself put back: the dump drops its account map."""
    return {**dumped, "object_permission": sent} if "object_permission" in dumped else dumped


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
