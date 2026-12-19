"""
Pydantic models for Memory management endpoints.
"""

from datetime import datetime

from pydantic import ConfigDict, Field, model_validator

from litellm.types.llms.base import LiteLLMBaseModel


class LiteLLM_MemoryRow(LiteLLMBaseModel):
    memory_id: str
    key: str
    value: str
    metadata: object | None = None
    user_id: str | None = None
    team_id: str | None = None
    created_at: datetime | None = None
    created_by: str | None = None
    updated_at: datetime | None = None
    updated_by: str | None = None


def _has_scoped_fields(data: object) -> bool:
    return isinstance(data, dict) and any(field in data for field in ("content", "scope", "scope_id"))


class _KeyValueRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    @model_validator(mode="before")
    @classmethod
    def check_memory_shape(cls, data: object) -> object:
        if _has_scoped_fields(data):
            raise ValueError("Use content for scoped memory. Do not mix it with key/value fields.")
        return data


class MemoryCreateRequest(_KeyValueRequest):
    key: str = Field(..., description="Memory key (acts as the namespace in the URL).")
    value: str = Field(..., description="Memory content. Typically markdown/text for LLM context.")
    metadata: object | None = Field(
        default=None,
        description="Optional JSON metadata (tags, structured fields).",
    )
    user_id: str | None = Field(
        default=None,
        description="Scope to this user. Defaults to the caller's user_id.",
    )
    team_id: str | None = Field(
        default=None,
        description="Scope to this team. Defaults to the caller's team_id.",
    )


class MemoryUpdateRequest(_KeyValueRequest):
    value: str | None = None
    metadata: object | None = None
    # Only honored on create (when the row doesn't yet exist) and only for
    # PROXY_ADMIN callers — mirrors MemoryCreateRequest so admins can bootstrap
    # rows scoped to another user/team via PUT, not just POST.
    user_id: str | None = None
    team_id: str | None = None


class MemoryListResponse(LiteLLMBaseModel):
    memories: list[LiteLLM_MemoryRow]
    total: int


class MemoryDeleteResponse(LiteLLMBaseModel):
    key: str
    deleted: bool
