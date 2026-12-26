"""
Object permission table model.

Canonical definition for ``litellm_objectpermissiontable``. Re-exported from
``litellm.proxy._types`` for backwards compatibility.
"""

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Final

from pydantic import Field, GetJsonSchemaHandler, StrictStr, TypeAdapter, ValidationError, field_validator
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from litellm.types.llms.base import LiteLLMPydanticObjectBase


class StoredProfileGrantError(str, Enum):
    UNREADABLE = "unreadable"  # the stored map is not one
    UNAVAILABLE = "unavailable"  # the map could not be read; only answers carry it, so nothing may replace it

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        shown: Final = handler.resolve_ref_schema(handler(core_schema))
        shown["enum"] = [value for value in shown["enum"] if value != cls.UNAVAILABLE.value]
        return shown


_PROFILE_GRANTS: Final = TypeAdapter(Mapping[StrictStr, StrictStr])


def _no_grants(value: object) -> bool:
    return value is None or value == {}


class LiteLLM_ObjectPermissionTable(LiteLLMPydanticObjectBase):
    """Represents a LiteLLM_ObjectPermissionTable record"""

    object_permission_id: str
    mcp_servers: list[str] | None = []
    mcp_access_groups: list[str] | None = []
    mcp_tool_permissions: dict[str, list[str]] | None = None
    vector_stores: list[str] | None = []
    agents: list[str] | None = []
    agent_access_groups: list[str] | None = []
    models: list[str] | None = []
    mcp_toolsets: list[str] | None = None
    blocked_tools: list[str] | None = []
    search_tools: list[str] | None = []
    mcp_tool_search_enabled: bool | None = None
    mcp_tool_search_ranking: str | None = None
    mcp_tool_search_embedding_model: str | None = None
    skills: list[str] | None = None
    apps: Sequence[str] | None = None
    services: Sequence[str] | None = None
    mcp_auth_profiles: Mapping[str, str] | StoredProfileGrantError | None = Field(default=None, exclude_if=_no_grants)

    @field_validator("mcp_auth_profiles", mode="before")
    @classmethod
    def _read_profile_grants(cls, value: object) -> Mapping[str, str] | StoredProfileGrantError | None:
        if value is None:
            return None
        if value == StoredProfileGrantError.UNAVAILABLE:
            return StoredProfileGrantError.UNAVAILABLE
        try:
            return _PROFILE_GRANTS.validate_python(value) or None
        except ValidationError:
            return StoredProfileGrantError.UNREADABLE
