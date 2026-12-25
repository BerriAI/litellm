import enum
from collections.abc import Iterator, Mapping
from datetime import datetime
from ipaddress import ip_network
from types import MappingProxyType
from typing import Any, Final, Literal  # noqa: TID251  # allowed_routes and metadata stay Any for existing callers

from pydantic import (
    ConfigDict,
    Field,
    PositiveInt,
    StrictBool,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from typing_extensions import TypeIs  # noqa: TID251  # narrows the raw payload a before-validator receives

from litellm.types.proxy.management_endpoints.request_base import GenerateRequestBase, LiteLLM_ObjectPermissionBase
from litellm.types.router import ContentPolicyFallbackRules, UpdateRouterConfig
from litellm.types.utils import LiteLLMPydanticObjectBase


class AllowedVectorStoreIndexItem(LiteLLMPydanticObjectBase):
    index_name: str
    index_permissions: list[Literal["read", "write"]]


def _fallback_targets(rules: ContentPolicyFallbackRules) -> Iterator[object]:
    for rule in rules:
        for targets in rule.values():
            yield from targets


_ALLOWED_IPS: Final[TypeAdapter[list[str] | None]] = TypeAdapter(list[str] | None)  # mutable-ok: validates JSON arrays


class KeyRequestBase(GenerateRequestBase):
    key: str | None = None
    tpd_limit: int | None = None
    default_estimated_output_tokens: PositiveInt | None = None
    default_estimated_output_tokens_per_model: Mapping[str, PositiveInt] | None = None
    budget_id: str | None = None
    end_user_budget_id: str | None = None
    tags: list[str] | None = None
    disable_global_guardrails: bool | None = None
    enable_prompt_caching: bool | None = None
    throttle_on_budget_exceeded: bool | None = None
    enforced_params: list[str] | None = None
    allowed_routes: list[object] | None = []
    allowed_ips: list[str] | None = Field(  # mutable-ok: key update payloads pass the list directly to Prisma
        default=None,
        description="Client IP addresses and CIDR ranges allowed to use this key. An empty list removes the restriction.",
    )

    @field_validator("allowed_ips", mode="before")
    @classmethod
    def validate_allowed_ips(cls, value: object) -> list[str] | None:  # mutable-ok: returns the validated JSON list
        try:
            entries: Final = _ALLOWED_IPS.validate_python(value, strict=True)
            for entry in entries or ():
                ip_network(entry, strict=False)
        except (ValidationError, ValueError) as exc:
            message: Final = "allowed_ips must be a list of valid IP addresses or CIDR ranges"
            try:
                from fastapi import HTTPException
            except ImportError:
                raise ValueError(message) from exc
            raise HTTPException(400, message) from exc
        return entries

    allowed_passthrough_routes: list[object] | None = None
    denied_passthrough_routes: list[str] | None = None
    allowed_vector_store_indexes: list[AllowedVectorStoreIndexItem] | None = None
    rpm_limit_type: Literal["guaranteed_throughput", "best_effort_throughput", "dynamic"] | None = (
        None  # raise an error if 'guaranteed_throughput' is set and we're overallocating rpm
    )
    tpm_limit_type: Literal["guaranteed_throughput", "best_effort_throughput", "dynamic"] | None = (
        None  # raise an error if 'guaranteed_throughput' is set and we're overallocating tpm
    )
    router_settings: UpdateRouterConfig | None = None
    access_group_ids: list[str] | None = None

    @field_validator("router_settings")
    @classmethod
    def content_policy_fallbacks_name_models(
        cls, router_settings: UpdateRouterConfig | None
    ) -> UpdateRouterConfig | None:
        rules: Final = None if router_settings is None else router_settings.content_policy_fallbacks
        if rules is not None and not all(isinstance(target, str) for target in _fallback_targets(rules)):
            raise ValueError(
                'A key\'s content_policy_fallbacks targets must be model names, e.g. [{"gpt-4": ["gpt-4o"]}]'
            )
        return router_settings


class LiteLLMKeyType(str, enum.Enum):
    """
    Enum for key types that determine what routes a key can access
    """

    LLM_API = "llm_api"  # Can call LLM API routes (chat/completions, embeddings, etc.)
    MANAGEMENT = "management"  # Can call management routes (user/team/key management)
    READ_ONLY = "read_only"  # Can only call info/read routes
    DEFAULT = "default"  # Uses default allowed routes


class NewKeyPermission(LiteLLM_ObjectPermissionBase):
    model_config = ConfigDict(frozen=True)

    # Only the atomic key writer can persist grants. Keep them out of ordinary permission writes.
    mcp_auth_profiles: Mapping[str, str] | None = Field(
        default=None,
        max_length=256,
        exclude=True,
        description="Proxy admins can map a listed MCP server ID to a configured profile or default. Omit to inherit.",
    )


class GenerateKeyRequest(KeyRequestBase):
    @field_validator("object_permission", mode="before", json_schema_input_type=NewKeyPermission | None)
    @classmethod
    def parse_new_key_permission(cls, value: object) -> object:
        if _is_mapping(value) and "mcp_auth_profiles" in value:
            return NewKeyPermission.model_validate(value)
        return value

    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    soft_budget: float | None = None
    send_invite_email: bool | None = None
    key_type: LiteLLMKeyType | None = Field(
        default=LiteLLMKeyType.DEFAULT,
        description="Type of key that determines default allowed routes.",
    )
    auto_rotate: bool | None = Field(default=False, description="Whether this key should be automatically rotated")
    rotation_interval: str | None = Field(
        default=None,
        description="How often to rotate this key (e.g., '30d', '90d'). Required if auto_rotate=True",
    )
    organization_id: str | None = None
    project_id: str | None = None

    @field_validator("team_id", "organization_id", "project_id", mode="before")
    @classmethod
    def treat_cleared_id_as_unset(cls, v: object) -> object:
        if v == "":
            return None
        return v


def _is_mapping(value: object) -> TypeIs[Mapping[object, object]]:  # guard-ok: raw before-validator payload
    return isinstance(value, Mapping)


class UpdateKeyRequest(KeyRequestBase):
    fleet_key_id: str | None = Field(default=None, min_length=1, exclude=True)
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    # Note: the defaults of all Params here MUST BE NONE
    # else they will get overwritten
    duration: str | None = None
    spend: float | None = None
    soft_budget: float | None = None
    metadata: dict[Any, Any] | None = None
    lens_enabled: StrictBool | None = Field(
        default=None,
        description=(
            "Enable or disable Lens tracing for this key. Omit to retain its policy or send null to inherit "
            "the team policy. This updates only metadata.lens_enabled and preserves other stored metadata. "
            "When metadata is also supplied, this field takes precedence over metadata.lens_enabled."
        ),
    )
    temp_budget_increase: float | None = None
    temp_budget_expiry: datetime | None = None
    auto_rotate: bool | None = None
    rotation_interval: str | None = None
    organization_id: str | None = None

    project_id: str | None = Field(
        default=None,
        description="Omit to retain the project, send null to detach, or send a project id to assign an unassigned key to a project on the key's team. Moving a key between projects is not supported.",
    )

    @model_validator(mode="before")
    @classmethod
    def drop_blank_team_id(cls, values: object) -> object:
        if _is_mapping(values) and values.get("team_id") == "":
            return MappingProxyType({k: v for k, v in values.items() if k != "team_id"})
        return values

    @field_validator("organization_id", mode="before")
    @classmethod
    def treat_cleared_organization_id_as_unset(cls, v: object) -> object:
        if v == "":
            return None
        return v

    @model_validator(mode="after")
    def validate_temp_budget(self) -> "UpdateKeyRequest":
        if self.temp_budget_increase is not None or self.temp_budget_expiry is not None:
            if self.temp_budget_increase is None or self.temp_budget_expiry is None:
                raise ValueError("temp_budget_increase and temp_budget_expiry must be set together")
        return self

    @model_validator(mode="after")
    def validate_key_identifier(self) -> "UpdateKeyRequest":
        if self.key is None and self.key_alias is None and self.fleet_key_id is None:
            raise ValueError("one of key, key_alias, or fleet_key_id must be provided")
        return self


class RegenerateKeyRequest(GenerateKeyRequest):
    @field_validator("object_permission", mode="before")
    @classmethod
    def parse_new_key_permission(cls, value: object) -> object:
        return value

    # This needs to be different from UpdateKeyRequest, because "key" is optional for this
    key: str | None = None
    new_key: str | None = None
    duration: str | None = None
    spend: float | None = None
    metadata: dict[Any, Any] | None = None
    new_master_key: str | None = None
    grace_period: str | None = None  # Duration to keep old key valid (e.g. "24h", "2d"); None = immediate revoke
