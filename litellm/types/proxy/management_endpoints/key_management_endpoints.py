from collections.abc import Mapping
from datetime import datetime
from typing import Final, Literal, TypeAlias

from pydantic import ConfigDict, Field, field_validator, model_validator
from typing_extensions import ReadOnly, TypedDict

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.types.llms.base import LiteLLMBaseModel, LiteLLMPydanticObjectBase
from litellm.types.proxy.management_endpoints.auth_field_switch import auth_profile_admin_enabled
from litellm.types.proxy.management_endpoints.internal_user_endpoints import InsensitiveContains
from litellm.types.proxy.management_endpoints.key_requests import (
    GenerateKeyRequest,
    RegenerateKeyRequest,
    UpdateKeyRequest,
)
from litellm.types.proxy.management_endpoints.request_base import (
    LiteLLM_ObjectPermissionBase,
    parse_account_permission,
)


class KeyTokenWhere(TypedDict):
    token: ReadOnly[str]


class KeyAliasContainsWhere(TypedDict):
    key_alias: ReadOnly[InsensitiveContains]


class KeySearchWhere(TypedDict):
    """Prisma filter behind `/key/list?search=`: exact token or case-insensitive alias substring."""

    OR: ReadOnly[tuple[KeyTokenWhere, KeyAliasContainsWhere]]


class BulkUpdateKeyRequestItem(LiteLLMBaseModel):
    """One /key/bulk_update item; only the fields it carries are written."""

    key: str  # Key identifier (token)
    budget_id: str | None = None  # Budget ID associated with the key
    max_budget: float | None = None  # Max budget for key
    budget_duration: str | None = None
    user_id: str | None = None
    team_id: str | None = None  # Team ID associated with key
    tags: list[str] | None = None  # Tags for organizing keys
    object_permission: LiteLLM_ObjectPermissionBase | None = None

    _keep_accounts = field_validator("object_permission", mode="before")(parse_account_permission)


class BulkUpdateKeyRequest(LiteLLMBaseModel):
    """Request for bulk key updates"""

    keys: list[BulkUpdateKeyRequestItem]


class SuccessfulKeyUpdate(LiteLLMBaseModel):
    """Successfully updated key with its updated information"""

    key: str
    key_info: dict[str, object]


class FailedKeyUpdate(LiteLLMBaseModel):
    """Failed key update with reason"""

    key: str
    key_info: dict[str, object] | None = None
    failed_reason: str


class BulkUpdateKeyResponse(LiteLLMBaseModel):
    """Response for bulk key update operations"""

    total_requested: int
    successful_updates: list[SuccessfulKeyUpdate]
    failed_updates: list[FailedKeyUpdate]


class KeyUpdateFields(LiteLLMBaseModel):
    """Allowlist of bulk-broadcastable fields for /team/key/bulk_update; `extra="forbid"` blocks RBAC/ownership/scope mutations even by team admins."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    # Budgets
    max_budget: float | None = None
    budget_id: str | None = None
    budget_duration: str | None = None
    budget_limits: list[object] | None = None
    model_max_budget: dict[str, object] | None = None

    # Rate limits
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    model_tpm_limit: dict[str, object] | None = None
    model_rpm_limit: dict[str, object] | None = None
    max_parallel_requests: int | None = None
    rpm_limit_type: Literal["guaranteed_throughput", "best_effort_throughput", "dynamic"] | None = None
    tpm_limit_type: Literal["guaranteed_throughput", "best_effort_throughput", "dynamic"] | None = None

    # Temporary budget grants (auto-expire). `spend` deliberately omitted — bulk-zeroing it bypasses budget enforcement; admin-only via /key/update.
    temp_budget_increase: float | None = None
    temp_budget_expiry: datetime | None = None

    # Expiry
    duration: str | None = None

    # Operational metadata
    tags: list[str] | None = None
    metadata: dict[str, object] | None = None

    @model_validator(mode="before")
    @classmethod
    def name_who_takes_accounts(cls, values: object) -> object:
        sent: Final = as_str_mapping((as_str_mapping(values) or {}).get("object_permission"))
        if auth_profile_admin_enabled() and sent is not None and sent.get("mcp_auth_profiles") is not None:
            raise ValueError("mcp_auth_profiles can only be set on keys, teams and agents")
        return values

    @model_validator(mode="after")
    def validate_temp_budget(self) -> "KeyUpdateFields":
        if self.temp_budget_increase is not None or self.temp_budget_expiry is not None:
            if self.temp_budget_increase is None or self.temp_budget_expiry is None:
                raise ValueError("temp_budget_increase and temp_budget_expiry must be set together")
        return self

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "KeyUpdateFields":
        # Reject empty payload — would iterate every key with no-op writes.
        if not self.model_fields_set:
            raise ValueError("update_fields must specify at least one field to update.")
        return self


class BulkUpdateTeamKeysRequest(LiteLLMBaseModel):
    """Apply one update payload to many keys inside a team; provide either `key_ids` or `all_keys_in_team=True`."""

    team_id: str
    key_ids: list[str] | None = None
    all_keys_in_team: bool = False
    update_fields: KeyUpdateFields

    @model_validator(mode="after")
    def validate_selection(self) -> "BulkUpdateTeamKeysRequest":
        has_key_ids: Final = self.key_ids is not None and len(self.key_ids) > 0
        if has_key_ids and self.all_keys_in_team:
            raise ValueError("Provide either `key_ids` or `all_keys_in_team=True`, not both.")
        if not has_key_ids and not self.all_keys_in_team:
            raise ValueError("Must provide either `key_ids` (non-empty) or `all_keys_in_team=True`.")
        return self


class BulkGenerateTeamKeyFields(LiteLLMBaseModel):
    """Settings every key created by /team/key/bulk_generate shares; `extra="forbid"` keeps scope and ownership fields out."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    duration: str | None = None
    models: tuple[str, ...] | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    max_parallel_requests: int | None = None
    tags: tuple[str, ...] | None = None
    metadata: Mapping[str, object] | None = None


BULK_GENERATE_USER_ID_PLACEHOLDER: Final = "{user_id}"
BULK_GENERATE_TEAM_ID_PLACEHOLDER: Final = "{team_id}"


class BulkGenerateTeamKeysRequest(LiteLLMBaseModel):
    """Create one key per team member; provide either `user_ids` or `all_members_without_key=True`."""

    model_config = ConfigDict(frozen=True)

    team_id: str
    user_ids: tuple[str, ...] | None = None
    all_members_without_key: bool = False
    key_fields: BulkGenerateTeamKeyFields = Field(default_factory=BulkGenerateTeamKeyFields)
    key_alias_template: str | None = Field(
        default=None,
        description="Alias given to each key. Must contain `{user_id}`, and may contain `{team_id}`.",
    )
    send_invite_email: bool = False

    @model_validator(mode="after")
    def validate_selection(self) -> "BulkGenerateTeamKeysRequest":
        has_user_ids: Final = self.user_ids is not None and len(self.user_ids) > 0
        if has_user_ids and self.all_members_without_key:
            raise ValueError("Provide either `user_ids` or `all_members_without_key=True`, not both.")
        if not has_user_ids and not self.all_members_without_key:
            raise ValueError("Must provide either `user_ids` (non-empty) or `all_members_without_key=True`.")
        return self

    @model_validator(mode="after")
    def validate_key_alias_template(self) -> "BulkGenerateTeamKeysRequest":
        if self.key_alias_template is not None and BULK_GENERATE_USER_ID_PLACEHOLDER not in self.key_alias_template:
            raise ValueError("key_alias_template must contain `{user_id}` so every key gets a different alias.")
        return self


class BulkGeneratedTeamKey(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    key: str
    token_id: str | None = None
    key_alias: str | None = None
    expires: datetime | None = None
    email_status: Literal["sent", "not_sent", "not_requested"]
    email_not_sent_reason: str | None = None


class SkippedTeamKeyMember(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    reason: str


class FailedTeamKeyMember(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str | None
    user_email: str | None = None
    failed_reason: str


class BulkGenerateTeamKeysResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    total_requested: int
    created_keys: tuple[BulkGeneratedTeamKey, ...]
    skipped_members: tuple[SkippedTeamKeyMember, ...]
    failed_members: tuple[FailedTeamKeyMember, ...]
    members_remaining: int = Field(
        default=0,
        description="Members without a key that this call left for the next one because of the batch limit.",
    )


CustomKeyPolicyOperation: TypeAlias = Literal["generate", "update", "regenerate"]


class CustomKeyPolicyRequest(LiteLLMPydanticObjectBase):
    """What `general_settings.custom_key_policy` receives.

    `effective_key` is the verification token row as it will be written: the existing row overlaid with the
    requested changes, with `duration` resolved to `expires` and `budget_duration` to `budget_reset_at`. Values the
    proxy fills in after the policy stay at their defaults: `token`, `key_name`, `created_by`, `updated_by` and the
    soft-budget `budget_id` on generate, the rotated token on regenerate, and the `object_permission` relation on
    every operation (`object_permission_id` is set; read `request.object_permission` for the requested change).
    """

    model_config = ConfigDict(protected_namespaces=(), frozen=True)

    operation: CustomKeyPolicyOperation
    existing_key: LiteLLM_VerificationToken | None
    effective_key: LiteLLM_VerificationToken
    request: GenerateKeyRequest | UpdateKeyRequest | RegenerateKeyRequest
