from collections.abc import Mapping
from datetime import datetime
from typing import Final, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from litellm.models.team import LiteLLM_DeletedTeamTable, LiteLLM_TeamTable, Member
from litellm.models.team_membership import LiteLLM_TeamMembership
from litellm.proxy.common_utils.timezone_utils import budget_duration_error
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.auth.user_roles import KeyManagementRoutes
from litellm.types.proxy.management_endpoints.management_v1 import ResourceResponse
from litellm.types.utils import LiteLLMPydanticObjectBase

TeamIdSearchMatch = Literal["exact", "prefix"]

MAX_BULK_TEAM_MEMBER_DELETES: Final = 500

MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES: Final = 500


def _is_none(value: object) -> bool:
    return value is None


class MemberDeleteRequest(LiteLLMPydanticObjectBase):
    user_id: str | None = None
    user_email: str | None = None

    @model_validator(mode="before")
    @classmethod
    def check_user_info(cls, values: Mapping[str, object]) -> Mapping[str, object]:
        if values.get("user_id") is None and values.get("user_email") is None:
            raise ValueError("Either user id or user email must be provided")
        return values


class GetTeamMemberPermissionsRequest(LiteLLMBaseModel):
    """Request to get the team member permissions for a team"""

    team_id: str


class GetTeamMemberPermissionsResponse(LiteLLMBaseModel):
    """Response to get the team member permissions for a team"""

    team_id: str
    """
    The team id that the permissions are for
    """

    team_member_permissions: list[str] | None = Field(default=[])
    """
    The team member permissions currently set for the team
    """

    all_available_permissions: list[str]
    """
    All available team member permissions
    """


class UpdateTeamMemberPermissionsRequest(LiteLLMBaseModel):
    """Request to update the team member permissions for a team"""

    team_id: str
    team_member_permissions: list[str]


class BulkUpdateTeamMemberPermissionsRequest(LiteLLMBaseModel):
    """Request to bulk-update team member permissions across teams."""

    permissions: list[KeyManagementRoutes]
    """Permissions to append to the target teams (duplicates are skipped)."""

    team_ids: list[str] | None = None
    """Specific team IDs to update. Required unless apply_to_all_teams is True."""

    apply_to_all_teams: bool = False
    """When True, update all teams. Mutually exclusive with team_ids."""


class BulkUpdateTeamMemberPermissionsResponse(LiteLLMBaseModel):
    """Response for bulk team member permissions update."""

    message: str
    teams_updated: int
    permissions_appended: list[str] | None = None


class TeamListCallerMembership(LiteLLMBaseModel):
    """The calling user's own spend and effective member budget in a team."""

    spend: float = 0.0
    max_budget: float | None = None
    budget_reset_at: datetime | None = None

    model_config = ConfigDict(frozen=True)


class TeamListItem(LiteLLM_TeamTable):
    """A team item in the paginated list response, enriched with computed fields."""

    members_count: int = 0
    keys_count: int = 0
    caller_membership: TeamListCallerMembership | None = None
    # Resources inherited from access groups (separate from direct assignments)
    access_group_models: list[str] | None = None
    access_group_mcp_server_ids: list[str] | None = None
    access_group_agent_ids: list[str] | None = None
    access_group_skill_names: tuple[str, ...] | None = None


class TeamListResponse(LiteLLMBaseModel):
    """Response to get the list of teams"""

    teams: list[TeamListItem | LiteLLM_TeamTable | LiteLLM_DeletedTeamTable]
    total: int
    page: int
    page_size: int
    total_pages: int


class BulkTeamMemberAddRequest(LiteLLMBaseModel):
    """Request for bulk team member addition"""

    team_id: str
    members: list[Member] | None = None  # List of members to add
    all_users: bool | None = False  # Flag to add all users on Proxy to the team
    max_budget_in_team: float | None = None


class TeamMemberAddResult(LiteLLMBaseModel):
    """Result of a single team member add operation"""

    user_id: str | None = None
    user_email: str | None = None
    success: bool
    error: str | None = None
    updated_user: dict[str, object] | None = None
    updated_team_membership: dict[str, object] | None = None


class BulkTeamMemberAddResponse(LiteLLMBaseModel):
    """Response for bulk team member add operations"""

    team_id: str
    results: list[TeamMemberAddResult]
    total_requested: int
    successful_additions: int
    failed_additions: int
    updated_team: dict[str, object] | None = None


class TeamMemberRef(MemberDeleteRequest):
    """One member, named by exactly one of `user_id` or `user_email`."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def one_identifier(self) -> "TeamMemberRef":
        if self.user_id is not None and self.user_email is not None:
            raise ValueError("Each member must be identified by exactly one of user_id or user_email")
        return self


class BulkTeamMemberDeleteRequest(LiteLLMBaseModel):
    """Body of `POST /management/v1/teams/{team_id}/members/bulk_delete`."""

    model_config = ConfigDict(extra="forbid")

    members: tuple[TeamMemberRef, ...] = Field(min_length=1, max_length=MAX_BULK_TEAM_MEMBER_DELETES)


class TeamMemberDeleteResult(LiteLLMBaseModel):
    """Outcome for one requested member, in request order."""

    user_id: str | None = None
    user_email: str | None = None
    success: bool
    error: str | None = None


class BulkTeamMemberDeleteResponse(ResourceResponse[tuple[TeamMemberDeleteResult, ...]]):
    """`{data: [...]}` with one `TeamMemberDeleteResult` per requested member, in request order."""


class TeamMemberBudgetPatch(TeamMemberRef):
    """One member's per-member limits, merge-patch style: a field left out of the row is
    untouched, a field sent as null is cleared, and clearing the last limit drops the
    member back to the team default."""

    max_budget_in_team: float | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    budget_duration: str | None = None
    allowed_models: tuple[str, ...] | None = None

    @field_validator("budget_duration")
    @classmethod
    def persistable_budget_duration(cls, value: str | None) -> str | None:
        error: Final = budget_duration_error(value)
        if error is not None:
            raise ValueError(error)
        return value


class BulkTeamMemberBudgetUpdateRequest(LiteLLMBaseModel):
    """Body of `POST /management/v1/teams/{team_id}/members/bulk_update`."""

    model_config = ConfigDict(extra="forbid")

    members: tuple[TeamMemberBudgetPatch, ...] = Field(min_length=1, max_length=MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES)


class TeamMemberBudgetUpdateResult(LiteLLMBaseModel):
    """Outcome for one requested member, in request order, carrying the limits in force
    after the write rather than the ones that were asked for."""

    user_id: str | None = None
    user_email: str | None = None
    success: bool
    error: str | None = None
    budget_id: str | None = None
    max_budget: float | None = None
    max_budget_source: Literal["member", "team_default"] | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    budget_duration: str | None = None
    allowed_models: tuple[str, ...] | None = None


class BulkTeamMemberBudgetUpdateResponse(ResourceResponse[tuple[TeamMemberBudgetUpdateResult, ...]]):
    """`{data: [...]}` with one `TeamMemberBudgetUpdateResult` per requested member, in request order."""


class TeamMemberInfoResponse(LiteLLM_TeamMembership):
    """Response for GET /team/{team_id}/members/me — caller's own membership row."""

    role: str | None = None
    user_email: str | None = None
    team_alias: str | None = None
    effective_max_budget: float | None = Field(default=None, exclude_if=_is_none)


class TeamMetadataFieldSchema(LiteLLMBaseModel):
    """One declared team metadata field from ``general_settings.team_metadata_schema``.

    Advisory only: the UI uses it to prepopulate the team metadata form.
    Enforcement stays with ``custom_team_metadata_validate``.
    """

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    label: str | None = None


class TeamMetadataSchemaResponse(LiteLLMBaseModel):
    """Response for GET /team/metadata_schema; ``fields`` is empty when no schema is configured."""

    fields: tuple[TeamMetadataFieldSchema, ...]


class AvailableTeamMember(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["admin", "user"]


class AvailableTeam(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    team_id: str
    team_alias: str | None
    models: tuple[str, ...]
    max_budget: float | None
    members_with_roles: tuple[AvailableTeamMember, ...]

    @classmethod
    def from_team_table(cls, team: LiteLLM_TeamTable) -> "AvailableTeam":
        return cls(
            team_id=team.team_id,
            team_alias=team.team_alias,
            models=tuple(team.models),
            max_budget=team.max_budget,
            members_with_roles=tuple(AvailableTeamMember(role=member.role) for member in team.members_with_roles),
        )


class TeamUserSpendRow(LiteLLMBaseModel):
    team_id: str
    team_alias: str | None = None
    user_id: str
    user_email: str | None = None
    user_alias: str | None = None
    spend: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    api_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0


class TeamUserSpendResponse(LiteLLMBaseModel):
    start_date: str
    end_date: str
    results: tuple[TeamUserSpendRow, ...]
