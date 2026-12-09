from collections.abc import Mapping
from datetime import datetime
from typing import Final, Literal, TypeAlias

from pydantic import ConfigDict, Field, ModelWrapValidatorHandler, SecretStr, ValidationError, model_validator
from pydantic_core import InitErrorDetails, PydanticCustomError

from litellm.models.skill_submission import SubmissionOperation, SubmissionStatus
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.claude_code_endpoints import PluginAuthor

SkillSortField: TypeAlias = Literal[
    "name",
    "download_count",
    "updated_at",
    "created_at",
    "created_by",
    "published_by",
    "approved_by",
    "security_scan_passed",
]


class SkillHubSkill(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    description: str | None = None
    version: str | None = None
    updated_at: datetime | None = None
    created_at: datetime | None = None
    created_by: str | None = None
    approved_by: str | None = None
    published_by: str | None = None
    security_scan_passed: bool = False
    visibility: Literal["public", "private"]
    source: Mapping[str, str]
    download_url: str | None = None
    content_url: str | None = None
    domain: str | None = None
    namespace: str | None = None
    keywords: tuple[str, ...] | None = None
    author: PluginAuthor | None = None
    category: str | None = None
    homepage: str | None = None
    download_count: int | None = Field(None, description="Gateway ZIP downloads, including repeat downloads")


class SkillHubList(LiteLLMBaseModel):
    tags: tuple[str, ...] = ()
    model_config = ConfigDict(frozen=True)

    skills: tuple[SkillHubSkill, ...]
    count: int
    next_offset: int | None


class SkillHubUpload(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., pattern=r"^[a-z0-9-]+$", description="Registry skill name")
    version: str | None = Field("1.0.0", description="Semantic version, defaults to 1.0.0 on creation")
    description: str | None = None
    author: PluginAuthor | None = None
    homepage: str | None = None
    keywords: tuple[str, ...] | None = None
    category: str | None = None
    domain: str | None = None
    namespace: str | None = None


class SkillHubRegistration(SkillHubUpload):
    source: Mapping[str, str] = Field(description="Repository or HTTPS archive source reference")


class ImportSkillRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    @model_validator(mode="wrap")
    @classmethod
    def _redact_errors(
        cls, value: object, handler: ModelWrapValidatorHandler["ImportSkillRequest"]
    ) -> "ImportSkillRequest":
        try:
            return handler(value)
        except ValidationError as exc:
            errors: Final = [
                InitErrorDetails(
                    type=PydanticCustomError("import_skill", "{message}", {"message": error["msg"]}),
                    loc=error["loc"],
                    input=None,
                )
                for error in exc.errors(include_input=False, include_context=False)
            ]
            raise ValidationError.from_exception_data(cls.__name__, errors) from None

    url: str = Field(
        description="HTTPS skills.sh skill URL, github.com or gitlab.com repository URL, or another Git host URL"
    )
    skill: str | None = Field(None, description="Skill name to select when a repository contains several skills")
    ref: str = Field("HEAD", description="Git commit, tag or branch to import")
    path: str | None = Field(None, description="Repository-relative skill directory")
    version: str | None = Field(None, description="Semantic version, or omit/null to start at 1.0.0")
    metadata: SkillHubUpload | None = Field(None, description="Optional registry name and metadata overrides")
    access_token: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description=(
            "Read-only personal access token used only for this import. GitHub receives a Bearer token. "
            "GitLab receives PRIVATE-TOKEN. The token is not stored and is not returned."
        ),
    )
    git_host: Literal["github", "gitlab"] | None = Field(
        default=None,
        description=(
            "Archive API for a host other than github.com or gitlab.com. github selects GitHub Enterprise. "
            "gitlab selects GitLab. Other hosts default to gitlab."
        ),
    )


class SkillHubMetadata(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str | None = Field(None, description="Omit to preserve, null to clear the registry description")
    version: str | None = Field(None, description="Explicit higher SemVer, or omit/null for an automatic patch bump")
    expected_updated_at: datetime | None = Field(
        None, description="Published updated_at read by the editor. A stale value returns 409", exclude=True
    )
    domain: str | None = Field(None, description="Omit to preserve, null to clear")
    namespace: str | None = Field(None, description="Omit to preserve, null to clear")
    keywords: tuple[str, ...] | None = Field(None, description="Omit to preserve, null or an empty list to clear")
    author: PluginAuthor | None = Field(None, description="Omit to preserve, null to clear")
    category: str | None = Field(None, description="Omit to preserve, null to clear")
    homepage: str | None = Field(None, description="Omit to preserve, null to clear")


class SkillHubUpdate(SkillHubMetadata):
    source: Mapping[str, str] | None = Field(
        None,
        description="Explicit replacement source reference. Omit/null to preserve the stored source and archive",
    )


class SkillHubPublication(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SkillHubRestore(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_skill_id: str = Field(description="Current skill ID read by the editor")
    expected_updated_at: datetime | None = Field(description="Current updated_at read by the editor, including null")
    version: str | None = Field(None, description="Higher semantic version, or omit/null for an automatic patch bump")


class SkillHubVersion(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    version: str | None
    description: str | None
    manifest: Mapping[str, object]
    published_at: datetime | None
    published_by: str | None
    content_kind: Literal["stored_archive", "source_reference"]
    download_url: str | None


class SkillHubVersions(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    versions: tuple[SkillHubVersion, ...]
    next_offset: int | None


class SkillHubAgentSkill(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    digest: str
    origin: str | None


class SkillHubProposal(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str | None
    version: str | None
    domain: str | None = None
    namespace: str | None = None
    keywords: tuple[str, ...] | None = None
    author: PluginAuthor | None = None
    category: str | None = None
    homepage: str | None = None
    source: Mapping[str, str]
    agent_skill: SkillHubAgentSkill | None = None


class SkillHubPendingSkill(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["pending_review"] = "pending_review"
    action: Literal["submitted"] = "submitted"
    submission_id: str
    proposal: SkillHubProposal


SkillHubMutationResponse: TypeAlias = SkillHubSkill | SkillHubPendingSkill


class SkillHubSubmission(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    skill_name: str
    operation: SubmissionOperation
    status: SubmissionStatus
    proposal: SkillHubProposal
    has_archive: bool
    submitted_by: str
    created_at: datetime
    base_skill_id: str | None
    base_updated_at: datetime | None
    reviewed_by: str | None
    reviewed_at: datetime | None
    rejection_reason: str | None
    revision: int = Field(0, ge=0, description="Proposal revision used to prevent stale edits and reviews")
    can_edit: bool = Field(False, description="Whether the caller may edit or withdraw this pending submission")


class SkillHubSubmissionList(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    submissions: tuple[SkillHubSubmission, ...]
    count: int
    has_more: bool


class SkillHubSubmissionDetail(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    submission: SkillHubSubmission
    current_skill: SkillHubSkill | None


class SkillHubSubmissionRevision(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_revision: int = Field(ge=0, description="Revision read from the submission detail")


class SkillHubSubmissionEdit(SkillHubMetadata):
    expected_revision: int = Field(ge=0, description="Revision read from the submission detail")
    version: str | None = Field(None, description="Explicit SemVer, or omit/null for automatic versioning on approval")


class SkillHubReviewResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["success"] = "success"
    action: Literal["approved", "rejected"]
    submission: SkillHubSubmission
    skill: SkillHubSkill | None


class SkillHubRejection(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str | None = Field(None, max_length=2000)
    expected_revision: int | None = Field(None, ge=0)
