from datetime import datetime
from typing import Final, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.skill_hub import SkillHostKind


class SkillHubSyncSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    url: str = ""
    ref: str = "main"
    path: str | None = None
    git_host: SkillHostKind | None = None
    access_token: SecretStr | None = None
    interval_minutes: float = Field(default=15, ge=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_enabled_config(self) -> Self:
        if not self.enabled:
            return self
        parsed: Final = urlsplit(self.url)
        has_userinfo: Final = bool(parsed.username or parsed.password)
        has_extra: Final = bool(parsed.query or parsed.fragment)
        invalid_scheme_or_host: Final = parsed.scheme != "https" or not parsed.hostname
        if invalid_scheme_or_host or has_userinfo or has_extra:
            raise ValueError(
                "Enabled skill_hub_sync requires an HTTPS Git repository url without credentials, query, or fragment"
            )
        has_bad_ref_char: Final = any(char.isspace() or ord(char) < 32 for char in self.ref)
        if not self.ref or len(self.ref) > 255 or has_bad_ref_char:
            raise ValueError("skill_hub_sync ref must be a valid branch, tag, or commit")
        return self


class SkillHubSyncRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ref: str | None = Field(
        default=None,
        description="Optional Git branch, tag, or commit override for this manual sync.",
    )


class SkillHubSyncFailure(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    skill: str
    error: str


class SkillHubSyncResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["success", "error"]
    repo: str
    ref: str
    commit_sha: str | None = None
    synced_at: datetime
    added: tuple[str, ...] = ()
    updated: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    failed: tuple[SkillHubSyncFailure, ...] = ()
    error: str | None = None


class SkillHubSyncStatus(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool
    repo: str | None = None
    url: str | None = None
    ref: str | None = None
    interval_minutes: float | None = None
    last_synced_at: datetime | None = None
    last_commit_sha: str | None = None
    last_added: tuple[str, ...] = ()
    last_updated: tuple[str, ...] = ()
    last_unchanged: int = 0
    last_error: str | None = None
