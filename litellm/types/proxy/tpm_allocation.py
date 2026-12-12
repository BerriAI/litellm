from typing import Literal

from pydantic import ConfigDict, Field

from litellm.types.llms.base import LiteLLMBaseModel


class TpmAllocationDeployment(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    model_id: str
    model_name: str
    provider: str | None = None
    litellm_model: str | None = None


class TpmAllocationFallback(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    target_model_group: str
    fallback_type: Literal["general", "context_window", "content_policy"]
    note: str


class TpmAllocationAlias(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    alias: str
    target_model_group: str
    note: str


class TpmAllocationKeyEntry(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    api_key: str
    key_alias: str | None = None
    key_name: str | None = None
    team_id: str | None = None
    team_alias: str | None = None
    tpm_limit: int
    limit_source: Literal["key_metadata", "key_model_max_budget"]
    limit_key: str
    bucket_note: str | None = None
    peak_tpm: float = 0.0
    median_tpm: float = 0.0
    avg_tpm: float = 0.0
    total_tokens: int = 0
    active_minutes: int = 0
    peak_utilization_pct: float = 0.0
    median_utilization_pct: float = 0.0
    rate_limit_429_count: int = 0
    is_underutilized: bool = False


class TpmAllocationTeamEntry(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    team_id: str
    team_alias: str | None = None
    tpm_limit: int
    limit_key: str
    bucket_note: str | None = None


class TpmAllocationModelGroup(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    model_group: str
    deployments: tuple[TpmAllocationDeployment, ...] = ()
    aliases: tuple[TpmAllocationAlias, ...] = ()
    fallbacks: tuple[TpmAllocationFallback, ...] = ()
    provider_tpm_quota: int | None = None
    granted_key_tpm: int = 0
    granted_team_tpm: int = 0
    total_granted_tpm: int = 0
    granted_vs_quota_pct: float | None = None
    peak_tpm: float = 0.0
    median_tpm: float = 0.0
    used_vs_quota_pct: float | None = None
    total_429_count: int = 0
    underutilized_key_count: int = 0
    keys: tuple[TpmAllocationKeyEntry, ...] = ()
    teams: tuple[TpmAllocationTeamEntry, ...] = ()


class TpmAllocationSummary(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    total_model_groups: int = 0
    total_granted_tpm: int = 0
    total_provider_quota: int = 0
    over_allocated_groups: int = 0
    total_429_count: int = 0
    underutilized_key_count: int = 0


class TpmAllocationActivityResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    start_date: str
    end_date: str
    underutilized_threshold_pct: float
    summary: TpmAllocationSummary
    model_groups: tuple[TpmAllocationModelGroup, ...] = ()


class ProviderTpmQuotaUpdateRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    model_group: str = Field(min_length=1)
    provider_tpm_quota: int | None = Field(default=None, ge=1)


class ProviderTpmQuotaUpdateResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    model_group: str
    provider_tpm_quota: int | None = None
