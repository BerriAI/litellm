from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Protocol, TypeAlias


class DailyActivityTable(str, Enum):
    USER = "litellm_dailyuserspend"
    TEAM = "litellm_dailyteamspend"
    TAG = "litellm_dailytagspend"
    ORGANIZATION = "litellm_dailyorganizationspend"
    CUSTOMER = "litellm_dailyenduserspend"
    CUSTOMER_MEMBER = "litellm_dailycustomermemberspend"
    AGENT = "litellm_dailyagentspend"


_ENTITY_FIELDS: Mapping[DailyActivityTable, frozenset[str]] = MappingProxyType(
    {
        DailyActivityTable.USER: frozenset(("user_id",)),
        DailyActivityTable.TEAM: frozenset(("team_id",)),
        DailyActivityTable.TAG: frozenset(("tag",)),
        DailyActivityTable.ORGANIZATION: frozenset(("organization_id",)),
        DailyActivityTable.CUSTOMER: frozenset(("end_user_id",)),
        DailyActivityTable.CUSTOMER_MEMBER: frozenset(("customer_org_id", "customer_team_id", "customer_member_id")),
        DailyActivityTable.AGENT: frozenset(("agent_id",)),
    }
)


@dataclass(frozen=True, slots=True)
class DailyActivityScope:
    table: DailyActivityTable
    entity_id_field: str
    entity_ids: tuple[str, ...] | None
    exclude_entity_ids: tuple[str, ...]
    api_keys: tuple[str, ...] | None
    start_date: str
    end_date: str
    model: str | None
    timezone_offset_minutes: int | None
    include_current_utc_day: bool = False
    team_ids: tuple[str, ...] | None = None
    app_id: str | None = None
    app_group_id: str | None = None

    def __post_init__(self) -> None:
        if self.app_id is not None and self.table is not DailyActivityTable.CUSTOMER_MEMBER:
            raise ValueError("App filtering is supported only on customer hierarchy activity")
        if self.entity_id_field not in _ENTITY_FIELDS[self.table]:
            raise ValueError(f"Invalid entity_id_field {self.entity_id_field!r} for {self.table.value}")


@dataclass(frozen=True, slots=True)
class KeySpendRow:
    api_key: str
    spend: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    api_requests: int
    successful_requests: int
    failed_requests: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int


@dataclass(frozen=True, slots=True)
class KeyPage:
    rows: tuple[KeySpendRow, ...]
    total_api_keys: int


@dataclass(frozen=True, slots=True)
class UserSpendRow:
    user_id: str | None
    spend: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    api_requests: int
    successful_requests: int
    failed_requests: int


@dataclass(frozen=True, slots=True)
class UserPage:
    rows: tuple[UserSpendRow, ...]
    total_users: int


@dataclass(frozen=True, slots=True)
class UserMetadataRow:
    user_email: str | None
    user_alias: str | None


@dataclass(frozen=True, slots=True)
class KeyMetadataRow:
    api_key: str
    key_alias: str | None
    team_id: str | None
    user_id: str | None
    user_email: str | None
    key_exists: bool
    tags: tuple[str, ...]


class ExportType(str, Enum):
    DAILY = "daily"
    DAILY_WITH_KEYS = "daily_with_keys"
    DAILY_WITH_MODELS = "daily_with_models"
    DAILY_WITH_USERS = "daily_with_users"


@dataclass(frozen=True, slots=True)
class ExportRow:
    date: str
    entity_id: str
    entity_alias: str | None
    api_key: str | None
    key_alias: str | None
    user_id: str | None
    user_email: str | None
    model: str | None
    spend: float
    flat_cost: float
    prompt_tokens: int
    completion_tokens: int
    api_requests: int
    successful_requests: int
    failed_requests: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    key_metadata: Mapping[str, object]
    user_metadata: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class RollupMetricsRow:
    date: str | None
    api_key: str | None
    spend: float | None
    ptu_flat_cost: float | None = field(default=None, kw_only=True)
    prompt_tokens: int | None
    completion_tokens: int | None
    cache_read_input_tokens: int | None
    cache_creation_input_tokens: int | None
    cache_cost: float | None = field(default=None, kw_only=True)
    priced_cache_tokens: int | None = field(default=None, kw_only=True)
    compression_saved_tokens: int | None
    compression_savings_spend: float | None
    prompt_caching_savings_spend: float | None
    gateway_injected_caching_savings_spend: float | None
    autorouter_savings_spend: float | None
    guardrail_spend: float | None = field(default=None, kw_only=True)
    customer_margin_spend: float | None = field(default=None, kw_only=True)
    api_requests: int | None
    successful_requests: int | None
    failed_requests: int | None
    total_response_time_ms: int | None
    timed_requests: int | None


@dataclass(frozen=True, slots=True)
class GroupingSetsRow(RollupMetricsRow):
    model: str | None
    model_group: str | None
    custom_llm_provider: str | None
    mcp_namespaced_tool_name: str | None
    endpoint: str | None
    group_level: int
    distinct_api_keys: int | None
    first_date: str | None = None
    last_date: str | None = None


@dataclass(frozen=True, slots=True)
class EntityRollupRow(RollupMetricsRow):
    entity_id: str | None
    api_key_rolled: int
    distinct_api_keys: int | None


@dataclass(frozen=True, slots=True)
class CustomerTeamRollupRow(RollupMetricsRow):
    team_id: str
    team_alias: str | None


@dataclass(frozen=True, slots=True)
class GuardrailSpendRow:
    date: str
    guardrail_id: str
    guardrail_name: str
    api_key: str
    spend: float
    untracked_units: int


@dataclass(frozen=True, slots=True)
class AggregatedRows:
    grouping_rows: tuple[GroupingSetsRow, ...]
    entity_rows: tuple[EntityRollupRow, ...] | None
    distinct_api_keys: int


SpendLogsWindow: TypeAlias = tuple[datetime, datetime]


class DailyActivityProxyReads(Protocol):
    async def recover_key_metadata(
        self, resolved: Mapping[str, KeyMetadataRow], api_keys: frozenset[str], window: SpendLogsWindow | None
    ) -> Mapping[str, KeyMetadataRow]: ...


class DailyActivityRow(Protocol):
    id: str
    date: str
    api_key: str
    model: str | None
    model_group: str | None
    custom_llm_provider: str | None
    mcp_namespaced_tool_name: str | None
    endpoint: str | None
    prompt_tokens: int
    completion_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    compression_saved_tokens: int
    compression_savings_spend: float
    prompt_caching_savings_spend: float
    gateway_injected_caching_savings_spend: float
    autorouter_savings_spend: float
    guardrail_spend: float
    customer_margin_spend: float
    spend: float
    api_requests: int
    successful_requests: int
    failed_requests: int
    total_response_time_ms: int
    timed_requests: int


@dataclass(frozen=True, slots=True)
class DailyRowsPage:
    total_count: int
    rows: tuple[DailyActivityRow, ...]
