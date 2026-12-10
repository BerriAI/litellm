from collections.abc import Mapping
from datetime import datetime
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from litellm.proxy.budget_approval.lens_insights import BudgetApprovalLensInsights

KeyBudgetApprovalStatus: TypeAlias = Literal["pending_review", "approved", "rejected"]
ApprovalSource: TypeAlias = Literal["slack", "ui", "api"]


class KeyBudgetApprovalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    threshold_pct: int = Field(default=90, ge=1, le=100)
    default_multiplier: float = Field(default=2.0, gt=1.0, le=10.0)
    approver_slack_target: str | None = None
    slack_webhook_url: str | None = None
    slack_bot_token: str | None = None
    slack_signing_secret: str | None = None
    public_base_url: str = "http://localhost:4000"


class DailySpendPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    date: str
    spend: float
    requests: int = 0


class ModelSpendSlice(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    spend: float


class UsageChartData(BaseModel):
    model_config = ConfigDict(frozen=True)

    key_label: str
    team_label: str
    current_spend: float
    current_max_budget: float
    threshold_pct: int
    daily_points: tuple[DailySpendPoint, ...]
    model_slices: tuple[ModelSpendSlice, ...]


class KeyBudgetApprovalRequest(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    request_id: str
    token: str
    key_alias: str | None = None
    team_id: str | None = None
    team_alias: str | None = None
    user_id: str | None = None
    current_spend: float
    current_max_budget: float
    requested_max_budget: float
    approved_max_budget: float | None = None
    threshold_pct: int = 90
    status: KeyBudgetApprovalStatus = "pending_review"
    approver_slack_target: str | None = None
    slack_channel: str | None = None
    slack_message_ts: str | None = None
    requested_by: str
    requested_at: datetime
    justification: str | None = None
    reviewed_by: str | None = None
    reviewed_by_source: str | None = None
    reviewed_at: datetime | None = None
    review_notes: str | None = None
    lens_insights: BudgetApprovalLensInsights | None = None


class ApprovalDecisionInput(BaseModel):
    model_config = ConfigDict(frozen=True)

    new_max_budget: float | None = Field(default=None, gt=0)
    reviewed_by: str | None = None
    review_notes: str | None = None
    source: ApprovalSource = "api"


class BudgetApprovalAuditRecord(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    id: str
    updated_at: datetime
    changed_by: str
    action: str
    table_name: str
    object_id: str
    before_value: Mapping[str, object] | str | None = None
    updated_values: Mapping[str, object] | str | None = None


class BudgetApprovalQuota(BaseModel):
    model_config = ConfigDict(frozen=True)

    is_enterprise: bool
    enterprise_required_for_unlimited: bool = True
    used_all_time: int
    limit_all_time: int | None = None
    remaining: int | None = None
    upgrade_message: str | None = None
