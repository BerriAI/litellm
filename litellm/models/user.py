"""
User table model.

Canonical definition for ``litellm_usertable``. Re-exported from
``litellm.proxy._types`` for backwards compatibility.
"""

from datetime import datetime
from typing import Final

from pydantic import ConfigDict, Field, model_validator

from litellm.models.budget import active_rollover_credit as calculate_rollover_credit
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.organization_membership import (
    LiteLLM_OrganizationMembershipTable,
)
from litellm.models.team import BudgetLimitEntry
from litellm.types.llms.base import LiteLLMBaseModel, LiteLLMPydanticObjectBase


def _is_none(value: object) -> bool:
    return value is None


class LiteLLM_UserTable(LiteLLMPydanticObjectBase):
    user_id: str
    user_alias: str | None = None
    allowed_ai_tools: list[str] | None = None  # mutable-ok: public Pydantic schema requires list values
    team_id: str | None = None
    sso_user_id: str | None = None
    organization_id: str | None = None
    object_permission_id: str | None = None
    password: str | None = Field(default=None, exclude=True)
    password_reset_required: bool | None = None
    last_breach_check_at: datetime | None = None
    teams: list[str] = []
    user_role: str | None = None
    max_budget: float | None = None
    rollover_max_budget: float | None = Field(default=None, exclude_if=_is_none)
    rollover_credit: float | None = Field(default=None, exclude_if=_is_none)
    budget_limits: tuple[BudgetLimitEntry, ...] | None = None
    spend: float = 0.0
    user_email: str | None = None
    models: list = []
    metadata: dict | None = None
    max_parallel_requests: int | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    budget_duration: str | None = None
    budget_reset_at: datetime | None = None
    allowed_cache_controls: list[str] = []
    policies: list[str] = []
    model_spend: dict | None = {}
    model_max_budget: dict | None = {}
    created_at: datetime | None = None
    updated_at: datetime | None = None
    organization_memberships: list[LiteLLM_OrganizationMembershipTable] | None = None
    object_permission: LiteLLM_ObjectPermissionTable | None = None

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def set_model_info(cls, values):
        if values.get("spend") is None:
            values.update({"spend": 0.0})
        if values.get("models") is None:
            values.update({"models": []})
        if values.get("teams") is None:
            values.update({"teams": []})
        return values

    def active_rollover_credit(self) -> float | None:
        return calculate_rollover_credit(
            self.max_budget, self.rollover_max_budget, self.budget_duration, self.rollover_credit
        )

    def effective_max_budget(self) -> float | None:
        credit: Final = self.active_rollover_credit()
        return self.max_budget if credit is None or self.max_budget is None else self.max_budget + credit

    def is_over_budget(self) -> bool:
        max_budget: Final = self.effective_max_budget()
        if max_budget is None:
            return False
        return self.spend >= max_budget

    def has_model_access(self, model_name: str) -> bool:
        if not self.models:
            return True
        return model_name in self.models


class SCIMPlaceholder(LiteLLMBaseModel):
    """A user row keyed by a value that names another account by SSO identity or email."""

    placeholder_user_id: str
    resolved_user_ids: tuple[str, ...]
    team_ids: tuple[str, ...]
