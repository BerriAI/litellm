"""The budget scope shapes that models outside the proxy carry, kept here so loading them does not import the proxy."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ScopeMatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    team_id: tuple[str, ...] | None = None
    ai_tool: tuple[str, ...] | None = None
    org_id: tuple[str, ...] | None = None
    user_id: tuple[str, ...] | None = None


class ScopePolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope_id: str
    budget_id: str
    match: ScopeMatch
    group_by: tuple[Literal["user_id"], ...]
    max_budget: float
    budget_duration: str
