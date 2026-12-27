"""Collect a reset page before opening its writer transaction."""

import json
from collections import deque
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite, ulp
from typing import Final, Literal, TypeAlias

from litellm import repositories
from litellm.repositories import transactions
from litellm.repositories.rust_database import utc


def _reset_timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    reset_at: Final = (value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value).astimezone(timezone.utc)
    return reset_at.replace(tzinfo=None).isoformat(timespec="microseconds")


def _reset(
    row_id: str,
    budget_reset_at: datetime | None,
    spend_decrement: float,
    expected_reset_at: datetime | None,
    spend_after_reset: float,
    expected_max_budget: float | None,
    expected_budget_duration: str | None,
    closed_spend: float | None = None,
) -> Mapping[str, object]:
    guarded: Final = closed_spend is not None or (
        budget_reset_at is not None and spend_decrement != 0 and isfinite(spend_decrement)
    )
    budget_tolerance: Final = (
        4 * ulp(expected_max_budget) if expected_max_budget is not None and isfinite(expected_max_budget) else 0.0
    )
    return {
        "row_id": row_id,
        "reset_at": _reset_timestamp(budget_reset_at if guarded or budget_reset_at is None else utc(budget_reset_at)),
        "expected_reset_at": _reset_timestamp(
            expected_reset_at if guarded or expected_reset_at is None else utc(expected_reset_at)
        ),
        "amount": repr(spend_decrement),
        "tolerance": str(4 * ulp(spend_decrement) if spend_after_reset == 0.0 else 0.0),
        "expected_max_budget": None if expected_max_budget is None else repr(expected_max_budget),
        "budget_tolerance": str(budget_tolerance),
        "expected_duration": expected_budget_duration,
        "guarded": guarded,
        "closed_spend": None if closed_spend is None else repr(closed_spend),
    }


def _reset_pages(rows: deque[Mapping[str, object]]) -> Iterator[tuple[str, bool]]:
    for guarded in (True, False):
        if page := tuple(row for row in rows if row["guarded"] is guarded):
            yield _encode(page), guarded


def _encode(rows: Sequence[Mapping[str, object]]) -> str:
    return json.dumps(tuple(rows), allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class KeySpendResetWrites:
    rows: deque[Mapping[str, object]] = field(default_factory=deque)

    def queue_spend_reset(
        self,
        token: str,
        budget_reset_at: datetime | None,
        spend_decrement: float,
        expected_reset_at: datetime | None,
        spend_after_reset: float = 0.0,
        *,
        expected_max_budget: float | None,
        expected_budget_duration: str | None,
    ) -> None:
        self.rows.append(
            _reset(
                token,
                budget_reset_at,
                spend_decrement,
                expected_reset_at,
                spend_after_reset,
                expected_max_budget,
                expected_budget_duration,
            )
        )


@dataclass(frozen=True, slots=True)
class UserSpendResetWrites:
    rows: deque[Mapping[str, object]] = field(default_factory=deque)

    def queue_credit_reset(
        self,
        user_id: str,
        budget_reset_at: datetime,
        expected_reset_at: datetime | None,
        closed_spend: float,
        spend_decrement: float,
        spend_after_reset: float,
        expected_max_budget: float | None,
        expected_budget_duration: str | None,
    ) -> None:
        self.rows.append(
            _reset(
                user_id,
                budget_reset_at,
                spend_decrement,
                expected_reset_at,
                spend_after_reset,
                expected_max_budget,
                expected_budget_duration,
                closed_spend,
            )
        )

    def queue_spend_reset(
        self,
        user_id: str,
        budget_reset_at: datetime | None,
        spend_decrement: float,
        expected_reset_at: datetime | None,
        spend_after_reset: float = 0.0,
        *,
        expected_max_budget: float | None,
        expected_budget_duration: str | None,
    ) -> None:
        self.rows.append(
            _reset(
                user_id,
                budget_reset_at,
                spend_decrement,
                expected_reset_at,
                spend_after_reset,
                expected_max_budget,
                expected_budget_duration,
            )
        )


@dataclass(frozen=True, slots=True)
class TeamSpendResetWrites:
    rows: deque[Mapping[str, object]] = field(default_factory=deque)

    def queue_spend_reset(
        self,
        team_id: str,
        budget_reset_at: datetime | None,
        spend_decrement: float,
        expected_reset_at: datetime | None,
        spend_after_reset: float = 0.0,
        *,
        expected_max_budget: float | None,
        expected_budget_duration: str | None,
    ) -> None:
        self.rows.append(
            _reset(
                team_id,
                budget_reset_at,
                spend_decrement,
                expected_reset_at,
                spend_after_reset,
                expected_max_budget,
                expected_budget_duration,
            )
        )


@dataclass(frozen=True, slots=True)
class LinkedSpendResetWrites:
    rows: deque[Mapping[str, object]] = field(default_factory=deque)

    def queue_resets(self, budget_ids: Sequence[str], caps: Mapping[str, float]) -> None:
        self.rows.extend({"budget_id": key, "cap": caps.get(key)} for key in budget_ids)


@dataclass(frozen=True, slots=True)
class WindowedSpendResetWrites:
    rows: deque[Mapping[str, object]] = field(default_factory=deque)

    def queue_page(self, ids: Sequence[str], cap: float | None, window: str | None) -> None:
        self.rows.extend({"row_id": key, "cap": cap, "closed_window": window} for key in ids)


@dataclass(frozen=True, slots=True)
class BudgetWindowWrites:
    windows: deque[Mapping[str, object]] = field(default_factory=deque)
    credit_windows: deque[tuple[str, bool, str, str | None, str]] = field(default_factory=deque)

    def queue_window_advance(self, budget_id: str, budget_reset_at: datetime) -> None:
        self.windows.append({"budget_id": budget_id, "reset_at": _reset_timestamp(utc(budget_reset_at))})

    def queue_member_credit_window_advance(
        self,
        budget_id: str,
        *,
        carry_overage: bool,
        budget_reset_at: datetime,
        expected_reset_at: datetime | None,
        expected_duration: str,
    ) -> None:
        reset_at: Final = _reset_timestamp(budget_reset_at)
        assert reset_at is not None
        self.credit_windows.append(
            (budget_id, carry_overage, reset_at, _reset_timestamp(expected_reset_at), expected_duration)
        )


@dataclass(frozen=True, slots=True)
class SpendResetUnitOfWork:
    keys: KeySpendResetWrites = field(default_factory=KeySpendResetWrites)
    users: UserSpendResetWrites = field(default_factory=UserSpendResetWrites)
    teams: TeamSpendResetWrites = field(default_factory=TeamSpendResetWrites)


@dataclass(frozen=True, slots=True)
class BudgetCascadeUnitOfWork:
    budget_ids: tuple[str, ...]
    organizations: LinkedSpendResetWrites = field(default_factory=LinkedSpendResetWrites)
    team_memberships: LinkedSpendResetWrites = field(default_factory=LinkedSpendResetWrites)
    keys: LinkedSpendResetWrites = field(default_factory=LinkedSpendResetWrites)
    projects: LinkedSpendResetWrites = field(default_factory=LinkedSpendResetWrites)
    tags: LinkedSpendResetWrites = field(default_factory=LinkedSpendResetWrites)
    model_access_groups: LinkedSpendResetWrites = field(default_factory=LinkedSpendResetWrites)
    customer_organizations: LinkedSpendResetWrites = field(default_factory=LinkedSpendResetWrites)
    budgets: BudgetWindowWrites = field(default_factory=BudgetWindowWrites)


@asynccontextmanager
async def spend_reset_unit_of_work(client: object) -> AsyncGenerator[SpendResetUnitOfWork, None]:
    batch: Final = SpendResetUnitOfWork()
    yield batch
    async with transactions.transaction(client, timeout_ms=30000) as tx:
        for keys, guarded_keys in _reset_pages(batch.keys.rows):
            await repositories.rows.KeyLookupRowsRepository(tx).reset_spend_page(keys, guarded_keys)
        for users, guarded_users in _reset_pages(batch.users.rows):
            await repositories.rows.UserRowsRepository(tx).reset_spend_page(users, guarded_users)
        for teams, guarded_teams in _reset_pages(batch.teams.rows):
            await repositories.rows.TeamRowsRepository(tx).reset_spend_page(teams, guarded_teams)


@asynccontextmanager
async def budget_cascade_unit_of_work(
    client: object, budget_ids: Sequence[str]
) -> AsyncGenerator[BudgetCascadeUnitOfWork, None]:
    batch: Final = BudgetCascadeUnitOfWork(tuple(budget_ids))
    yield batch
    async with transactions.transaction(client, timeout_ms=30000) as tx:
        organizations: Final = repositories.rows.OrganizationRowsRepository(tx)
        team_memberships: Final = repositories.rows.TeamMembershipRowsRepository(tx)
        keys: Final = repositories.rows.KeyLookupRowsRepository(tx)
        projects: Final = repositories.rows.ProjectRowsRepository(tx)
        tags: Final = repositories.rows.TagRowsRepository(tx)
        model_access_groups: Final = repositories.rows.ModelAccessGroupBudgetRowsRepository(tx)
        customer_organizations: Final = repositories.rows.CustomerOrganizationRowsRepository(tx)
        await organizations.lock_reset_rows(batch.budget_ids)
        await team_memberships.lock_reset_rows(batch.budget_ids)
        await keys.lock_reset_rows(batch.budget_ids)
        await projects.lock_reset_rows(batch.budget_ids)
        await tags.lock_reset_rows(batch.budget_ids)
        await model_access_groups.lock_reset_rows(batch.budget_ids)
        await customer_organizations.lock_reset_rows(batch.budget_ids)
        if batch.organizations.rows:
            await organizations.reset_linked_spend(_encode(batch.organizations.rows))
        await team_memberships.repair_member_spend(batch.budget_ids)
        if batch.team_memberships.rows:
            await team_memberships.reset_linked_spend(_encode(batch.team_memberships.rows))
        if batch.keys.rows:
            await keys.reset_linked_spend(_encode(batch.keys.rows))
        if batch.projects.rows:
            await projects.reset_linked_spend(_encode(batch.projects.rows))
        if batch.tags.rows:
            await tags.reset_linked_spend(_encode(batch.tags.rows))
        if batch.model_access_groups.rows:
            await model_access_groups.reset_linked_spend(_encode(batch.model_access_groups.rows))
        if batch.customer_organizations.rows:
            await customer_organizations.reset_linked_spend(_encode(batch.customer_organizations.rows))

        budgets: Final = repositories.rows.BudgetRowsRepository(tx)
        if batch.budgets.windows:
            await budgets.advance_reset_windows(_encode(batch.budgets.windows))
        for window in batch.budgets.credit_windows:
            await budgets.advance_member_credit_window(*window)


CustomerSpendTable: TypeAlias = Literal["litellm_customerteamtable", "litellm_customermembertable"]


@asynccontextmanager
async def customer_spend_reset_unit_of_work(
    client: object, table: CustomerSpendTable
) -> AsyncGenerator[WindowedSpendResetWrites, None]:
    batch: Final = WindowedSpendResetWrites()
    yield batch
    async with transactions.transaction(client, timeout_ms=30000) as tx:
        if table == "litellm_customerteamtable":
            await repositories.rows.CustomerTeamRowsRepository(tx).reset_window_spend(_encode(batch.rows))
        else:
            await repositories.rows.CustomerMemberRowsRepository(tx).reset_window_spend(_encode(batch.rows))


@asynccontextmanager
async def enduser_spend_reset_unit_of_work(client: object) -> AsyncGenerator[WindowedSpendResetWrites, None]:
    batch: Final = WindowedSpendResetWrites()
    yield batch
    async with transactions.transaction(client, timeout_ms=30000) as tx:
        await repositories.rows.EndUserRowsRepository(tx).reset_window_spend(_encode(batch.rows))
