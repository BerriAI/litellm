import asyncio
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from itertools import chain
from operator import attrgetter
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Generic,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # generated Prisma raw-query signatures need a structural protocol boundary
)

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    GLOBAL_PROXY_SPEND_CACHE_KEY,
    LITELLM_PROXY_BUDGET_NAME,
    RESET_BUDGET_JOB_BATCH_SIZE,
    RESET_BUDGET_JOB_LOCK_TTL_SECONDS,
    RESET_BUDGET_JOB_MAX_CHUNKS_PER_RUN,
    RESET_BUDGET_JOB_NAME,
)
from litellm.litellm_core_utils.duration_parser import (
    duration_in_seconds,
    get_budget_window_start,
    normalize_budget_window_start,
    rolled_budget_window_start,
)
from litellm.models.budget import active_rollover_credit
from litellm.proxy._types import (
    DB_RETRY_SAFE_ERROR_TYPES,
    LiteLLM_BudgetTableFull,
    Litellm_EntityType,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LiteLLM_VerificationToken,
)
from litellm.proxy.common_utils.cache_invalidation_pubsub import broadcast_evictions
from litellm.proxy.common_utils.timezone_utils import (
    BudgetResetSettings,
    compute_budget_reset_at,
    get_budget_reset_settings,
)
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET
from litellm.proxy.db.budget_window_spend_writer import (
    roll_window_spend_row,
    roll_window_spend_rows,
)
from litellm.proxy.db.db_span import db_span, db_spanned
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import POD_LOCK_TARGET, PodLockManager
from litellm.proxy.db.exception_handler import call_with_db_reconnect_retry
from litellm.proxy.spend_tracking.committed_spend import committed_spend_keys
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import (
    SPEND_COUNTERS_TARGET,
    SpendCounterStore,
    end_user_counter,
    key_counter,
    key_window_counter,
    model_access_group_counter,
    org_counter,
    project_counter,
    tag_counter,
    team_counter,
    team_member_counter,
    team_window_counter,
    user_counter,
    user_window_counter,
)
from litellm.repositories.budget_limits_repository import (
    BudgetLimitsTransaction,
    compare_and_swap_budget_limits,
)
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.end_user_repository import EndUserRepository
from litellm.repositories.prisma_protocols import PrismaBatch
from litellm.repositories.table_repositories import (
    CustomerMemberRepository,
    CustomerTeamRepository,
)
from litellm.repositories.unit_of_work import (
    CustomerSpendTable,
    SpendResetWrites,
    WindowedSpendResetWrites,
    budget_cascade_unit_of_work,
    customer_spend_reset_unit_of_work,
    enduser_spend_reset_unit_of_work,
    spend_reset_unit_of_work,
)
from litellm.types.services import ServiceTypes

if TYPE_CHECKING:
    from prisma import models as prisma_models

CustomerSpendEntity: TypeAlias = Literal["member", "team", "org"]
_KeyResetRow: TypeAlias = "LiteLLM_VerificationToken | prisma_models.LiteLLM_VerificationToken"
_UserResetRow: TypeAlias = "LiteLLM_UserTable | prisma_models.LiteLLM_UserTable"
_TeamResetRow: TypeAlias = "LiteLLM_TeamTable | prisma_models.LiteLLM_TeamTable"
_ResetBudgetRow: TypeAlias = "LiteLLM_BudgetTableFull | prisma_models.LiteLLM_BudgetTable"


class _BudgetCapRow(Protocol):
    @property
    def max_budget(self) -> float | None: ...

    @property
    def budget_duration(self) -> str | None: ...


class _CustomerScopedRow(Protocol):
    """A customer team or member: spend governed by its template, or by an unexpired override."""

    @property
    def spend(self) -> float | None: ...

    @property
    def budget_id(self) -> str | None: ...

    @property
    def budget_override_id(self) -> str | None: ...

    @property
    def budget_override_expires_at(self) -> datetime | None: ...

    @property
    def budget(self) -> _BudgetCapRow | None: ...

    @property
    def budget_override(self) -> _BudgetCapRow | None: ...


class _CustomerTeamRow(_CustomerScopedRow, Protocol):
    @property
    def customer_team_id(self) -> str: ...


class _CustomerMemberRow(_CustomerScopedRow, Protocol):
    @property
    def customer_member_id(self) -> str: ...


_RowT = TypeVar("_RowT")
_RowT_co = TypeVar("_RowT_co", covariant=True)
_CustomerRowT = TypeVar("_CustomerRowT", bound=_CustomerScopedRow)


class CustomerScopeTable(Protocol[_RowT_co]):
    async def find_many(
        self,
        *,
        where: Mapping[str, object],
        include: Mapping[str, bool],
        order: Mapping[str, str],
        take: int,
    ) -> Sequence[_RowT_co]: ...


@dataclass(frozen=True, slots=True)
class _RowReset(Generic[_RowT]):
    row: _RowT
    spend_decrement: float
    expected_reset_at: datetime | None


_SPENT_ROWS_WHERE: Final[Mapping[str, object]] = MappingProxyType({"spend": {"gt": 0}})
_UNSPENT_ROWS_WHERE: Final[Mapping[str, object]] = MappingProxyType({"spend": {"lte": 0}})


class _BudgetLinkedRow(Protocol):
    @property
    def spend(self) -> float | None: ...

    @property
    def budget_id(self) -> str | None: ...


class _EndUserRow(_BudgetLinkedRow, Protocol):
    @property
    def user_id(self) -> str: ...


def _rollover_enabled() -> bool:
    return litellm.budget_rollover is True


def _has_personal_rollover(row: object) -> bool:
    return isinstance(row, LiteLLM_UserTable) and row.active_rollover_credit() is not None


def _needs_rollover_row_conversion(row: object) -> bool:
    return not isinstance(row, LiteLLM_UserTable) and getattr(row, "rollover_max_budget", None) is not None


class _SelectedBudget(TypedDict):
    expected_max_budget: ReadOnly[float | None]
    expected_budget_duration: ReadOnly[str | None]


def _selected_budget(row: object) -> _SelectedBudget:
    max_budget: Final[object] = getattr(row, "max_budget", None)
    budget_duration: Final[object] = getattr(row, "budget_duration", None)
    return {
        "expected_max_budget": float(max_budget) if isinstance(max_budget, (int, float)) else None,
        "expected_budget_duration": budget_duration if isinstance(budget_duration, str) else None,
    }


def _rollover_cap(max_budget: float | None) -> float | None:
    if max_budget is None or not math.isfinite(max_budget):
        return None
    return max_budget


def _carried_spend(spend: float | None, cap: float | None) -> float:
    if cap is None:
        return 0.0
    return max(0.0, (spend or 0.0) - cap)


def _model_access_group_counter_key(access_group_name: str) -> str:
    return model_access_group_counter(access_group_name)


_LinkedRow: TypeAlias = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _RowEvictions:
    """What one linked row's reset drops: its spend counters and cached rows on this worker, the cached rows every
    worker drops, and the customer organization whose members' cached hierarchies go with it."""

    counter_keys: tuple[str, ...] = ()
    cache_keys: tuple[str, ...] = ()
    worker_keys: tuple[str, ...] = ()
    customer_org_ids: tuple[str, ...] = ()


def _membership_counter_evictions(row: _LinkedRow, cascade: "_BudgetCascade") -> _RowEvictions:
    user_id: Final = str(row["user_id"])
    team_id: Final = str(row["team_id"])
    return _RowEvictions(
        counter_keys=(team_member_counter(user_id, team_id),),
        worker_keys=(
            (
                AuthObject.team_membership(team_id=team_id, user_id=user_id).key,
                AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id).key,
            )
            if row["budget_id"] in cascade.member_credit_budget_ids
            else ()
        ),
    )


def _membership_cache_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    return _RowEvictions(
        cache_keys=(AuthObject.team_membership(team_id=str(row["team_id"]), user_id=str(row["user_id"])).key,)
    )


def _key_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    token: Final = str(row["token"])
    return _RowEvictions(counter_keys=(key_counter(token),), cache_keys=(AuthObject.virtual_key(token).key,))


def _org_counter_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    return _RowEvictions(counter_keys=(org_counter(str(row["organization_id"])),))


def _org_cache_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    org_id: Final = str(row["organization_id"])
    return _RowEvictions(cache_keys=(AuthObject.org(org_id).key, AuthObject.org_with_budget(org_id).key))


def _tag_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    tag_name: Final = str(row["tag_name"])
    return _RowEvictions(counter_keys=(tag_counter(tag_name),), cache_keys=(AuthObject.tag(tag_name).key,))


def _model_access_group_counter_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    return _RowEvictions(counter_keys=(_model_access_group_counter_key(str(row["access_group_name"])),))


def _model_access_group_cache_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    return _RowEvictions(cache_keys=(AuthObject.model_access_group(str(row["access_group_name"])).key,))


def _project_counter_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    return _RowEvictions(counter_keys=(project_counter(str(row["project_id"])),))


def _project_cache_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    return _RowEvictions(cache_keys=(AuthObject.project(str(row["project_id"])).key,))


def _customer_org_evictions(row: _LinkedRow, _cascade: "_BudgetCascade") -> _RowEvictions:
    alias: Final = row["alias"]
    return _RowEvictions(
        worker_keys=(AuthObject.customer_org_alias(alias).key,) if isinstance(alias, str) and alias else (),
        customer_org_ids=(str(row["customer_org_id"]),),
    )


@dataclass(frozen=True, slots=True)
class _LinkedTable:
    """A table whose rows a tier reset starts a new period on, read a keyset page at a time."""

    table: str
    keyset: tuple[str, ...]
    log_subject: str
    columns: tuple[str, ...] = ()
    tier_keys_only: bool = False

    def page_query(self, *, spent_only: bool) -> str:
        """Raw SQL so a page carries only the columns the evictions read. The table and column names are module
        constants, never input."""
        keyset: Final = ", ".join(self.keyset)
        cursor: Final = ", ".join(f"${position}" for position in range(2, 2 + len(self.keyset)))
        tier_keys: Final = " AND budget_duration IS NULL" if self.tier_keys_only else ""
        spent: Final = " AND spend <> 0" if spent_only else ""
        return (
            f'SELECT {", ".join((*self.keyset, *self.columns))} FROM "{self.table}" '
            f"WHERE budget_id = ANY($1::text[]){tier_keys}{spent} AND ({keyset}) > ({cursor}) "
            f"ORDER BY {keyset} LIMIT ${2 + len(self.keyset)}"
        )


@dataclass(frozen=True, slots=True)
class _LinkedCacheSource:
    """What a tier reset drops for each row of a linked table.

    Every row it starts a new period on drops its spend counters, which hold charges still undelivered at the reset,
    and its cached row where ``update_cache`` adds local spend the DB never held (keys and tags). Those are read once
    the reset commits. The cached rows that only hold spend read from the DB go stale only where the reset changed
    that spend, so they are read before the commit, while the spend still says which rows those are."""

    rows: _LinkedTable
    evictions: Callable[[_LinkedRow, "_BudgetCascade"], _RowEvictions]


_TEAM_MEMBERSHIPS: Final = _LinkedTable(
    table="LiteLLM_TeamMembership",
    keyset=("user_id", "team_id"),
    log_subject="team memberships",
    columns=("budget_id",),
)
_TIER_KEYS: Final = _LinkedTable(
    table="LiteLLM_VerificationToken", keyset=("token",), log_subject="keys", tier_keys_only=True
)
_ORGS: Final = _LinkedTable(table="LiteLLM_OrganizationTable", keyset=("organization_id",), log_subject="orgs")
_TAGS: Final = _LinkedTable(table="LiteLLM_TagTable", keyset=("tag_name",), log_subject="tags")
_MODEL_ACCESS_GROUPS: Final = _LinkedTable(
    table="LiteLLM_ModelAccessGroupBudgetTable", keyset=("access_group_name",), log_subject="model access groups"
)
_PROJECTS: Final = _LinkedTable(table="LiteLLM_ProjectTable", keyset=("project_id",), log_subject="projects")
_CUSTOMER_ORGS: Final = _LinkedTable(
    table="LiteLLM_CustomerOrganizationTable",
    keyset=("customer_org_id",),
    log_subject="customer organizations",
    columns=("alias",),
)

_MEMBER_COUNTER_EVICTIONS: Final = _LinkedCacheSource(_TEAM_MEMBERSHIPS, _membership_counter_evictions)

_STAMPED_ROW_EVICTIONS: Final[tuple[_LinkedCacheSource, ...]] = (
    _LinkedCacheSource(_TIER_KEYS, _key_evictions),
    _LinkedCacheSource(_ORGS, _org_counter_evictions),
    _LinkedCacheSource(_TAGS, _tag_evictions),
    _LinkedCacheSource(_MODEL_ACCESS_GROUPS, _model_access_group_counter_evictions),
    _LinkedCacheSource(_PROJECTS, _project_counter_evictions),
)

_SPENT_ROW_EVICTIONS: Final[tuple[_LinkedCacheSource, ...]] = (
    _LinkedCacheSource(_TEAM_MEMBERSHIPS, _membership_cache_evictions),
    _LinkedCacheSource(_ORGS, _org_cache_evictions),
    _LinkedCacheSource(_MODEL_ACCESS_GROUPS, _model_access_group_cache_evictions),
    _LinkedCacheSource(_PROJECTS, _project_cache_evictions),
    _LinkedCacheSource(_CUSTOMER_ORGS, _customer_org_evictions),
)


def _enduser_counter_key(row: _EndUserRow) -> str:
    return end_user_counter(row.user_id)


def _enduser_cache_keys(row: _EndUserRow) -> tuple[str, ...]:
    return (AuthObject.end_user(row.user_id).key,)


def _budget_link_where(
    budget_ids: Sequence[str],
    extra: Mapping[str, object] = MappingProxyType({}),
    link: str = "budget_id",
) -> dict[str, object]:
    # bounded-ok: budget_ids is one RESET_BUDGET_JOB_BATCH_SIZE batch of due budget rows
    return {link: {"in": list(budget_ids)}, **extra}


def _active_override_where(now: datetime) -> Mapping[str, object]:
    """Teams or members whose unexpired override carries its own window, reset on the override's schedule."""
    return {"OR": [{"budget_override_expires_at": None}, {"budget_override_expires_at": {"gt": now}}]}


def _customer_due_where(budget_ids: Sequence[str], now: datetime) -> Mapping[str, object]:
    """Teams or members one of the expiring tiers resets: governed by it as their template, or as their override."""
    return {
        "OR": [
            {**_budget_link_where(budget_ids), **_template_governed_where(now)},
            {**_budget_link_where(budget_ids, link="budget_override_id"), **_active_override_where(now)},
        ]
    }


def _customer_effective_cap(row: _CustomerScopedRow, now: datetime) -> float | None:
    """The limit the row is admitted against: an unexpired override's ``max_budget`` when it sets one, else the
    template's. Rollover carries spend past this cap, not past whichever row happens to own the reset clock."""
    expires_at: Final = row.budget_override_expires_at
    override_active: Final = row.budget_override_id is not None and (expires_at is None or expires_at > now)
    override: Final = row.budget_override if override_active else None
    if override is not None and override.max_budget is not None:
        return _rollover_cap(override.max_budget)
    return _rollover_cap(row.budget.max_budget) if row.budget is not None else None


def _customer_clock_tier(row: _CustomerScopedRow, now: datetime) -> str | None:
    """The budget row whose window resets the row, the one ``_customer_due_where`` matched it through: an unexpired
    override that carries its own duration, else the template."""
    expires_at: Final = row.budget_override_expires_at
    override: Final = row.budget_override
    override_owns_clock: Final = (
        row.budget_override_id is not None
        and (expires_at is None or expires_at > now)
        and override is not None
        and override.budget_duration is not None
    )
    return row.budget_override_id if override_owns_clock else row.budget_id


_CustomerResetKey: TypeAlias = tuple[float | None, str | None, datetime]


def _customer_reset_key(row: _CustomerScopedRow, now: datetime, cascade: "_BudgetCascade") -> _CustomerResetKey:
    tier: Final = _customer_clock_tier(row, now)
    cap: Final = _customer_effective_cap(row, now) if _rollover_enabled() else None
    period_start: Final = cascade.period_starts.get(tier) if tier is not None else None
    return (
        cap,
        cascade.windows.get(tier) if tier is not None else None,
        now if period_start is None else period_start,
    )


def _customer_ids_by_reset(
    rows: Sequence[_CustomerScopedRow], ids: Sequence[str], now: datetime, cascade: "_BudgetCascade"
) -> Mapping[_CustomerResetKey, tuple[str, ...]]:
    capped: Final = tuple(
        (row_id, row) for row_id, row in zip(ids, rows) if _customer_effective_cap(row, now) is not None
    )
    keys: Final = tuple(_customer_reset_key(row, now, cascade) for _, row in capped)
    return MappingProxyType(
        {
            key: tuple(row_id for (row_id, _), row_key in zip(capped, keys) if row_key == key)
            for key in dict.fromkeys(keys)
        }
    )


def _queue_customer_page_resets(
    writes: WindowedSpendResetWrites,
    id_field: str,
    ids_by_reset: Mapping[_CustomerResetKey, tuple[str, ...]],
    starts_unspent_rows: bool,
) -> None:
    """``_queue_enduser_tier_resets`` for one page of customer rows, grouped by the cap each row carries over and the
    window its clock tier closes."""
    for (cap, window, period_start), ids in ids_by_reset.items():
        page = {id_field: {"in": list(ids)}}  # bounded-ok: one page of RESET_BUDGET_JOB_BATCH_SIZE ids
        if starts_unspent_rows:
            writes.queue_period_start(where={**page, **_UNSPENT_ROWS_WHERE}, window=window, period_start=period_start)
        if cap is None:
            writes.queue_spend_zero(where={**page, **_SPENT_ROWS_WHERE}, window=window, period_start=period_start)
            continue
        writes.queue_spend_zero(
            where={**page, "spend": {"gt": 0, "lte": cap}}, window=window, period_start=period_start
        )
        writes.queue_spend_decrement(
            where={**page, "spend": {"gt": cap}}, amount=cap, window=window, period_start=period_start
        )


def _template_governed_where(now: datetime) -> Mapping[str, object]:
    """Teams or members whose window comes from their budget: no override, an expired one, or one without a duration."""
    return {
        "OR": [
            {"budget_override_id": None},
            {"budget_override_expires_at": {"lte": now}},
            {"budget_override": {"is": {"budget_duration": None}}},
        ],
    }


_KEY_DEFAULT_TIERS_QUERY: Final = (
    """SELECT DISTINCT metadata->>'end_user_budget_id' AS budget_id FROM "LiteLLM_VerificationToken" """
    """WHERE metadata->>'end_user_budget_id' = ANY($1::text[])"""
)


_KEY_DEFAULT_CUSTOMERS_QUERY: Final = (
    """WITH charged AS ("""
    """SELECT daily.end_user_id AS user_id, daily.api_key FROM "LiteLLM_DailyEndUserSpend" daily """
    """WHERE daily.end_user_id = ANY($1::text[]) """
    """UNION """
    """SELECT held.user_id, held.api_key FROM unnest($3::text[], $4::text[]) AS held(user_id, api_key)"""
    """) """
    """SELECT spent.user_id, MIN(spent.budget_id) AS budget_id FROM ("""
    """SELECT charged.user_id, token.metadata->>'end_user_budget_id' AS budget_id """
    """FROM charged JOIN "LiteLLM_VerificationToken" token ON token.token = charged.api_key """
    """UNION ALL """
    """SELECT charged.user_id, token.metadata->>'end_user_budget_id' AS budget_id """
    """FROM charged """
    """JOIN "LiteLLM_DeletedVerificationToken" former ON former.token = charged.api_key """
    """JOIN "LiteLLM_VerificationToken" token ON token.key_id = former.key_id """
    """WHERE NOT EXISTS (SELECT 1 FROM "LiteLLM_VerificationToken" holder WHERE holder.token = charged.api_key) """
    """AND NOT EXISTS (SELECT 1 FROM "LiteLLM_DeletedVerificationToken" later """
    """WHERE later.token = former.token AND later.deleted_at > former.deleted_at)"""
    """) spent WHERE spent.budget_id = ANY($2::text[]) GROUP BY spent.user_id"""
)


_HELD_CHARGES_HORIZON_QUERY: Final = (
    """SELECT (CASE WHEN current_setting('track_activities')::boolean """
    """THEN (LEAST(now(), MIN(xact_start)) - interval '1 second') AT TIME ZONE 'UTC' """
    """ELSE '-infinity'::timestamp END)::text AS horizon """
    """FROM pg_stat_activity WHERE datname = current_database() AND backend_type = 'client backend'"""
)


_DELIVERIES_IN_USE_QUERY: Final = (
    """SELECT (EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery") """
    """OR EXISTS (SELECT 1 FROM "LiteLLM_CustomerOrganizationTable")) AS deliveries_in_use"""
)


class _DeliveriesInUseRow(TypedDict):
    deliveries_in_use: ReadOnly[bool]


_DELIVERIES_IN_USE_ROWS: Final = TypeAdapter(tuple[_DeliveriesInUseRow])


_HELD_CHARGES_SELECT: Final = (
    """SELECT held.charged->>'end_user' AS user_id, array_agg(DISTINCT held.charged->>'api_key') AS api_keys """
    """FROM (SELECT accounting_payload->'metadata'->'accounting_entities' AS charged """
    """FROM "LiteLLM_SpendLogDelivery" WHERE state = 'pending'"""
)
_HELD_CHARGES_GROUPED: Final = (
    """) held WHERE held.charged->>'end_user' IS NOT NULL AND held.charged->>'api_key' IS NOT NULL """
    """GROUP BY held.charged->>'end_user'"""
)
_HELD_CHARGES_QUERY: Final = _HELD_CHARGES_SELECT + _HELD_CHARGES_GROUPED
_HELD_CHARGES_SINCE_QUERY: Final = (
    _HELD_CHARGES_SELECT + """ AND next_attempt_at >= $1::timestamp(3)""" + _HELD_CHARGES_GROUPED
)


@dataclass(frozen=True, slots=True)
class _HeldChargeRow:
    user_id: str
    api_keys: frozenset[str]


_HELD_CHARGE_ROWS: Final = TypeAdapter(tuple[_HeldChargeRow, ...])


@dataclass(frozen=True, slots=True)
class _HeldCharges:
    """The keys each customer's pending deliveries were charged through. ``horizon`` is the earliest
    ``next_attempt_at`` a delivery the last read missed can carry, where the next read starts, and ``None``
    before the first read."""

    charges: Mapping[str, frozenset[str]] = field(default_factory=lambda: MappingProxyType({}))
    horizon: str | None = None

    def api_keys(self, user_id: str) -> frozenset[str]:
        return self.charges.get(user_id, frozenset())

    def including(self, rows: Sequence[_HeldChargeRow], horizon: str) -> "_HeldCharges":
        if not rows:
            return replace(self, horizon=horizon)
        return _HeldCharges(
            charges=MappingProxyType(
                {**self.charges, **{row.user_id: self.api_keys(row.user_id) | row.api_keys for row in rows}}
            ),
            horizon=horizon,
        )


def _unlinked_enduser_tier(budget_ids: Sequence[str]) -> str | None:
    """The expiring proxy-wide default tier (litellm.max_end_user_budget_id), which every customer
    with no budget link rides."""
    proxy_default: Final = litellm.max_end_user_budget_id
    return proxy_default if proxy_default in budget_ids else None


def _enduser_candidates_where(cascade: "_BudgetCascade") -> dict[str, object]:
    """Customers a reset of these tiers may touch: the linked ones, and the unlinked ones when a
    default tier expires. ``_enduser_tiers`` then keeps the unlinked ones that ride an expiring tier."""
    linked: Final = _budget_link_where(cascade.budget_ids)
    if cascade.unlinked_enduser_tier is None and not cascade.key_default_tiers:
        return linked
    return {"OR": [linked, {"budget_id": None}]}


def _queue_budget_linked_resets(
    writes: SpendResetWrites,
    cascade: "_BudgetCascade",
    zero_without_spend: bool = False,
) -> None:
    """Reset one linked table's spend for every expiring tier: tiers with a
    rollover cap keep spend beyond the cap (decrement preserves writes racing
    the reset), everything else is zeroed as before. Where a request's spend
    can arrive as a stored delivery, rows with no spend also start their new
    period, so a charge served before the reset that is delivered after it
    stays out of it. ``zero_without_spend`` zeroes every
    row of a tier without a cap instead, as team memberships always have.
    Zero the under-cap rows BEFORE decrementing the over-cap ones: the
    statements run sequentially in one transaction, so the reverse order lets
    the zero re-match a row the decrement just moved into the (0, cap] range
    and erase its carried spend."""
    plain_ids: Final = tuple(bid for bid in cascade.budget_ids if bid not in cascade.rollover_caps)
    stamped_ids: Final = (*cascade.rollover_caps, *(() if zero_without_spend else plain_ids))
    if cascade.starts_unspent_rows:
        for period_start, budget_ids in _budget_ids_by_period_start(cascade, stamped_ids).items():
            writes.queue_period_start(budget_ids, period_start)
    for budget_id, cap in cascade.rollover_caps.items():
        writes.queue_spend_zero(
            where={"budget_id": budget_id, "spend": {"gt": 0, "lte": cap}},
            period_start=_tier_period_start(cascade, budget_id),
        )
        writes.queue_spend_decrement(
            where={"budget_id": budget_id, "spend": {"gt": cap}},
            amount=cap,
            period_start=_tier_period_start(cascade, budget_id),
        )
    zeroed_rows: Final[Mapping[str, object]] = MappingProxyType({}) if zero_without_spend else _SPENT_ROWS_WHERE
    for period_start, budget_ids in _budget_ids_by_period_start(cascade, plain_ids).items():
        writes.queue_spend_zero(where=_budget_link_where(budget_ids, zeroed_rows), period_start=period_start)


def _tier_period_start(cascade: "_BudgetCascade", budget_id: str) -> datetime:
    period_start: Final = cascade.period_starts.get(budget_id)
    return datetime.now(timezone.utc) if period_start is None else period_start


def _budget_ids_by_period_start(
    cascade: "_BudgetCascade", budget_ids: Sequence[str]
) -> Mapping[datetime, tuple[str, ...]]:
    starts: Final = tuple(_tier_period_start(cascade, budget_id) for budget_id in budget_ids)
    return MappingProxyType(
        {
            period_start: tuple(budget_id for budget_id, start in zip(budget_ids, starts) if start == period_start)
            for period_start in dict.fromkeys(starts)
        }
    )


def _enduser_ids_by_tier(tiers: Mapping[str, str]) -> Mapping[str, tuple[str, ...]]:
    return MappingProxyType(
        {
            tier: tuple(user_id for user_id, user_tier in tiers.items() if user_tier == tier)
            for tier in dict.fromkeys(tiers.values())
        }
    )


def _queue_enduser_page_resets(
    writes: WindowedSpendResetWrites, tiers: Mapping[str, str], cascade: "_BudgetCascade"
) -> None:
    """The statements of ``_queue_budget_linked_resets`` for one page of end
    users, keyed by their user ids so each statement touches at most one page.

    A statement matching the budget link reads the whole end-user table (no
    index on budget_id) and updates every linked row at once, which past a few
    million end users outlives the prisma client's 30s request timeout (#46404).
    A page of ids stays under PostgreSQL's per-statement bind ceiling (#40564)
    and the spend predicates still classify each row at write time.
    """
    for tier, user_ids in _enduser_ids_by_tier(tiers).items():
        _queue_enduser_tier_resets(
            writes,
            user_ids,
            cap=cascade.rollover_caps.get(tier),
            window=cascade.windows.get(tier),
            period_start=_tier_period_start(cascade, tier),
            starts_unspent_rows=cascade.starts_unspent_rows,
        )


def _queue_enduser_tier_resets(
    writes: WindowedSpendResetWrites,
    user_ids: Sequence[str],
    cap: float | None,
    window: str | None,
    period_start: datetime,
    starts_unspent_rows: bool,
) -> None:
    page: Final = {"user_id": {"in": list(user_ids)}}  # bounded-ok: one page of RESET_BUDGET_JOB_BATCH_SIZE ids
    if starts_unspent_rows:
        writes.queue_period_start(where={**page, **_UNSPENT_ROWS_WHERE}, window=window, period_start=period_start)
    if cap is None:
        writes.queue_spend_zero(where={**page, **_SPENT_ROWS_WHERE}, window=window, period_start=period_start)
        return
    writes.queue_spend_zero(where={**page, "spend": {"gt": 0, "lte": cap}}, window=window, period_start=period_start)
    writes.queue_spend_decrement(
        where={**page, "spend": {"gt": cap}}, amount=cap, window=window, period_start=period_start
    )


@dataclass(frozen=True, slots=True)
class _BudgetWindowAdvance:
    budget_id: str
    reset_at: datetime
    expected_reset_at: datetime | None
    duration: str


@dataclass(frozen=True, slots=True)
class _BudgetCascade:
    """Everything one budget-tier reset touches, resolved before any write."""

    budgets: tuple[_ResetBudgetRow, ...] = ()
    budget_ids: tuple[str, ...] = ()
    budget_resets: tuple[_BudgetWindowAdvance, ...] = ()
    rollover_caps: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    member_credit_budget_ids: frozenset[str] = frozenset()
    windows: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    period_starts: Mapping[str, datetime] = field(default_factory=lambda: MappingProxyType({}))
    unlinked_enduser_tier: str | None = None
    key_default_tiers: frozenset[str] = frozenset()
    held_charges: _HeldCharges = field(default_factory=_HeldCharges)
    starts_unspent_rows: bool = True

    @property
    def customer_budget_ids(self) -> tuple[str, ...]:
        return tuple(b.budget_id for b in self.budgets if b.max_budget is not None and b.budget_id in self.budget_ids)


@dataclass(frozen=True, slots=True)
class _EndUserWalk:
    """Where the customer walk stands. ``cursor`` is None once it is done, and
    ``truncated`` says a failed page read cut it short of the tail. ``held`` is the
    pending charges committed since the cascade's start-of-sweep read."""

    cursor: str | None = ""
    invalidated: int = 0
    truncated: bool = False
    held: _HeldCharges = field(default_factory=_HeldCharges)


_ENDUSER_WALK_DONE: Final = _EndUserWalk(cursor=None)


def _first_enduser_page(cascade: "_BudgetCascade") -> _EndUserWalk:
    return _EndUserWalk(held=_HeldCharges(horizon=cascade.held_charges.horizon))


@dataclass(frozen=True, slots=True)
class _BudgetCascadeCommitted:
    cascade: _BudgetCascade
    advanced: int
    endusers: _EndUserWalk


@dataclass(frozen=True, slots=True)
class _BudgetCascadeFailed:
    cascade: _BudgetCascade
    error: Exception


_EMPTY_CASCADE: Final = _BudgetCascade()

_InvalidatedCache = Literal["spend counter", "user_api_key_cache"]


@dataclass(frozen=True, slots=True)
class _ChunkOutcome:
    """One chunk of a reset phase: rows read, and rows whose new budget_reset_at
    cleared the due cutoff. Anything else is still due and would come straight
    back on the next fetch, so it is not progress."""

    fetched: int
    advanced: int


_NO_PROGRESS: Final = _ChunkOutcome(fetched=0, advanced=0)


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _count_advanced(reset_ats: Iterable[object], cutoff: datetime) -> int:
    """How many rows the write actually moved past the due cutoff.

    A budget_duration of "0s" (or one the parser cannot read) resolves to the
    current time, so the row is written and stays due. Counting it as progress
    would re-read the same chunk until the per-run cap on every tick.
    """
    utc_cutoff: Final = _as_utc(cutoff)
    return sum(1 for reset_at in reset_ats if isinstance(reset_at, datetime) and _as_utc(reset_at) > utc_cutoff)


def _phase_is_drained(outcome: _ChunkOutcome) -> bool:
    """A short chunk means the due rows ran out. A full chunk that advanced
    nothing would be re-read unchanged forever, so it ends the phase too and
    those rows wait for the next tick."""
    return outcome.fetched < RESET_BUDGET_JOB_BATCH_SIZE or outcome.advanced == 0


async def _run_phase_in_chunks(process_chunk: Callable[[], Awaitable[_ChunkOutcome]]) -> None:
    """Drive one reset phase a chunk at a time, capped so a single run cannot
    spin unbounded: leftovers are picked up by the next tick."""
    for _ in range(RESET_BUDGET_JOB_MAX_CHUNKS_PER_RUN):
        if _phase_is_drained(await process_chunk()):
            return


@dataclass(frozen=True, slots=True)
class _LazyJson:
    """Serialize only if a log record is actually emitted.

    ``logger.debug("... %s", json.dumps(rows))`` evaluates the dump before the
    logger decides to drop the record, so a chunk of rows is serialized on the
    event loop on every tick at any log level. Passing this instead defers the
    work to the formatter.
    """

    value: object

    def __str__(self) -> str:
        return json.dumps(self.value, indent=4, default=str)


class _Lease(Enum):
    """Whether this pod may sweep, and whether it owes a lock release."""

    LEADER = "leader"
    UNGUARDED = "unguarded"
    FOLLOWER = "follower"


_WINDOW_JSON: Final = TypeAdapter(tuple[dict[str, object], ...])
_WINDOW_RESET_ATTEMPTS: Final = 3


def _parse_budget_windows(raw: object) -> tuple[dict[str, object], ...]:
    return _WINDOW_JSON.validate_json(raw) if isinstance(raw, str) else _WINDOW_JSON.validate_python(raw)


def _window_spend_start(
    budget_duration: str, next_reset_at: datetime, reset_settings: BudgetResetSettings
) -> datetime | None:
    try:
        duration_in_seconds(budget_duration)
        start: Final = get_budget_window_start(
            budget_duration, next_reset_at, reset_settings.timezone, reset_settings.reset_time_of_day
        )
        return normalize_budget_window_start(start)
    except (ValueError, OverflowError) as error:
        verbose_proxy_logger.warning("Unparseable budget_duration %s: %s", budget_duration, error)
        return None


@dataclass(frozen=True, slots=True)
class _WindowReset:
    next_reset_at: datetime
    budget_duration: str
    window_start: datetime | None
    counter: tuple[str, float] | None = None


@dataclass(frozen=True, slots=True)
class _WindowSource:
    """A table whose rows carry their own per-window budget limits."""

    table: str
    id_column: str
    log_subject: str
    retry_subject: str
    counters: tuple[Litellm_EntityType, Callable[[str, str], str]] | None

    def page_query(self) -> str:
        """One keyset page, ordered by the primary key so the cursor never repeats a row.

        prisma-client-python cannot null-filter a ``Json?`` column (no DbNull /
        JsonNull sentinel, RobertCraigie/prisma-client-py#714), so the read stays
        raw SQL; the table and column names are module constants, never input.
        """
        return (
            f'SELECT {self.id_column}, budget_limits FROM "{self.table}" '
            f"WHERE budget_limits IS NOT NULL AND {self.id_column} > $1 "
            f"ORDER BY {self.id_column} LIMIT $2"
        )


_WINDOW_SOURCES: Final[tuple[_WindowSource, ...]] = (
    _WindowSource(
        table="LiteLLM_UserTable",
        id_column="user_id",
        log_subject="users",
        retry_subject="user",
        counters=(Litellm_EntityType.USER, user_window_counter),
    ),
    _WindowSource(
        table="LiteLLM_VerificationToken",
        id_column="token",
        log_subject="keys",
        retry_subject="key",
        counters=(Litellm_EntityType.KEY, key_window_counter),
    ),
    _WindowSource(
        table="LiteLLM_TeamTable",
        id_column="team_id",
        log_subject="teams",
        retry_subject="team",
        counters=(Litellm_EntityType.TEAM, team_window_counter),
    ),
    _WindowSource(
        table="LiteLLM_BudgetTable",
        id_column="budget_id",
        log_subject="customer budgets",
        retry_subject="budget",
        counters=None,
    ),
)


def _budget_cascade_event_metadata(
    cascade: _BudgetCascade, endusers: _EndUserWalk = _ENDUSER_WALK_DONE
) -> dict[str, object]:
    return {
        "num_budgets_found": len(cascade.budgets),
        "num_endusers_found": endusers.invalidated,
    }


class ResetBudgetJob:
    """
    Resets the budget for all the keys, users, and teams that need it
    """

    def __init__(
        self,
        proxy_logging_obj: ProxyLogging,
        prisma_client: PrismaClient,
        reset_settings: BudgetResetSettings | None = None,
        pod_lock_manager: PodLockManager | None = None,
        clock: Callable[[], float] = time.monotonic,
        deliveries_configured: Callable[[], bool] = lambda: True,
    ):
        self.proxy_logging_obj: ProxyLogging = proxy_logging_obj
        self.prisma_client: PrismaClient = prisma_client
        self.reset_settings: BudgetResetSettings = reset_settings or get_budget_reset_settings()
        self.pod_lock_manager: PodLockManager | None = pod_lock_manager
        self._deliveries_configured: Callable[[], bool] = deliveries_configured
        self._clock: Callable[[], float] = clock
        self._lease_renewed_at: float | None = None

    @property
    def _new_batch(self) -> Callable[[], PrismaBatch]:
        new_batch: Final[Callable[[], PrismaBatch]] = self.prisma_client.db.batch_
        return new_batch

    @with_service_target(POD_LOCK_TARGET)
    async def _lease_is_held(self, lock_manager: PodLockManager) -> bool:
        """True only when the lease is readable and someone holds it.

        An unreadable lock reports as unheld so the caller sweeps rather than
        skipping; being wrong here costs a duplicate sweep, and the alternative
        strands every expired budget at its cap.
        """
        if lock_manager.redis_cache is None:
            return False
        try:
            lock_key: Final = lock_manager.get_redis_lock_key(RESET_BUDGET_JOB_NAME)
            return bool(await lock_manager.redis_cache.async_get_cache(lock_key))
        except Exception as exc:  # noqa: BLE001  # an unreadable lease must not strand the sweep
            verbose_proxy_logger.warning("Reset budget job: could not read the reset lease: %s", exc)
            return False

    async def _acquire_lease(self) -> _Lease:
        """Elect one sweeper per tick.

        Every pod schedules this job, and each one otherwise re-reads the whole
        due population and writes it back at the same calendar boundary, so a
        fleet multiplies one sweep's Postgres load by its replica count. A
        deployment with no Redis-backed lock manager runs unguarded, as it
        always has.
        """
        lock_manager: Final = self.pod_lock_manager
        if lock_manager is None or lock_manager.redis_cache is None:
            return _Lease.UNGUARDED

        if await lock_manager.acquire_lock(
            cronjob_id=RESET_BUDGET_JOB_NAME,
            ttl=RESET_BUDGET_JOB_LOCK_TTL_SECONDS,
        ):
            return _Lease.LEADER

        if await self._lease_is_held(lock_manager):
            verbose_proxy_logger.debug("Reset budget job: another pod holds the reset lease, skipping this tick")
            return _Lease.FOLLOWER

        # acquire_lock reports contention and an unreachable Redis identically, so
        # treating a failed acquire as contention would skip the sweep on every pod
        # at once for as long as Redis is down. Sweeping unguarded costs duplicate
        # work; not sweeping leaves every expired budget pinned at its cap.
        verbose_proxy_logger.warning(
            "Reset budget job: could not take the reset lease and no other pod holds it, "
            "sweeping unguarded rather than skipping the tick"
        )
        return _Lease.UNGUARDED

    async def reset_budget(
        self,
    ):
        """
        Gets all the non-expired keys for a db, which need spend to be reset

        Resets their spend

        Updates db

        Runs on one pod per tick where a Redis lease is available.
        """
        if self.prisma_client is None:
            return

        lease: Final = await self._acquire_lease()
        if lease is _Lease.FOLLOWER:
            return

        self._lease_renewed_at = self._clock() if lease is _Lease.LEADER else None
        try:
            await self.reset_budget_for_litellm_keys()
            await self.reset_budget_for_litellm_users()
            await self.reset_budget_for_litellm_teams()
            await self.reset_budget_for_litellm_budget_table()
            await self.reset_budget_windows()
        finally:
            self._lease_renewed_at = None
            if lease is _Lease.LEADER and self.pod_lock_manager is not None:
                await self.pod_lock_manager.release_lock(cronjob_id=RESET_BUDGET_JOB_NAME)

    async def _keep_lease(self) -> None:
        """Renew the reset lease once a third of its TTL has gone by, so a sweep that outruns the TTL still holds it.

        A pod whose tick finds the lease expired reads the tiers this sweep has not committed yet as still due and
        resets them again, zeroing the spend their new period has counted. Renewed on database progress rather than a
        timer, so a hung sweep lets the lease lapse.
        """
        renewed_at: Final = self._lease_renewed_at
        lock_manager: Final = self.pod_lock_manager
        if renewed_at is None or lock_manager is None:
            return
        if self._clock() - renewed_at < RESET_BUDGET_JOB_LOCK_TTL_SECONDS / 3:
            return
        if await lock_manager.renew_lock(cronjob_id=RESET_BUDGET_JOB_NAME, ttl=RESET_BUDGET_JOB_LOCK_TTL_SECONDS):
            self._lease_renewed_at = self._clock()
            return
        if self._clock() - renewed_at < RESET_BUDGET_JOB_LOCK_TTL_SECONDS:
            return
        self._lease_renewed_at = None
        verbose_proxy_logger.warning(
            "Reset budget job: could not renew the reset lease, so another pod may start sweeping the same budgets"
        )

    async def _evict_on_every_worker(self, keys: Sequence[str]) -> None:
        if not keys:
            return
        await self._invalidate_cache("user_api_key_cache", keys)
        await broadcast_evictions(keys)

    async def _invalidate_customer_budget_caches(self, entity: CustomerSpendEntity, identities: Sequence[str]) -> None:
        if entity == "member":
            await self._evict_on_every_worker(
                tuple(AuthObject.customer_member(identity).key for identity in identities)
            )
            return
        table: Final = CustomerMemberRepository(self.prisma_client, use_writer=True).table
        parents: Final = (
            {"parent_team_ids": {"has_some": list(identities)}}  # bounded-ok: one RESET_BUDGET_JOB_BATCH_SIZE page
            if entity == "team"
            else {"parent_org_id": {"in": list(identities)}}  # bounded-ok: one RESET_BUDGET_JOB_BATCH_SIZE page
        )
        cursor: str | None = None  # rebind-ok: keyset walk must invalidate every descendant after commit
        while True:
            records = await self._with_db_retry(
                lambda: table.find_many(
                    where={**parents, **({"customer_member_id": {"gt": cursor}} if cursor is not None else {})},
                    order={"customer_member_id": "asc"},
                    take=RESET_BUDGET_JOB_BATCH_SIZE,
                ),
                reason="reset_budget_read_customer_cache_failure",
            )
            if not records:
                return
            rows: tuple[_CustomerMemberRow, ...] = tuple(records)
            await self._invalidate_customer_budget_caches("member", tuple(row.customer_member_id for row in rows))
            if len(rows) < RESET_BUDGET_JOB_BATCH_SIZE:
                return
            cursor = rows[-1].customer_member_id

    async def _with_db_retry(self, operation: Callable[[], Awaitable[_RowT]], *, reason: str) -> _RowT:
        """Reconnect and retry once on a transport error, so a dropped connection
        costs one retry instead of the whole tick.
        """
        result: Final = await call_with_db_reconnect_retry(self.prisma_client, operation, reason=reason)
        await self._keep_lease()
        return result

    async def _with_db_write_retry(self, operation: Callable[[], Awaitable[_RowT]], *, reason: str) -> _RowT:
        """Same, for writes: only replay when the statements provably never
        reached the database. A reset zeroes spend unconditionally, so replaying
        an ambiguous commit would erase spend accrued since it landed.
        """
        result: Final = await call_with_db_reconnect_retry(
            self.prisma_client,
            operation,
            reason=reason,
            retry_safe_error_types=DB_RETRY_SAFE_ERROR_TYPES,
        )
        await self._keep_lease()
        return result

    @staticmethod
    @with_service_target(SPEND_COUNTERS_TARGET)
    async def _invalidate_spend_counter(counter_key: str) -> None:
        """Drop a spend counter so the next read reseeds from the committed DB
        row, the only value that includes increments that raced the reset.

        Call AFTER the DB write commits. Clearing Redis before the DB
        commit opens a window where get_current_spend reads 0 from Redis
        while the DB still holds the pre-reset value, allowing bypass.
        """
        from litellm.proxy.proxy_server import spend_counter_store

        try:
            await spend_counter_store.delete((counter_key, *committed_spend_keys((counter_key,))))
        except Exception as e:
            verbose_proxy_logger.warning(
                "Failed to reset spend counter %s in Redis: %s. Budget may be over-enforced until counter expires.",
                counter_key,
                e,
            )

    @staticmethod
    async def _invalidate_global_proxy_spend_cache() -> None:
        """Drop the cached global-proxy spend accumulator after the proxy
        budget aggregate row is reset, so the next auth-time load reads the
        zeroed row instead of a stale (potentially never-expiring) counter.
        """
        await ResetBudgetJob._invalidate_user_api_key_cache_entry(GLOBAL_PROXY_SPEND_CACHE_KEY)

    @staticmethod
    @with_service_target(AUTH_OBJECTS_TARGET)
    async def _invalidate_user_api_key_cache_entry(cache_key: str) -> None:
        """Drop a stale management-cache entry so the next read fetches from DB.

        Tags and end-users are not reseeded by ``SpendCounterReseed.from_db``;
        for those, when the spend counter expires the budget check falls back
        to ``cached_obj.spend``. Keys, orgs, and team memberships are reseeded
        from the DB, but auth still may consult ``user_api_key_cache`` objects
        whose ``.spend`` field can lag a cross-pod DB reset. Deleting the cache
        entry forces the next auth-time fetch to reload the zeroed row from
        Postgres.
        """
        try:
            from litellm.proxy.proxy_server import user_api_key_cache

            await user_api_key_cache.async_delete_cache(key=cache_key)
        except Exception as e:
            verbose_proxy_logger.warning(
                "Failed to invalidate user_api_key_cache entry %s: %s",
                cache_key,
                e,
            )

    @staticmethod
    async def _invalidate_caches(counter_keys: Sequence[str], cache_keys: Sequence[str]) -> None:
        """Batch twin of ``_invalidate_spend_counter`` and
        ``_invalidate_user_api_key_cache_entry``, after the commit like both:
        one round trip per chunk where a tier's dependents are unbounded."""
        await ResetBudgetJob._invalidate_cache("spend counter", counter_keys)
        await ResetBudgetJob._invalidate_cache("user_api_key_cache", cache_keys)

    @staticmethod
    async def _invalidate_cache(cache: _InvalidatedCache, keys: Sequence[str]) -> None:
        """One cache's share of a batch, awaited separately so either failing
        still leaves the other invalidated."""
        if not keys:
            return
        try:
            from litellm.proxy.proxy_server import spend_counter_store, user_api_key_cache

            match cache:
                case "spend counter":
                    await spend_counter_store.delete((*keys, *committed_spend_keys(keys)))
                case "user_api_key_cache":
                    await user_api_key_cache.async_delete_cache_keys(keys)
                case _:
                    assert_never(cache)
        except Exception as e:
            verbose_proxy_logger.warning(
                "Failed to invalidate %d %s entries: %s. Budgets may be over-enforced until they expire.",
                len(keys),
                cache,
                e,
            )

    async def _key_default_tiers(self, budget_ids: Sequence[str]) -> frozenset[str]:
        """The expiring tiers some key names as its ``end_user_budget_id``.

        Not read when a proxy-wide default is set, which owns the unlinked customers then.
        Read from the writer like ``_closing_windows``: a replica lagging behind a new key would
        let the tier advance past its customers.
        Raises on a failed read so the tiers stay due rather than advance past customers left unreset.
        """
        if litellm.max_end_user_budget_id is not None:
            return frozenset()
        writer: Final = self.prisma_client.writer_db
        database: Final = cast("BudgetLimitsTransaction", writer)  # cast-ok: typed raw query boundary
        rows: Final = await self._with_db_retry(
            lambda: db_spanned(
                "reset_budget_key_default_tiers",
                "LiteLLM_VerificationToken",
                lambda: database.query_raw(_KEY_DEFAULT_TIERS_QUERY, list(budget_ids)),
            ),
            reason="reset_budget_read_key_default_tiers_failure",
        )
        return frozenset(tier for row in rows if isinstance(tier := row.get("budget_id"), str))

    async def _late_deliveries_possible(self) -> bool:
        """Whether a charge served before this reset can still reach a row after it. That needs a stored delivery:
        the ledger or the Rust gateway is configured, a delivery is still stored, or a customer organization exists,
        since a request charged to one stores a delivery whatever the setting. Read from the writer for the reason
        ``_key_default_tiers`` is."""
        if self._deliveries_configured():
            return True
        database: Final = cast("BudgetLimitsTransaction", self.prisma_client.writer_db)  # cast-ok: typed raw query
        rows: Final = await self._with_db_retry(
            lambda: db_spanned(
                "reset_budget_deliveries_in_use",
                "LiteLLM_SpendLogDelivery",
                lambda: database.query_raw(_DELIVERIES_IN_USE_QUERY),
            ),
            reason="reset_budget_read_deliveries_in_use_failure",
        )
        return _DELIVERIES_IN_USE_ROWS.validate_python(rows)[0]["deliveries_in_use"]

    async def _held_charges_at_start(self, key_default_tiers: frozenset[str]) -> _HeldCharges:
        """The pending charges of the whole delivery backlog, read once per sweep rather than once per page of
        customers. Only a key default tier needs them. Raises on a failed read so the tiers stay due."""
        if not key_default_tiers:
            return _HeldCharges()
        return await self._read_held_charges(_HeldCharges())

    async def _read_held_charges(self, held: _HeldCharges) -> _HeldCharges:
        """``held`` plus the pending charges committed since its horizon.

        A delivery's ``next_attempt_at`` is its writer's transaction start, and the delivery shows only once that
        transaction commits. So the next horizon is the oldest transaction start still open before the read takes
        its snapshot, which every delivery the read misses is stamped at or after, less a second for a transaction
        that took its start but has not published it yet. Read from the writer for the reason
        ``_key_default_tiers`` is.
        """
        writer: Final = self.prisma_client.writer_db
        database: Final = cast("BudgetLimitsTransaction", writer)  # cast-ok: typed raw query boundary
        horizon: Final = await self._with_db_retry(
            lambda: db_spanned(
                "reset_budget_held_charges_horizon",
                "pg_stat_activity",
                lambda: database.query_raw(_HELD_CHARGES_HORIZON_QUERY),
            ),
            reason="reset_budget_read_held_charges_failure",
        )
        since: Final = held.horizon
        charges: Final = await self._with_db_retry(
            lambda: db_spanned(
                "reset_budget_held_charges",
                "LiteLLM_SpendLogDelivery",
                lambda: (
                    database.query_raw(_HELD_CHARGES_QUERY)
                    if since is None
                    else database.query_raw(_HELD_CHARGES_SINCE_QUERY, since)
                ),
            ),
            reason="reset_budget_read_held_charges_failure",
        )
        return held.including(_HELD_CHARGE_ROWS.validate_python(charges), horizon=str(horizon[0]["horizon"]))

    async def _enduser_tiers(
        self, rows: Sequence[_EndUserRow], cascade: _BudgetCascade, held: _HeldCharges
    ) -> tuple[Mapping[str, str], _HeldCharges]:
        """The expiring tier each customer of one page rides, leaving out a customer riding none, and ``held``
        with the pending charges committed since its last read.

        A key default is applied at request time and never stored on the customer, so a customer with
        no budget link rides a key's default tier when they spent through a key that names it, delivered or
        still pending: a charge served before the reset but delivered after it would otherwise leave the
        customer out of the reset, and its late delivery counting in the new period. The pending charges are
        the cascade's start-of-sweep read plus ``held``. Several
        expiring at once resolve to the lowest id, so a retried sweep stamps the same window and skips
        the rows already reset. Read from the writer for the reason ``_key_default_tiers`` is.
        """
        linked: Final = {row.user_id: row.budget_id for row in rows if row.budget_id is not None}
        unlinked: Final = tuple(row.user_id for row in rows if row.budget_id is None)
        if cascade.unlinked_enduser_tier is not None:
            return MappingProxyType({**linked, **dict.fromkeys(unlinked, cascade.unlinked_enduser_tier)}), held
        if not unlinked or not cascade.key_default_tiers:
            return MappingProxyType(linked), held
        current: Final = await self._read_held_charges(held) if cascade.starts_unspent_rows else held
        charged: Final = tuple(
            chain.from_iterable(
                ((user_id, api_key) for api_key in cascade.held_charges.api_keys(user_id) | current.api_keys(user_id))
                for user_id in unlinked
            )
        )
        writer: Final = self.prisma_client.writer_db
        database: Final = cast("BudgetLimitsTransaction", writer)  # cast-ok: typed raw query boundary
        key_customers: Final = await self._with_db_retry(
            lambda: db_spanned(
                "reset_budget_key_default_customers",
                "LiteLLM_DailyEndUserSpend",
                lambda: database.query_raw(
                    _KEY_DEFAULT_CUSTOMERS_QUERY,
                    list(unlinked),
                    sorted(cascade.key_default_tiers),
                    [user_id for user_id, _ in charged],
                    [api_key for _, api_key in charged],
                ),
            ),
            reason="reset_budget_read_key_default_customers_failure",
        )
        return (
            MappingProxyType(
                {
                    **linked,
                    **{
                        user_id: tier
                        for row in key_customers
                        if isinstance(user_id := row.get("user_id"), str)
                        and isinstance(tier := row.get("budget_id"), str)
                    },
                }
            ),
            current,
        )

    async def _invalidate_enduser_caches(self, cascade: _BudgetCascade) -> _EndUserWalk:
        """Drop the cached spend of every customer the committed tier reset zeroed.

        Paged like ``_reset_windows_for``, and capless for its reason too: the
        customers on one tier are unbounded, and a cap cannot keep its position
        across pod elections, so it would restart at the first customer forever.
        """
        if not cascade.budget_ids:
            return _ENDUSER_WALK_DONE
        where: Final = _enduser_candidates_where(cascade)
        walk = _first_enduser_page(cascade)
        while walk.cursor is not None:
            walk = await self._invalidate_enduser_page(
                cascade, where=where, cursor=walk.cursor, reached=walk.invalidated, held=walk.held
            )
        return walk

    async def _invalidate_enduser_page(
        self, cascade: _BudgetCascade, where: Mapping[str, object], cursor: str, reached: int, held: _HeldCharges
    ) -> _EndUserWalk:
        """Invalidate one page of customers and say where the walk goes next."""
        try:
            rows: Final = await self._fetch_enduser_page(where=where, cursor=cursor)
        except Exception as e:
            verbose_proxy_logger.warning(
                "Failed to fetch end users for cache invalidation after %s customers (cursor %r): %s. "
                "The customers past that page keep their cached spend until it expires.",
                reached,
                cursor,
                e,
            )
            return _EndUserWalk(cursor=None, invalidated=reached, truncated=True)
        if not rows:
            return _EndUserWalk(cursor=None, invalidated=reached)
        reset_rows, current = await self._rows_to_invalidate(rows, cascade, held)
        await self._invalidate_caches(
            counter_keys=tuple(_enduser_counter_key(row) for row in reset_rows),
            cache_keys=tuple(key for row in reset_rows for key in _enduser_cache_keys(row)),
        )
        walked: Final = reached + len(reset_rows)
        if len(rows) < RESET_BUDGET_JOB_BATCH_SIZE:
            return _EndUserWalk(cursor=None, invalidated=walked)
        return _EndUserWalk(cursor=rows[-1].user_id, invalidated=walked, held=current)

    async def _rows_to_invalidate(
        self, rows: Sequence[_EndUserRow], cascade: _BudgetCascade, held: _HeldCharges
    ) -> tuple[tuple[_EndUserRow, ...], _HeldCharges]:
        """The page's customers on an expiring tier. A failed key default lookup keeps the linked
        ones, so the walk goes on to the later pages."""
        (resolved,) = await asyncio.gather(self._enduser_tiers(rows, cascade, held), return_exceptions=True)
        if isinstance(resolved, Exception):
            verbose_proxy_logger.warning(
                "Failed to read which customers spent through a key default tier: %s. "
                "The unlinked customers of this page keep their cached spend until it expires.",
                resolved,
            )
            return tuple(row for row in rows if row.budget_id is not None), held
        if isinstance(resolved, BaseException):
            raise resolved
        tiers, current = resolved
        return self._rows_on_expiring_tiers(rows, tiers), current

    async def _closing_windows(self, budgets_to_reset: Sequence[_ResetBudgetRow], now: datetime) -> Mapping[str, str]:
        """The window each tier closes, which its end-user resets stamp. A failed
        window advance leaves the name as it was, so the retry skips the end
        users already reset, while the advance opens a new window, and an end
        user moved to another tier carries a name that tier never uses. A tier
        another sweep advanced since the read is no longer due on the writer
        and is left out."""
        budget_ids: Final = tuple(b.budget_id for b in budgets_to_reset if b.budget_id is not None)
        if not budget_ids:
            return MappingProxyType({})
        return await self._with_db_retry(
            lambda: BudgetRepository(self.prisma_client).due_tier_windows(budget_ids, due_before=now),
            reason="reset_budget_read_windows_failure",
        )

    async def _fetch_enduser_page(self, where: Mapping[str, object], cursor: str) -> tuple[_EndUserRow, ...]:
        """One keyset page of customers, ordered by primary key so the cursor never repeats a row."""
        return tuple(
            await self._with_db_retry(
                lambda: EndUserRepository(self.prisma_client).table.find_many(
                    where={**where, "user_id": {"gt": cursor}},
                    order={"user_id": "asc"},
                    take=RESET_BUDGET_JOB_BATCH_SIZE,
                ),
                reason="reset_budget_read_endusers_failure",
            )
        )

    def _next_budget_reset(self, budget: _ResetBudgetRow, now: datetime) -> datetime | None:
        if budget.budget_duration is None:
            return None
        try:
            return compute_budget_reset_at(
                budget_duration=budget.budget_duration,
                settings=self.reset_settings,
                now=now,
                previous_reset=budget.budget_reset_at,
            )
        except (ValueError, OverflowError) as error:
            verbose_proxy_logger.warning(
                "Skipping the reset of budget %s, its budget_duration %s has no next reset time: %s",
                budget.budget_id,
                budget.budget_duration,
                error,
            )
            return None

    def _next_budget_resets(self, budgets: Sequence[_ResetBudgetRow], now: datetime) -> Mapping[str, datetime]:
        return MappingProxyType(
            {
                b.budget_id: reset_at
                for b in budgets
                if b.budget_id is not None and (reset_at := self._next_budget_reset(b, now)) is not None
            }
        )

    async def _collect_budget_cascade(
        self, fetched_budgets: Sequence[_ResetBudgetRow], now: datetime
    ) -> _BudgetCascade:
        """Resolve every row the tiers still due on the writer gate, before any write.

        Keys carrying their own budget_duration are left out: they run on their
        own schedule via reset_budget_for_litellm_keys(), so sweeping them here
        would reset them twice.
        """
        next_resets: Final = self._next_budget_resets(fetched_budgets, now)
        budgets_to_reset: Final = tuple(
            b for b in fetched_budgets if b.budget_duration is None or b.budget_id in next_resets
        )
        windows: Final = await self._closing_windows(budgets_to_reset, now)
        budget_ids: Final = tuple(
            b.budget_id for b in budgets_to_reset if b.budget_id is not None and b.budget_id in windows
        )
        if not budget_ids:
            return _EMPTY_CASCADE
        key_default_tiers: Final = await self._key_default_tiers(budget_ids)
        starts_unspent_rows: Final = await self._late_deliveries_possible()

        rollover_caps: Final[Mapping[str, float]] = MappingProxyType(
            {
                b.budget_id: cap
                for b in budgets_to_reset
                if b.budget_id is not None
                and b.budget_id in windows
                and (cap := _rollover_cap(b.max_budget)) is not None
            }
            if _rollover_enabled()
            else {}
        )
        member_credit_budget_ids: Final = frozenset(
            b.budget_id
            for b in budgets_to_reset
            if b.budget_id is not None
            and b.budget_id in windows
            and b.budget_duration
            and active_rollover_credit(b.max_budget, getattr(b, "rollover_max_budget", None), b.budget_duration, None)
            is not None
        )
        return _BudgetCascade(
            budgets=tuple(fetched_budgets),
            budget_ids=budget_ids,
            budget_resets=tuple(
                _BudgetWindowAdvance(
                    budget_id=b.budget_id,
                    reset_at=next_resets[b.budget_id],
                    expected_reset_at=b.budget_reset_at,
                    duration=b.budget_duration,
                )
                for b in budgets_to_reset
                if b.budget_id is not None and b.budget_id in windows and b.budget_duration is not None
            ),
            rollover_caps=rollover_caps,
            member_credit_budget_ids=member_credit_budget_ids,
            windows=windows,
            period_starts=MappingProxyType(
                {
                    b.budget_id: now if b.budget_reset_at is None else b.budget_reset_at
                    for b in budgets_to_reset
                    if b.budget_id is not None and b.budget_id in windows
                }
            ),
            unlinked_enduser_tier=_unlinked_enduser_tier(budget_ids),
            key_default_tiers=key_default_tiers,
            held_charges=(
                await self._held_charges_at_start(key_default_tiers) if starts_unspent_rows else _HeldCharges()
            ),
            starts_unspent_rows=starts_unspent_rows,
        )

    async def _reset_enduser_spend(self, cascade: _BudgetCascade) -> int:
        """Reset the end users the expiring tiers gate, one committed page at a time.

        Runs before ``_commit_budget_cascade`` so a failure here leaves the
        tiers due: the next tick walks again and skips the end users a
        committed page already reset for the same window.
        Each page invalidates its own caches right after its commit, so no
        zeroed row sits behind a cached spend that still rejects requests.
        Capless like ``_invalidate_enduser_caches``, for its reason.
        """
        if not cascade.budget_ids:
            return 0
        candidates: Final = _enduser_candidates_where(cascade)
        where: Final = candidates if cascade.starts_unspent_rows else {**candidates, **_SPENT_ROWS_WHERE}
        walk = _first_enduser_page(cascade)  # rebind-ok: keyset cursor advances one committed page at a time
        while walk.cursor is not None:
            walk = await self._reset_enduser_page(
                cascade, where=where, cursor=walk.cursor, reached=walk.invalidated, held=walk.held
            )
        return walk.invalidated

    async def _reset_enduser_page(
        self, cascade: _BudgetCascade, where: Mapping[str, object], cursor: str, reached: int, held: _HeldCharges
    ) -> _EndUserWalk:
        rows: Final = await self._fetch_enduser_page(where=where, cursor=cursor)
        if not rows:
            return _EndUserWalk(cursor=None, invalidated=reached)
        tiers, current = await self._enduser_tiers(rows, cascade, held)
        reset_rows: Final = self._rows_on_expiring_tiers(rows, tiers)
        if reset_rows:
            await self._with_db_write_retry(
                lambda: self._commit_enduser_page(tiers, cascade),
                reason="reset_budget_write_endusers_failure",
            )
            await self._invalidate_caches(
                counter_keys=tuple(_enduser_counter_key(row) for row in reset_rows),
                cache_keys=tuple(chain.from_iterable(_enduser_cache_keys(row) for row in reset_rows)),
            )
        walked: Final = reached + len(reset_rows)
        if len(rows) < RESET_BUDGET_JOB_BATCH_SIZE:
            return _EndUserWalk(cursor=None, invalidated=walked)
        return _EndUserWalk(cursor=rows[-1].user_id, invalidated=walked, held=current)

    async def _reset_customer_team_spend(self, cascade: _BudgetCascade) -> None:
        table: Final[CustomerScopeTable[_CustomerTeamRow]] = CustomerTeamRepository(self.prisma_client).table
        await self._reset_customer_scope_spend(
            cascade,
            entity="team",
            table=table,
            batch_table="litellm_customerteamtable",
            id_field="customer_team_id",
            row_id=attrgetter("customer_team_id"),
        )

    async def _reset_customer_member_spend(self, cascade: _BudgetCascade) -> None:
        table: Final[CustomerScopeTable[_CustomerMemberRow]] = CustomerMemberRepository(self.prisma_client).table
        await self._reset_customer_scope_spend(
            cascade,
            entity="member",
            table=table,
            batch_table="litellm_customermembertable",
            id_field="customer_member_id",
            row_id=attrgetter("customer_member_id"),
        )

    async def _reset_customer_scope_spend(
        self,
        cascade: _BudgetCascade,
        entity: CustomerSpendEntity,
        table: CustomerScopeTable[_CustomerRowT],
        batch_table: CustomerSpendTable,
        id_field: str,
        row_id: Callable[[_CustomerRowT], str],
    ) -> None:
        """Reset the customer teams or members the expiring tiers govern, one committed page at a time.

        Paged like ``_reset_enduser_spend``: an aliased request can register a member, so the rows on one
        template are unbounded. Each row carries its own rollover cap, read with its budget rows, because an
        override may set the limit while the template owns the reset clock, or the other way round."""
        if not cascade.budget_ids:
            return
        now: Final = datetime.now(timezone.utc)
        where: Final = _customer_due_where(cascade.budget_ids, now)
        cursor: str | None = ""  # rebind-ok: keyset cursor advances one committed page at a time
        while cursor is not None:
            rows: tuple[_CustomerRowT, ...] = tuple(
                await self._with_db_retry(
                    lambda: table.find_many(
                        where={**where, id_field: {"gt": cursor}},
                        include={"budget": True, "budget_override": True},
                        order={id_field: "asc"},
                        take=RESET_BUDGET_JOB_BATCH_SIZE,
                    ),
                    reason=f"reset_budget_read_customer_{entity}s_failure",
                )
            )
            if not rows:
                return
            ids = tuple(row_id(row) for row in rows)
            ids_by_reset = _customer_ids_by_reset(rows, ids, now, cascade)
            await self._with_db_write_retry(
                lambda: self._commit_customer_page(batch_table, id_field, ids_by_reset, cascade.starts_unspent_rows),
                reason=f"reset_budget_write_customer_{entity}s_failure",
            )
            await self._evict_customer_page(entity, tuple(row_id(row) for row in rows if (row.spend or 0) > 0))
            cursor = ids[-1] if len(rows) == RESET_BUDGET_JOB_BATCH_SIZE else None

    async def _evict_customer_page(self, entity: CustomerSpendEntity, ids: Sequence[str]) -> None:
        if not ids:
            return
        try:
            await self._invalidate_customer_budget_caches(entity, ids)
        except Exception as e:  # noqa: BLE001  # the page is committed; a failed eviction must not stop the walk
            verbose_proxy_logger.warning("Failed to invalidate customer %s hierarchy caches: %s", entity, e)

    async def _commit_customer_page(
        self,
        batch_table: CustomerSpendTable,
        id_field: str,
        ids_by_reset: Mapping[_CustomerResetKey, tuple[str, ...]],
        starts_unspent_rows: bool,
    ) -> None:
        async with (
            db_span("reset_budget_customers", batch_table),
            customer_spend_reset_unit_of_work(self._new_batch, batch_table) as writes,
        ):
            _queue_customer_page_resets(writes, id_field, ids_by_reset, starts_unspent_rows)

    @staticmethod
    def _rows_on_expiring_tiers(rows: Sequence[_EndUserRow], tiers: Mapping[str, str]) -> tuple[_EndUserRow, ...]:
        return tuple(row for row in rows if row.user_id in tiers)

    async def _commit_enduser_page(self, tiers: Mapping[str, str], cascade: _BudgetCascade) -> None:
        async with (
            db_span("reset_budget_endusers", "LiteLLM_EndUserTable"),
            enduser_spend_reset_unit_of_work(self._new_batch) as writes,
        ):
            _queue_enduser_page_resets(writes, tiers, cascade)

    async def _commit_budget_cascade(self, cascade: _BudgetCascade) -> None:
        """Zero the gated spend and advance ``budget_reset_at`` in one transaction.

        Advancing the window on its own hides the tier from every later tick
        while its dependents stay pinned at the cap for the whole window;
        batching both means a mid-cascade failure persists nothing and the rows
        stay due for the next run.
        """
        if not cascade.budget_ids:
            return

        await self._with_db_write_retry(
            lambda: self._commit_budget_cascade_once(cascade),
            reason="reset_budget_write_budget_cascade_failure",
        )

    async def _commit_budget_cascade_once(self, cascade: _BudgetCascade) -> None:
        async with (
            db_span("reset_budget_cascade", "LiteLLM_BudgetTable"),
            budget_cascade_unit_of_work(self._new_batch) as uow,
        ):
            uow.row_locks.queue_row_locks(cascade.budget_ids)
            _queue_budget_linked_resets(uow.organizations, cascade)
            uow.team_memberships.queue_total_spend_repair(cascade.budget_ids)
            _queue_budget_linked_resets(
                uow.team_memberships,
                replace(
                    cascade,
                    budget_ids=tuple(bid for bid in cascade.budget_ids if bid not in cascade.member_credit_budget_ids),
                    rollover_caps=MappingProxyType(
                        {
                            bid: cap
                            for bid, cap in cascade.rollover_caps.items()
                            if bid not in cascade.member_credit_budget_ids
                        }
                    ),
                ),
                zero_without_spend=True,
            )
            _queue_budget_linked_resets(uow.keys, cascade)
            _queue_budget_linked_resets(uow.projects, cascade)
            _queue_budget_linked_resets(uow.tags, cascade)
            _queue_budget_linked_resets(uow.model_access_groups, cascade)
            _queue_budget_linked_resets(
                uow.customer_organizations, replace(cascade, budget_ids=cascade.customer_budget_ids)
            )
            for advance in cascade.budget_resets:
                if advance.budget_id in cascade.member_credit_budget_ids:
                    uow.budgets.queue_member_credit_window_advance(
                        budget_id=advance.budget_id,
                        carry_overage=_rollover_enabled(),
                        budget_reset_at=advance.reset_at,
                        expected_reset_at=advance.expected_reset_at,
                        expected_duration=advance.duration,
                    )
                else:
                    uow.budgets.queue_window_advance(
                        budget_id=advance.budget_id,
                        budget_reset_at=advance.reset_at,
                        period_start=_tier_period_start(cascade, advance.budget_id),
                    )

    async def _spent_linked_evictions(self, cascade: _BudgetCascade) -> tuple[tuple[_RowEvictions, ...], ...]:
        """The cached rows of every linked row the tier reset is about to change the spend of, a page at a time. With
        no late delivery possible, the counters of only those rows too."""
        if not cascade.budget_ids:
            return ()
        sources: Final = (
            _SPENT_ROW_EVICTIONS if cascade.starts_unspent_rows else (*_SPENT_ROW_EVICTIONS, *_STAMPED_ROW_EVICTIONS)
        )
        pages: Final = [await self._spent_pages(source, cascade) for source in sources]
        return tuple(chain.from_iterable(pages))

    async def _spent_pages(
        self, source: _LinkedCacheSource, cascade: _BudgetCascade
    ) -> tuple[tuple[_RowEvictions, ...], ...]:
        return tuple([page async for page in self._linked_pages(source, cascade, spent_only=True)])

    async def _invalidate_budget_cascade_caches(
        self, cascade: _BudgetCascade, spent: Sequence[Sequence[_RowEvictions]]
    ) -> None:
        """Drop the counters of every row the committed tier reset started a new period on, whether or not it had
        spend to zero: a charge still held at the reset sits in the counter, so a row left with it would be admitted
        against the closed period. Paged like ``_invalidate_enduser_caches``, for its reason. Then drop the cached
        rows of the ones whose spend it changed, as ``_spent_linked_evictions`` read them before the commit."""
        if not cascade.budget_ids:
            return
        for source in (_MEMBER_COUNTER_EVICTIONS, *(_STAMPED_ROW_EVICTIONS if cascade.starts_unspent_rows else ())):
            async for page in self._linked_pages(source, cascade, spent_only=False):
                await self._apply_evictions(page)
        for page in spent:
            await self._apply_evictions(page)

    async def _linked_pages(
        self, source: _LinkedCacheSource, cascade: _BudgetCascade, *, spent_only: bool
    ) -> AsyncIterator[tuple[_RowEvictions, ...]]:
        """What each keyset page of a linked table's rows on the expiring tiers drops, until a page comes back short or
        a read fails."""
        cursor: tuple[str, ...] | None = ("",) * len(source.rows.keyset)  # rebind-ok: keyset cursor advances per page
        while cursor is not None:
            rows: Sequence[_LinkedRow] = await self._read_linked_page(
                source.rows, cascade, cursor, spent_only=spent_only
            )
            yield tuple(source.evictions(row, cascade) for row in rows)
            cursor = (
                tuple(str(rows[-1][column]) for column in source.rows.keyset)
                if len(rows) == RESET_BUDGET_JOB_BATCH_SIZE
                else None
            )

    async def _read_linked_page(
        self, table: _LinkedTable, cascade: _BudgetCascade, cursor: tuple[str, ...], *, spent_only: bool
    ) -> Sequence[_LinkedRow]:
        database: Final = cast("BudgetLimitsTransaction", self.prisma_client.db)  # cast-ok: typed raw query boundary
        try:
            return await self._with_db_retry(
                lambda: db_spanned(
                    "reset_budget_linked_caches",
                    table.table,
                    lambda: database.query_raw(
                        table.page_query(spent_only=spent_only),
                        list(cascade.budget_ids),
                        *cursor,
                        RESET_BUDGET_JOB_BATCH_SIZE,
                    ),
                ),
                reason="reset_budget_read_linked_caches_failure",
            )
        except Exception as e:  # noqa: BLE001  # a failed read must not fail the reset, whose spend it only caches
            verbose_proxy_logger.warning(
                "Failed to read %s for cache invalidation (cursor %r): %s. "
                "The rows past that page keep their cached spend until it expires.",
                table.log_subject,
                cursor,
                e,
            )
            return ()

    async def _apply_evictions(self, evictions: Sequence[_RowEvictions]) -> None:
        await self._invalidate_caches(
            counter_keys=tuple(chain.from_iterable(evicted.counter_keys for evicted in evictions)),
            cache_keys=tuple(chain.from_iterable(evicted.cache_keys for evicted in evictions)),
        )
        await self._evict_on_every_worker(tuple(chain.from_iterable(evicted.worker_keys for evicted in evictions)))
        await self._evict_customer_page(
            "org", tuple(chain.from_iterable(evicted.customer_org_ids for evicted in evictions))
        )

    async def _reset_expired_budget_cascade(self) -> _BudgetCascadeCommitted | _BudgetCascadeFailed:
        now: Final = datetime.now(timezone.utc)
        try:
            budgets_to_reset: Final[Sequence[_ResetBudgetRow] | None] = await self._with_db_retry(
                lambda: self.prisma_client.get_data(
                    table_name="budget",
                    query_type="find_all",
                    reset_at=now,
                    limit=RESET_BUDGET_JOB_BATCH_SIZE,
                ),
                reason="reset_budget_read_budgets_failure",
            )
            cascade: Final = await self._collect_budget_cascade(budgets_to_reset or (), now)
        except Exception as e:
            return _BudgetCascadeFailed(cascade=_EMPTY_CASCADE, error=e)

        try:
            await self._reset_enduser_spend(cascade)
            await self._reset_customer_team_spend(cascade)
            await self._reset_customer_member_spend(cascade)
            spent: Final = await self._spent_linked_evictions(cascade)
            await self._commit_budget_cascade(cascade)
        except Exception as e:
            return _BudgetCascadeFailed(cascade=cascade, error=e)

        await self._invalidate_budget_cascade_caches(cascade, spent)
        return _BudgetCascadeCommitted(
            cascade=cascade,
            advanced=_count_advanced(
                (advance.reset_at for advance in cascade.budget_resets),
                cutoff=datetime.now(timezone.utc),
            ),
            endusers=await self._invalidate_enduser_caches(cascade),
        )

    async def reset_budget_for_litellm_budget_table(self) -> None:
        """
        Resets the spend a budget tier gates (end users, team members, keys,
        orgs, tags, model access groups) and advances the tier's
        budget_reset_at. End users commit in pages first, everything else
        lands with the window advance in one transaction.

        Caches are invalidated only after the commit they follow, so a failed
        run cannot leave a zeroed counter in front of an un-reset DB row.
        """
        await _run_phase_in_chunks(self._reset_budget_for_litellm_budget_table_chunk)

    async def _reset_budget_for_litellm_budget_table_chunk(self) -> _ChunkOutcome:
        start_time: Final = time.time()
        outcome: Final = await self._reset_expired_budget_cascade()
        end_time: Final = time.time()

        match outcome:
            case _BudgetCascadeCommitted() as committed:
                asyncio.create_task(
                    self.proxy_logging_obj.service_logging_obj.async_service_success_hook(
                        service=ServiceTypes.RESET_BUDGET_JOB,
                        duration=end_time - start_time,
                        call_type="reset_budget_budget_table",
                        start_time=start_time,
                        end_time=end_time,
                        event_metadata={
                            **_budget_cascade_event_metadata(committed.cascade, committed.endusers),
                            "num_endusers_updated": committed.endusers.invalidated,
                            "num_endusers_failed": 0,
                            "enduser_invalidation_truncated": committed.endusers.truncated,
                        },
                    )
                )
                return _ChunkOutcome(fetched=len(committed.cascade.budgets), advanced=committed.advanced)
            case _BudgetCascadeFailed(cascade=cascade, error=error):
                verbose_proxy_logger.exception(
                    "Failed to reset the budget table cascade (team member, enduser, org, tag and model access "
                    "group spend, plus budget_reset_at); the budgets stay due for the next run, which skips "
                    "the end users already reset for this window: %s",
                    error,
                    exc_info=error,
                )
                asyncio.create_task(
                    self.proxy_logging_obj.service_logging_obj.async_service_failure_hook(
                        service=ServiceTypes.RESET_BUDGET_JOB,
                        duration=end_time - start_time,
                        error=error,
                        call_type="reset_budget_endusers",
                        start_time=start_time,
                        end_time=end_time,
                        event_metadata=_budget_cascade_event_metadata(cascade),
                    )
                )
                return _NO_PROGRESS
            case _:
                assert_never(outcome)

    async def _write_key_reset_updates(self, updated_keys: Sequence[_RowReset[_KeyResetRow]]) -> None:
        """
        Write per-row {spend, budget_reset_at} updates for keys.

        Avoids the batched full-model update path, which trips
        prisma.errors.DataError on any row carrying object_permission_id or
        budget_limits (see #27730). Both fields are rejected by Prisma's
        update input type for LiteLLM_VerificationToken, and the failure
        aborts the entire batch — silently leaving spend over the cap and
        budget_reset_at unchanged forever.
        """
        await self._with_db_write_retry(
            lambda: self._write_key_reset_updates_once(updated_keys),
            reason="reset_budget_write_keys_failure",
        )

    async def _write_key_reset_updates_once(self, updated_keys: Sequence[_RowReset[_KeyResetRow]]) -> None:
        async with (
            db_span("reset_spend_rows", "LiteLLM_VerificationToken"),
            spend_reset_unit_of_work(self._new_batch) as uow,
        ):
            for k in updated_keys:
                if k.row.token is None:
                    continue
                uow.keys.queue_spend_reset(
                    token=k.row.token,
                    budget_reset_at=k.row.budget_reset_at,
                    spend_decrement=k.spend_decrement,
                    expected_reset_at=k.expected_reset_at,
                    spend_after_reset=float(k.row.spend or 0.0),
                    **_selected_budget(k.row),
                )

    async def _write_user_reset_updates(self, updated_users: Sequence[_RowReset[_UserResetRow]]) -> None:
        """
        Write per-row {spend, budget_reset_at} updates for users.

        Mirrors _write_key_reset_updates — avoids the full-model update path
        that trips Prisma's DataError on rows carrying unrecognised fields
        (see #27730).
        """
        await self._with_db_write_retry(
            lambda: self._write_user_reset_updates_once(updated_users),
            reason="reset_budget_write_users_failure",
        )

    async def _write_user_reset_updates_once(self, updated_users: Sequence[_RowReset[_UserResetRow]]) -> None:
        async with (
            db_span("reset_spend_rows", "LiteLLM_UserTable"),
            spend_reset_unit_of_work(self._new_batch) as uow,
        ):
            for u in updated_users:
                if _has_personal_rollover(u.row) and u.row.budget_reset_at is not None:
                    uow.users.queue_credit_reset(
                        user_id=u.row.user_id,
                        budget_reset_at=u.row.budget_reset_at,
                        expected_reset_at=u.expected_reset_at,
                        closed_spend=u.spend_decrement + u.row.spend,
                        spend_decrement=u.spend_decrement,
                        spend_after_reset=u.row.spend,
                        **_selected_budget(u.row),
                    )
                    continue
                uow.users.queue_spend_reset(
                    user_id=u.row.user_id,
                    budget_reset_at=u.row.budget_reset_at,
                    spend_decrement=u.spend_decrement,
                    expected_reset_at=u.expected_reset_at,
                    spend_after_reset=float(u.row.spend or 0.0),
                    **_selected_budget(u.row),
                )

    async def _write_team_reset_updates(self, updated_teams: Sequence[_RowReset[_TeamResetRow]]) -> None:
        """
        Write per-row {spend, budget_reset_at} updates for teams.

        Mirrors _write_key_reset_updates — avoids the full-model update path
        that trips Prisma's DataError on rows carrying unrecognised fields
        (see #27730).
        """
        await self._with_db_write_retry(
            lambda: self._write_team_reset_updates_once(updated_teams),
            reason="reset_budget_write_teams_failure",
        )

    async def _write_team_reset_updates_once(self, updated_teams: Sequence[_RowReset[_TeamResetRow]]) -> None:
        async with (
            db_span("reset_spend_rows", "LiteLLM_TeamTable"),
            spend_reset_unit_of_work(self._new_batch) as uow,
        ):
            for t in updated_teams:
                uow.teams.queue_spend_reset(
                    team_id=t.row.team_id,
                    budget_reset_at=t.row.budget_reset_at,
                    spend_decrement=t.spend_decrement,
                    expected_reset_at=t.expected_reset_at,
                    spend_after_reset=float(t.row.spend or 0.0),
                    **_selected_budget(t.row),
                )

    def _emit_phase_failure(
        self,
        call_type: str,
        error: Exception,
        start_time: float,
        end_time: float,
        event_metadata: dict[str, object],
    ) -> None:
        """Report rows that could not be reset without failing the chunk: the
        rows that did reset are already committed, and raising here would cost
        the phase every remaining chunk this tick.
        """
        verbose_proxy_logger.error("%s: %s", call_type, error)
        asyncio.create_task(
            self.proxy_logging_obj.service_logging_obj.async_service_failure_hook(
                service=ServiceTypes.RESET_BUDGET_JOB,
                duration=end_time - start_time,
                error=error,
                call_type=call_type,
                start_time=start_time,
                end_time=end_time,
                event_metadata=event_metadata,
            )
        )

    async def reset_budget_for_litellm_keys(self) -> None:
        """
        Resets the budget for all the litellm keys

        Catches Exceptions and logs them
        """
        await _run_phase_in_chunks(self._reset_budget_for_litellm_keys_chunk)

    async def _reset_budget_for_litellm_keys_chunk(self) -> _ChunkOutcome:
        now: Final = datetime.utcnow()
        start_time: Final = time.time()
        keys_to_reset: Sequence[_KeyResetRow] | None = None
        try:
            keys_to_reset = await self._with_db_retry(
                lambda: self.prisma_client.get_data(
                    table_name="key",
                    query_type="find_all",
                    expires=now,
                    reset_at=now,
                    limit=RESET_BUDGET_JOB_BATCH_SIZE,
                ),
                reason="reset_budget_read_keys_failure",
            )
            verbose_proxy_logger.debug("Keys to reset %s", _LazyJson(keys_to_reset))
            updated_keys: Final[list[_RowReset[_KeyResetRow]]] = []
            failed_keys: Final[list[Mapping[str, object]]] = []
            if keys_to_reset is not None and len(keys_to_reset) > 0:
                for key in keys_to_reset:
                    try:
                        pre_reset_spend, expected_reset_at = (
                            float(key.spend or 0.0),
                            key.budget_reset_at,
                        )
                        updated_key = await ResetBudgetJob._reset_budget_for_key(
                            key=key,
                            current_time=now,
                            reset_settings=self.reset_settings,
                        )
                        if updated_key is not None:
                            updated_keys.append(
                                _RowReset(
                                    row=updated_key,
                                    spend_decrement=pre_reset_spend - float(updated_key.spend or 0.0),
                                    expected_reset_at=expected_reset_at,
                                )
                            )
                        else:
                            failed_keys.append({"key": key, "error": "Returned None without exception"})
                    except Exception as e:
                        failed_keys.append({"key": key, "error": str(e)})
                        verbose_proxy_logger.exception("Failed to reset budget for key: %s", key)

                verbose_proxy_logger.debug("Updated keys %s", _LazyJson(updated_keys))

                if updated_keys:
                    await self._write_key_reset_updates(updated_keys=updated_keys)
                    for k in updated_keys:
                        token = k.row.token
                        if token:
                            await self._invalidate_spend_counter(key_counter(str(token)))

            end_time = time.time()
            outcome: Final = _ChunkOutcome(
                fetched=len(keys_to_reset) if keys_to_reset else 0,
                advanced=_count_advanced(
                    (k.row.budget_reset_at for k in updated_keys),
                    cutoff=datetime.now(timezone.utc),
                ),
            )
            if len(failed_keys) > 0:
                self._emit_phase_failure(
                    call_type="reset_budget_keys",
                    error=Exception(f"Failed to reset {len(failed_keys)} keys: {json.dumps(failed_keys, default=str)}"),
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_keys_found": len(keys_to_reset) if keys_to_reset else 0,
                    },
                )
                return outcome

            asyncio.create_task(
                self.proxy_logging_obj.service_logging_obj.async_service_success_hook(
                    service=ServiceTypes.RESET_BUDGET_JOB,
                    duration=end_time - start_time,
                    call_type="reset_budget_keys",
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_keys_found": len(keys_to_reset) if keys_to_reset else 0,
                        "num_keys_updated": len(updated_keys),
                        "num_keys_failed": len(failed_keys),
                    },
                )
            )
        except Exception as e:
            end_time = time.time()
            asyncio.create_task(
                self.proxy_logging_obj.service_logging_obj.async_service_failure_hook(
                    service=ServiceTypes.RESET_BUDGET_JOB,
                    duration=end_time - start_time,
                    error=e,
                    call_type="reset_budget_keys",
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_keys_found": len(keys_to_reset) if keys_to_reset else 0,
                    },
                )
            )
            verbose_proxy_logger.exception("Failed to reset budget for keys: %s", e)
            return _NO_PROGRESS
        else:
            return outcome

    async def reset_budget_for_litellm_users(self) -> None:
        """
        Resets the budget for all LiteLLM Internal Users if their budget has expired
        """
        await _run_phase_in_chunks(self._reset_budget_for_litellm_users_chunk)

    async def _reset_budget_for_litellm_users_chunk(self) -> _ChunkOutcome:
        now: Final = datetime.utcnow()
        start_time: Final = time.time()
        users_to_reset: Sequence[_UserResetRow] | None = None
        try:
            users_to_reset = await self._with_db_retry(
                lambda: self.prisma_client.get_data(
                    table_name="user",
                    query_type="find_all",
                    reset_at=now,
                    limit=RESET_BUDGET_JOB_BATCH_SIZE,
                ),
                reason="reset_budget_read_users_failure",
            )
            updated_users: Final[list[_RowReset[_UserResetRow]]] = []
            failed_users: Final[list[Mapping[str, object]]] = []
            if users_to_reset is not None and len(users_to_reset) > 0:
                for user in users_to_reset:
                    try:
                        reset_user = (
                            LiteLLM_UserTable.model_validate(user.model_dump())
                            if _needs_rollover_row_conversion(user)
                            else user
                        )
                        pre_reset_spend, expected_reset_at = (
                            float(reset_user.spend or 0.0),
                            reset_user.budget_reset_at,
                        )
                        updated_user = await ResetBudgetJob._reset_budget_for_user(
                            user=reset_user,
                            current_time=now,
                            reset_settings=self.reset_settings,
                        )
                        if updated_user is not None:
                            updated_users.append(
                                _RowReset(
                                    row=updated_user,
                                    spend_decrement=pre_reset_spend - float(updated_user.spend or 0.0),
                                    expected_reset_at=expected_reset_at,
                                )
                            )
                        else:
                            failed_users.append(
                                {
                                    "user": user,
                                    "error": "Returned None without exception",
                                }
                            )
                    except Exception as e:
                        failed_users.append({"user": user, "error": str(e)})
                        verbose_proxy_logger.exception("Failed to reset budget for user: %s", user)

                verbose_proxy_logger.debug("Updated users %s", _LazyJson(updated_users))
                if updated_users:
                    await self._write_user_reset_updates(updated_users=updated_users)
                    for u in updated_users:
                        user_id = u.row.user_id
                        if user_id:
                            await self._invalidate_spend_counter(user_counter(str(user_id)))
                        if user_id == LITELLM_PROXY_BUDGET_NAME:
                            await self._invalidate_global_proxy_spend_cache()
                    await self._evict_on_every_worker(
                        tuple(
                            AuthObject.user(u.row.user_id).key for u in updated_users if _has_personal_rollover(u.row)
                        )
                    )

            end_time = time.time()
            outcome: Final = _ChunkOutcome(
                fetched=len(users_to_reset) if users_to_reset else 0,
                advanced=_count_advanced(
                    (u.row.budget_reset_at for u in updated_users),
                    cutoff=datetime.now(timezone.utc),
                ),
            )
            if len(failed_users) > 0:
                self._emit_phase_failure(
                    call_type="reset_budget_users",
                    error=Exception(
                        f"Failed to reset {len(failed_users)} users: {json.dumps(failed_users, default=str)}"
                    ),
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_users_found": len(users_to_reset) if users_to_reset else 0,
                    },
                )
                return outcome

            asyncio.create_task(
                self.proxy_logging_obj.service_logging_obj.async_service_success_hook(
                    service=ServiceTypes.RESET_BUDGET_JOB,
                    duration=end_time - start_time,
                    call_type="reset_budget_users",
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_users_found": len(users_to_reset) if users_to_reset else 0,
                        "num_users_updated": len(updated_users),
                        "num_users_failed": len(failed_users),
                    },
                )
            )
        except Exception as e:
            end_time = time.time()
            asyncio.create_task(
                self.proxy_logging_obj.service_logging_obj.async_service_failure_hook(
                    service=ServiceTypes.RESET_BUDGET_JOB,
                    duration=end_time - start_time,
                    error=e,
                    call_type="reset_budget_users",
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_users_found": len(users_to_reset) if users_to_reset else 0,
                    },
                )
            )
            verbose_proxy_logger.exception("Failed to reset budget for users: %s", e)
            return _NO_PROGRESS
        else:
            return outcome

    async def reset_budget_for_litellm_teams(self) -> None:
        """
        Resets the budget for all LiteLLM Internal Teams if their budget has expired
        """
        await _run_phase_in_chunks(self._reset_budget_for_litellm_teams_chunk)

    async def _reset_budget_for_litellm_teams_chunk(self) -> _ChunkOutcome:
        now: Final = datetime.utcnow()
        start_time: Final = time.time()
        teams_to_reset: Sequence[_TeamResetRow] | None = None
        try:
            teams_to_reset = await self._with_db_retry(
                lambda: self.prisma_client.get_data(
                    table_name="team",
                    query_type="find_all",
                    reset_at=now,
                    limit=RESET_BUDGET_JOB_BATCH_SIZE,
                ),
                reason="reset_budget_read_teams_failure",
            )
            updated_teams: Final[list[_RowReset[_TeamResetRow]]] = []
            failed_teams: Final[list[Mapping[str, object]]] = []
            if teams_to_reset is not None and len(teams_to_reset) > 0:
                for team in teams_to_reset:
                    try:
                        pre_reset_spend, expected_reset_at = (
                            float(team.spend or 0.0),
                            team.budget_reset_at,
                        )
                        updated_team = await ResetBudgetJob._reset_budget_for_team(
                            team=team,
                            current_time=now,
                            reset_settings=self.reset_settings,
                        )
                        if updated_team is not None:
                            updated_teams.append(
                                _RowReset(
                                    row=updated_team,
                                    spend_decrement=pre_reset_spend - float(updated_team.spend or 0.0),
                                    expected_reset_at=expected_reset_at,
                                )
                            )
                        else:
                            failed_teams.append(
                                {
                                    "team": team,
                                    "error": "Returned None without exception",
                                }
                            )
                    except Exception as e:
                        failed_teams.append({"team": team, "error": str(e)})
                        verbose_proxy_logger.exception("Failed to reset budget for team: %s", team)

                verbose_proxy_logger.debug("Updated teams %s", _LazyJson(updated_teams))
                if updated_teams:
                    await self._write_team_reset_updates(updated_teams=updated_teams)
                    for t in updated_teams:
                        team_id = t.row.team_id
                        if team_id:
                            await self._invalidate_spend_counter(team_counter(str(team_id)))

            end_time = time.time()
            outcome: Final = _ChunkOutcome(
                fetched=len(teams_to_reset) if teams_to_reset else 0,
                advanced=_count_advanced(
                    (t.row.budget_reset_at for t in updated_teams),
                    cutoff=datetime.now(timezone.utc),
                ),
            )
            if len(failed_teams) > 0:
                self._emit_phase_failure(
                    call_type="reset_budget_teams",
                    error=Exception(
                        f"Failed to reset {len(failed_teams)} teams: {json.dumps(failed_teams, default=str)}"
                    ),
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_teams_found": len(teams_to_reset) if teams_to_reset else 0,
                    },
                )
                return outcome

            asyncio.create_task(
                self.proxy_logging_obj.service_logging_obj.async_service_success_hook(
                    service=ServiceTypes.RESET_BUDGET_JOB,
                    duration=end_time - start_time,
                    call_type="reset_budget_teams",
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_teams_found": len(teams_to_reset) if teams_to_reset else 0,
                        "num_teams_updated": len(updated_teams),
                        "num_teams_failed": len(failed_teams),
                    },
                )
            )
        except Exception as e:
            end_time = time.time()
            asyncio.create_task(
                self.proxy_logging_obj.service_logging_obj.async_service_failure_hook(
                    service=ServiceTypes.RESET_BUDGET_JOB,
                    duration=end_time - start_time,
                    error=e,
                    call_type="reset_budget_teams",
                    start_time=start_time,
                    end_time=end_time,
                    event_metadata={
                        "num_teams_found": len(teams_to_reset) if teams_to_reset else 0,
                    },
                )
            )
            verbose_proxy_logger.exception("Failed to reset budget for teams: %s", e)
            return _NO_PROGRESS
        else:
            return outcome

    @staticmethod
    @with_service_target(SPEND_COUNTERS_TARGET)
    async def _prepare_window_reset(
        window: Mapping[str, object],
        counter_key: str | None,
        spend_counter_store: SpendCounterStore,
        now: datetime,
        reset_settings: BudgetResetSettings,
        planned_counters: dict[str, float] | None = None,  # mutable-ok: ordered per-attempt keyed fold
    ) -> _WindowReset | None:
        next_reset_at: Final = ResetBudgetJob._next_window_reset(window, now, reset_settings)
        if next_reset_at is None:
            return None
        duration: Final = str(window["budget_duration"])
        scheduled_start: Final = _window_spend_start(duration, next_reset_at, reset_settings)
        window_start: Final = (
            rolled_budget_window_start(
                scheduled_start, _as_utc(datetime.fromisoformat(str(window["reset_at"]).replace("Z", "+00:00")))
            )
            if scheduled_start is not None
            else None
        )
        if counter_key is None:
            return _WindowReset(next_reset_at, duration, window_start)
        new_value: Final = await ResetBudgetJob._window_carried_spend(
            window,
            counter_key,
            spend_counter_store,
            planned_counters.get(counter_key) if planned_counters is not None else None,
        )
        if planned_counters is not None:
            planned_counters[counter_key] = new_value  # rebind-ok: stage each duplicate's carry for the next window
        return _WindowReset(next_reset_at, duration, window_start, (counter_key, new_value))

    @staticmethod
    def _next_window_reset(
        window: Mapping[str, object], now: datetime, reset_settings: BudgetResetSettings
    ) -> datetime | None:
        reset_at_str: Final = window.get("reset_at")
        budget_duration: Final = window.get("budget_duration")
        if not isinstance(reset_at_str, str) or not reset_at_str or not isinstance(budget_duration, str):
            return None
        saved_reset_at: Final = datetime.fromisoformat(reset_at_str.replace("Z", "+00:00"))
        if _as_utc(saved_reset_at) > _as_utc(now):
            return None
        return compute_budget_reset_at(
            budget_duration=budget_duration, settings=reset_settings, now=now, previous_reset=saved_reset_at
        )

    @staticmethod
    async def _roll_window_spend_row(
        prisma_client: PrismaClient,
        entity_type: Litellm_EntityType,
        entity_id: str,
        budget_duration: str,
        next_reset_at: datetime,
        reset_settings: BudgetResetSettings | None = None,
    ) -> None:
        """Move this window's LiteLLM_BudgetWindowSpend row onto the window
        that just started, so the maintained total the read path uses starts
        from zero alongside the counter.

        Best effort for standalone callers.
        """
        window_start: Final = _window_spend_start(
            budget_duration, next_reset_at, reset_settings or get_budget_reset_settings()
        )
        if window_start is None:
            return
        try:
            await roll_window_spend_row(
                prisma_client=prisma_client,
                entity_type=entity_type.value,
                entity_id=entity_id,
                window_duration=budget_duration,
                new_window_start=window_start,
            )
        except Exception as e:  # noqa: BLE001  # the row is best effort; counter resets must still land
            verbose_proxy_logger.warning(
                "Failed to roll budget window spend row for %s=%s window=%s: %s",
                entity_type.value,
                entity_id,
                budget_duration,
                e,
            )

    @staticmethod
    @with_service_target(SPEND_COUNTERS_TARGET)
    async def _window_carried_spend(
        window: Mapping[str, object],
        counter_key: str,
        spend_counter_store: SpendCounterStore,
        previous_spend: float | None = None,
    ) -> float:
        """Carry overage from an earlier duplicate's staged balance or the current counter."""
        if not _rollover_enabled():
            return 0.0
        window_max: Final = window.get("max_budget")
        cap: Final = _rollover_cap(window_max) if isinstance(window_max, (int, float)) else None
        if cap is None:
            return 0.0
        if previous_spend is not None:
            return _carried_spend(previous_spend, cap)
        try:
            current, _ = await spend_counter_store.read(counter_key)
        except Exception as e:  # noqa: BLE001  # an unreadable counter falls back to a plain zero reset
            verbose_proxy_logger.warning("Failed to read spend counter %s for rollover: %s", counter_key, e)
            return 0.0
        if current is None:
            return 0.0
        return _carried_spend(float(current), cap)

    async def reset_budget_windows(self) -> None:
        """
        For keys and teams with budget_limits, reset any individual windows where
        reset_at <= now. Only the expired windows are reset; other windows are untouched.
        """

        from litellm.proxy.proxy_server import spend_counter_store

        now: Final = datetime.utcnow()
        for source in _WINDOW_SOURCES:
            try:
                await self._reset_windows_for(source=source, now=now, spend_counter_store=spend_counter_store)
            except Exception as e:
                verbose_proxy_logger.exception("Failed to reset budget windows for %s: %s", source.log_subject, e)

    async def _reset_windows_for(
        self,
        source: _WindowSource,
        now: datetime,
        spend_counter_store: SpendCounterStore,
    ) -> None:
        """Walk one table's windowed rows a page at a time, to the end.

        Paging is what bounds the memory: the previous form pulled every row
        carrying budget_limits into one result set on every tick, which grows
        with the deployment's key count and is paid on the event loop.

        The walk deliberately has no per-run page cap. A cap has to remember
        where it stopped, and that position cannot live in the process: the
        lease is released after each sweep, so the next tick can elect a
        different pod whose own position is unset. It would restart at the first
        row and never reach the tail, pinning those windows at their cap for
        good. The cursor strictly advances, so the walk terminates on its own
        without needing a bound.
        """
        cursor = ""
        while True:
            next_cursor = await self._reset_window_page(
                source=source,
                cursor=cursor,
                now=now,
                spend_counter_store=spend_counter_store,
            )
            if next_cursor is None:
                return
            cursor = next_cursor

    async def _reset_window_page(
        self,
        source: _WindowSource,
        cursor: str,
        now: datetime,
        spend_counter_store: SpendCounterStore,
    ) -> str | None:
        """Reset one page of windows; return the next cursor, or None when drained."""
        database: Final = cast("BudgetLimitsTransaction", self.prisma_client.db)  # cast-ok: typed raw query boundary
        rows: Final = await self._with_db_retry(
            lambda: db_spanned(
                "reset_budget_windows",
                source.table,
                lambda: database.query_raw(source.page_query(), cursor, RESET_BUDGET_JOB_BATCH_SIZE),
            ),
            reason=f"reset_budget_read_{source.retry_subject}_windows_failure",
        )
        for row in rows:
            if not row["budget_limits"]:
                continue
            try:
                await self._reset_window_row(
                    source,
                    str(row[source.id_column]),
                    _parse_budget_windows(row["budget_limits"]),
                    now,
                    spend_counter_store,
                )
            except Exception as error:  # noqa: BLE001  # one failed entity must not stop later rows or pages
                if source.counters is None:
                    raise
                verbose_proxy_logger.exception(
                    "Failed to reset budget windows for %s=%s: %s", source.table, row[source.id_column], error
                )

        if len(rows) < RESET_BUDGET_JOB_BATCH_SIZE:
            return None
        return str(rows[-1][source.id_column])

    async def _commit_window_resets(
        self,
        source: _WindowSource,
        row_id: str,
        windows: Sequence[Mapping[str, object]],
        resets: Sequence[_WindowReset | None],
    ) -> bool:
        updated: Final = tuple(
            window
            if reset is None
            else {
                **window,
                "reset_at": reset.next_reset_at.isoformat(),
                **({"window_start": reset.window_start.isoformat()} if reset.window_start is not None else {}),
            }
            for window, reset in zip(windows, resets, strict=True)
        )
        spend_windows: Final = tuple(
            (reset.budget_duration, reset.window_start)
            for reset in resets
            if source.counters is not None and reset is not None and reset.window_start is not None
        )
        async with self.prisma_client.tx() as tx_ctx:
            transaction: Final = cast("BudgetLimitsTransaction", tx_ctx)  # cast-ok: Prisma raw transaction queries
            async with db_span("write_budget_windows", source.table):
                accepted: Final = await compare_and_swap_budget_limits(
                    transaction, source.table, row_id, json.dumps(windows), json.dumps(updated)
                )
            if not accepted:
                return False
            if source.counters is not None:
                await roll_window_spend_rows(transaction, source.counters[0].value, row_id, spend_windows)
        return True

    @with_service_target(SPEND_COUNTERS_TARGET)
    async def _reset_window_row(
        self,
        source: _WindowSource,
        row_id: str,
        windows: Sequence[Mapping[str, object]],
        now: datetime,
        spend_counter_store: SpendCounterStore,
        attempt: int = 0,
    ) -> None:
        planned_counters: Final[dict[str, float]] = {}  # mutable-ok: linear ordered fold without copying per window
        resets: Final = tuple(
            [
                await self._prepare_window_reset(
                    window,
                    source.counters[1](row_id, str(window.get("budget_duration", "")))
                    if source.counters is not None
                    else None,
                    spend_counter_store,
                    now,
                    self.reset_settings,
                    planned_counters,
                )
                for window in windows
            ]
        )
        if not any(resets):
            return
        accepted: Final = await self._with_db_write_retry(
            lambda: self._commit_window_resets(source, row_id, windows, resets),
            reason=f"reset_budget_write_{source.retry_subject}_windows_failure",
        )
        if accepted:
            counters: Final = dict(reset.counter for reset in resets if reset is not None and reset.counter is not None)
            for counter_key, carried_spend in counters.items():
                try:
                    await spend_counter_store.set(counter_key, carried_spend)
                except Exception as redis_err:
                    verbose_proxy_logger.warning("Failed to reset Redis counter %s: %s", counter_key, redis_err)
            return
        if attempt + 1 >= _WINDOW_RESET_ATTEMPTS:
            verbose_proxy_logger.warning("Budget windows changed during reset for %s=%s", source.table, row_id)
            return
        async with self.prisma_client.tx() as tx_ctx:
            transaction: Final = cast("BudgetLimitsTransaction", tx_ctx)  # cast-ok: Prisma raw transaction queries
            rows: Final = await transaction.query_raw(
                f'SELECT budget_limits FROM "{source.table}" WHERE "{source.id_column}" = $1::text', row_id
            )
        if not rows or not rows[0]["budget_limits"]:
            return
        fresh: Final = _parse_budget_windows(rows[0]["budget_limits"])
        await self._reset_window_row(source, row_id, fresh, now, spend_counter_store, attempt + 1)

    @staticmethod
    async def _reset_budget_common(
        item: "_TeamResetRow | _UserResetRow | _KeyResetRow",
        current_time: datetime,
        item_type: Literal["key", "team", "user"],
        reset_settings: BudgetResetSettings,
    ):
        """
        In-place, updates spend=0, and sets budget_reset_at to current_time + budget_duration

        Common logic for resetting budget for a team, user, or key.

        Spend-counter invalidation happens in the caller, AFTER the DB write
        commits. Zeroing the counter here would open a bypass window when the
        DB write fails: get_current_spend reads 0 from Redis while the DB
        still holds the pre-reset value, admitting requests past the cap.
        """
        try:
            item.spend = (
                _carried_spend(
                    item.spend,
                    _rollover_cap(
                        item.effective_max_budget() if isinstance(item, LiteLLM_UserTable) else item.max_budget
                    ),
                )
                if _rollover_enabled()
                else 0.0
            )
            if hasattr(item, "budget_duration") and item.budget_duration is not None:
                item.budget_reset_at = compute_budget_reset_at(
                    budget_duration=item.budget_duration,
                    settings=reset_settings,
                    now=current_time,
                    previous_reset=item.budget_reset_at,
                )
            return item
        except Exception as e:
            verbose_proxy_logger.exception("Error resetting budget for %s: %s. Item: %s", item_type, e, item)
            raise e

    @staticmethod
    async def _reset_budget_for_team(
        team: _TeamResetRow,
        current_time: datetime,
        reset_settings: BudgetResetSettings,
    ) -> "_TeamResetRow | None":
        await ResetBudgetJob._reset_budget_common(
            item=team,
            current_time=current_time,
            item_type="team",
            reset_settings=reset_settings,
        )
        return team

    @staticmethod
    async def _reset_budget_for_user(
        user: _UserResetRow,
        current_time: datetime,
        reset_settings: BudgetResetSettings,
    ) -> "_UserResetRow | None":
        await ResetBudgetJob._reset_budget_common(
            item=user,
            current_time=current_time,
            item_type="user",
            reset_settings=reset_settings,
        )
        return user

    @staticmethod
    async def _reset_budget_for_key(
        key: _KeyResetRow,
        current_time: datetime,
        reset_settings: BudgetResetSettings,
    ) -> "_KeyResetRow | None":
        await ResetBudgetJob._reset_budget_common(
            item=key,
            current_time=current_time,
            item_type="key",
            reset_settings=reset_settings,
        )
        return key
