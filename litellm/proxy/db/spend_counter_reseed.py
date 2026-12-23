"""
Coalesced reseed of spend counters from the authoritative DB.

When a Redis spend counter expires (or is missing on a fresh pod), enforcement
must read the current spend from somewhere. The in-process management cache
(`user_api_key_cache.team_membership.spend`, etc.) is per-pod and lags DB
writes from other pods, so trusting it allows budget bypass in multi-pod
deployments. This module reseeds from the authoritative DB instead.

A per-counter singleflight lock collapses concurrent reseeds on the same pod
to one DB query per cold-cache window. The lock dict is bounded LRU to cap
memory in long-lived deployments.
"""

import asyncio
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Optional

from pydantic import TypeAdapter

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import SPEND_COUNTER_RESEED_LOCKS_MAX_SIZE
from litellm.litellm_core_utils.core_helpers import float_of
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.proxy._types import Litellm_EntityType
from litellm.proxy.applied_budgets.entities import (
    END_USER,
    KEY,
    MIGRATED,
    ORGANIZATION,
    PROJECT,
    TEAM,
    TEAM_MEMBER,
    USER,
    EntitySpec,
    compound_entity_id,
)
from litellm.proxy.applied_budgets.spend import entity_period_spend, flush_decides_destination
from litellm.proxy.applied_budgets.windows import APPLIED_WINDOW_SPEND_SQL, windows_may_be_applied
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup, db_lookup_gate
from litellm.proxy.management_helpers.customer_hierarchy import customer_row_reset_at
from litellm.proxy.spend_tracking.spend_counter_batch import (
    read_batched_spend_counter,
    record_spend_counter_value,
)
from litellm.redis.stores.spend_counters import END_USER_COUNTER_PREFIX, SPEND_COUNTERS_TARGET, SpendCounterStore
from litellm.redis.stores.spend_counters.types import parse_customer_window_counter, parse_team_member_counter
from litellm.repositories.end_user_repository import EndUserRepository
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.project_repository import ProjectRepository
from litellm.repositories.spend_logs_repository import SpendLogsRepository
from litellm.repositories.table_repositories import (
    BudgetWindowSpendRepository,
    CustomerMemberRepository,
    CustomerOrganizationRepository,
    CustomerTeamRepository,
)
from litellm.repositories.team_membership_repository import TeamMembershipRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BudgetWindowSpend
    from prisma.types import LiteLLM_EndUserTableWhereUniqueInput

    from litellm.proxy.utils import PrismaClient


_WINDOW_SPEND_ENTITY_TYPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Key": Litellm_EntityType.KEY.value,
        "Team": Litellm_EntityType.TEAM.value,
        "User": Litellm_EntityType.USER.value,
        "customer_org": Litellm_EntityType.CUSTOMER_ORG.value,
        "customer_team": Litellm_EntityType.CUSTOMER_TEAM.value,
        "customer_member": Litellm_EntityType.CUSTOMER_MEMBER.value,
        "app": Litellm_EntityType.APP.value,
        "app_customer_org": Litellm_EntityType.APP_CUSTOMER_ORG.value,
        "app_customer_member": Litellm_EntityType.APP_CUSTOMER_MEMBER.value,
        "app_group": Litellm_EntityType.APP_GROUP.value,
        "app_group_customer_org": Litellm_EntityType.APP_GROUP_CUSTOMER_ORG.value,
    }
)

_WINDOW_SPEND_LOG_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Key": "api_key",
        "Team": "team_id",
        "User": "user",
    }
)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def recorded_window_spend(
    row: "LiteLLM_BudgetWindowSpend | None",
    entity_type: str,
    expected_window_start: datetime | None,
) -> float | None:
    if expected_window_start is None:
        return None
    if row is None or _as_utc(row.window_start) < _as_utc(expected_window_start):
        return 0.0 if entity_type.startswith(("customer_", "app")) else None
    return float(row.spend or 0.0)


_APPLIED_WINDOW_SPEND: Final[TypeAdapter[Sequence[Mapping[str, object]]]] = TypeAdapter(Sequence[Mapping[str, object]])

_APPLIED_COUNTERS: Final[Mapping[str, EntitySpec]] = MappingProxyType(
    {
        "spend:key:": KEY,
        "spend:user:": USER,
        "spend:team:": TEAM,
        "spend:org:": ORGANIZATION,
        "spend:project:": PROJECT,
    }
)


def _applied_counter(counter_key: str) -> tuple[EntitySpec, tuple[str, ...], str] | None:
    """The entity a primary counter stands for, with its key values and the id its applied budgets carry."""
    member: Final = parse_team_member_counter(counter_key)
    if member is not None:
        user_id, team_id = member
        return TEAM_MEMBER, (team_id, user_id), compound_entity_id(user_id, team_id)
    return next(
        (
            (spec, (counter_key[len(prefix) :],), counter_key[len(prefix) :])
            for prefix, spec in _APPLIED_COUNTERS.items()
            if counter_key.startswith(prefix)
        ),
        None,
    )


_CUSTOMER_SPECS: Final[Mapping[str, EntitySpec]] = MappingProxyType(
    {spec.entity_type: spec for spec in MIGRATED if spec.entity_type.startswith(("customer_", "app"))}
)
_CUSTOMER_OVERRIDE_INCLUDE: Final = MappingProxyType({"budget": True, "budget_override": True})
_CUSTOMER_COUNTER: Final = re.compile(
    r"spend:(customer_org|customer_team|customer_member|app|app_customer_org|app_customer_member|app_group|app_group_customer_org):(.+):"
    r"(lifetime|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})?)"
)


def _customer_counter_period_matches(row: object, period: str) -> bool:
    try:
        expected: Final = None if period == "lifetime" else datetime.fromisoformat(period)
    except ValueError:
        return False
    actual: Final = customer_row_reset_at(row, datetime.now(timezone.utc))
    if expected is None or actual is None:
        return expected is actual
    return _as_utc(actual) == _as_utc(expected)


class SpendCounterReseed:
    """
    Reseeds spend counters from the authoritative DB and warms the cache,
    coalesced via per-counter singleflight locks.

    Counter key prefixes map to DB tables:
        spend:key:{token}                 -> LiteLLM_VerificationToken.spend
        spend:team:{team_id}              -> LiteLLM_TeamTable.spend
        spend:team_member:{uid}:{tid}     -> LiteLLM_TeamMembership.spend
        spend:user:{user_id}              -> LiteLLM_UserTable.spend
        spend:org:{org_id}                -> LiteLLM_OrganizationTable.spend
        spend:project:{project_id}        -> LiteLLM_ProjectTable.spend

    End-user and tag spend counters intentionally do not reseed here. Their
    auth paths already load the corresponding objects via get_end_user_object()
    and get_tag_objects_batch(); callers pass those values as fallback_spend.
    end_user_from_db is the one end-user read, used only as the budget floor when
    a counter sits below that cached spend: a worker that did not run the budget
    reset still caches the pre-reset end-user object, and LiteLLM_EndUserTable
    is the row the reset zeroed.
    """

    _locks: ClassVar["OrderedDict[str, asyncio.Lock]"] = OrderedDict()
    _registry_lock: ClassVar[asyncio.Lock | None] = None

    @staticmethod
    async def counter_lock(counter_key: str) -> asyncio.Lock:
        return await SpendCounterReseed._get_lock(counter_key)

    @staticmethod
    async def _get_lock(counter_key: str) -> asyncio.Lock:
        if SpendCounterReseed._registry_lock is None:
            SpendCounterReseed._registry_lock = asyncio.Lock()
        async with SpendCounterReseed._registry_lock:
            lock = SpendCounterReseed._locks.get(counter_key)
            if lock is not None:
                SpendCounterReseed._locks.move_to_end(counter_key)
                return lock
            lock = asyncio.Lock()
            SpendCounterReseed._locks[counter_key] = lock
            if len(SpendCounterReseed._locks) > SPEND_COUNTER_RESEED_LOCKS_MAX_SIZE:
                SpendCounterReseed._locks.popitem(last=False)
            return lock

    @staticmethod
    @with_service_target(SPEND_COUNTERS_TARGET)
    async def increment_in_memory(spend_counter_store: SpendCounterStore, counter_key: str, increment: float) -> float:
        """Apply local deltas after an in-flight reseed establishes the spend balance."""
        lock: Final = await SpendCounterReseed._get_lock(counter_key)
        async with lock:
            return spend_counter_store.increment_local(counter_key, increment)

    @staticmethod
    async def from_db(prisma_client: Optional["PrismaClient"], counter_key: str) -> float | None:
        """
        Read the authoritative spend for a counter from the DB.

        Returns the spend value (including 0.0) when the DB is reachable
        and the row exists. Returns None when prisma is unavailable, the
        row is missing, the key format is unrecognized, or the query
        raises. Callers use None to fall back to a caller-supplied source.
        """
        if prisma_client is None:
            return None
        customer_window: Final = parse_customer_window_counter(counter_key)
        if customer_window is not None:
            scope, entity_id, duration, start = customer_window
            return await SpendCounterReseed.window_from_db(prisma_client, scope, entity_id, duration, start)
        # Per-window key/team counters share prefixes with primary counters
        # but don't correspond to a DB row. Do not reject arbitrary entity IDs
        # or tag names that merely contain ":window:".
        if SpendCounterReseed._is_key_or_team_window_counter(counter_key):
            return None
        applied: Final = _applied_counter(counter_key)
        if applied is not None and flush_decides_destination():
            spec, entity_keys, applied_id = applied
            try:
                both_sides: Final = await bounded_db_lookup(
                    entity_period_spend(prisma_client.db, spec, (entity_keys,)), name="spend_counter"
                )
            except Exception:  # noqa: BLE001  # a failed read falls back to the caller's source, like the row read below
                verbose_proxy_logger.exception("SpendCounterReseed.from_db: failed for %s", counter_key)
                return None
            return both_sides.get(applied_id)
        try:
            row: Final = await bounded_db_lookup(
                SpendCounterReseed._counter_row(prisma_client, counter_key), name="spend_counter"
            )
        except Exception:
            verbose_proxy_logger.exception("SpendCounterReseed.from_db: failed for %s", counter_key)
            return None
        if row is None:
            return None
        customer: Final = _CUSTOMER_COUNTER.fullmatch(counter_key)
        if customer is not None and not _customer_counter_period_matches(row, customer.group(3)):
            return None
        if customer is not None and flush_decides_destination():
            return await SpendCounterReseed._customer_spend_on_both_sides(
                prisma_client, (customer.group(1), customer.group(2))
            )
        return float(getattr(row, "spend", 0.0) or 0.0)

    @staticmethod
    async def _customer_spend_on_both_sides(prisma_client: "PrismaClient", counter: tuple[str, str]) -> float | None:
        family, entity_id = counter
        spec: Final = _CUSTOMER_SPECS[family]
        first, _, second = entity_id.partition(":")
        keys: Final = (entity_id,) if spec.compound is None else (first, second)
        try:
            both_sides: Final = await bounded_db_lookup(
                entity_period_spend(prisma_client.db, spec, (keys,)), name="spend_counter"
            )
        except Exception:  # noqa: BLE001  # a failed read falls back to the caller's source, like the row read
            verbose_proxy_logger.exception("SpendCounterReseed.from_db: failed for %s %s", family, entity_id)
            return None
        return both_sides.get(entity_id if spec.compound is None else compound_entity_id(first, second))

    @staticmethod
    async def _group_counter_row(prisma_client: "PrismaClient", family: str, entity_id: str) -> object | None:
        from litellm.proxy.management_helpers.app_groups import AppGroupOrganizationRepository, AppGroupRepository
        from litellm.proxy.management_helpers.apps import app_scope_identity

        if family == "app_group":
            return await AppGroupRepository(prisma_client).table.find_unique(where={"app_group_id": entity_id})
        group_id, customer_id = app_scope_identity(entity_id)
        return await AppGroupOrganizationRepository(prisma_client).table.find_unique(
            where={"app_group_id_customer_org_id": {"app_group_id": group_id, "customer_org_id": customer_id}}
        )

    @staticmethod
    async def _counter_row(prisma_client: "PrismaClient", counter_key: str) -> object | None:
        async with db_lookup_gate.current():
            customer: Final = _CUSTOMER_COUNTER.fullmatch(counter_key)
            if customer is not None:
                family, entity_id, _ = customer.groups()
                if family in ("app_group", "app_group_customer_org"):
                    return await SpendCounterReseed._group_counter_row(prisma_client, family, entity_id)
                if family == "app" or family.startswith("app_"):
                    from litellm.proxy.management_helpers.apps import (
                        AppCustomerMemberRepository,
                        AppCustomerOrganizationRepository,
                        AppRepository,
                        app_scope_identity,
                    )

                    if family == "app":
                        return await AppRepository(prisma_client).table.find_unique(where={"app_id": entity_id})
                    app_id, customer_id = app_scope_identity(entity_id)
                    if family == "app_customer_org":
                        return await AppCustomerOrganizationRepository(prisma_client).table.find_unique(
                            where={
                                "app_id_customer_org_id": {
                                    "app_id": app_id,
                                    "customer_org_id": customer_id,
                                },
                            }
                        )
                    return await AppCustomerMemberRepository(prisma_client).table.find_unique(
                        where={
                            "app_id_customer_member_id": {
                                "app_id": app_id,
                                "customer_member_id": customer_id,
                            },
                        }
                    )
                if family == "customer_org":
                    return await CustomerOrganizationRepository(prisma_client).table.find_unique(
                        where={"customer_org_id": entity_id}, include={"budget": True}
                    )
                if family == "customer_team":
                    return await CustomerTeamRepository(prisma_client).table.find_unique(
                        where={"customer_team_id": entity_id},
                        include=_CUSTOMER_OVERRIDE_INCLUDE,
                    )
                return await CustomerMemberRepository(prisma_client).table.find_unique(
                    where={"customer_member_id": entity_id}, include=_CUSTOMER_OVERRIDE_INCLUDE
                )
            if counter_key.startswith("spend:key:"):
                token: Final = counter_key[len("spend:key:") :]
                return await VerificationTokenRepository(prisma_client).table.find_unique(where={"token": token})
            if counter_key.startswith("spend:team_member:"):
                member: Final = parse_team_member_counter(counter_key)
                if member is None:
                    return None
                user_id, team_id = member
                return await TeamMembershipRepository(prisma_client).table.find_unique(
                    where={"user_id_team_id": {"user_id": user_id, "team_id": team_id}}
                )
            if counter_key.startswith("spend:team:"):
                return await TeamRepository(prisma_client).table.find_unique(
                    where={"team_id": counter_key[len("spend:team:") :]}
                )
            if counter_key.startswith("spend:user:"):
                return await UserRepository(prisma_client).table.find_unique(
                    where={"user_id": counter_key[len("spend:user:") :]}
                )
            if counter_key.startswith("spend:org:"):
                return await OrganizationRepository(prisma_client).table.find_unique(
                    where={"organization_id": counter_key[len("spend:org:") :]}
                )
            if counter_key.startswith("spend:project:"):
                return await ProjectRepository(prisma_client).table.find_unique(
                    where={"project_id": counter_key[len("spend:project:") :]}
                )
            return None

    @staticmethod
    async def end_user_from_db(prisma_client: Optional["PrismaClient"], counter_key: str) -> float | None:
        if prisma_client is None or not counter_key.startswith(END_USER_COUNTER_PREFIX):
            return None
        end_user_id: Final = counter_key[len(END_USER_COUNTER_PREFIX) :]
        where: Final[LiteLLM_EndUserTableWhereUniqueInput] = {"user_id": end_user_id}
        if flush_decides_destination():
            try:
                both_sides: Final = await bounded_db_lookup(
                    entity_period_spend(prisma_client.db, END_USER, ((end_user_id,),)), name="end_user_spend"
                )
            except Exception:  # noqa: BLE001  # a failed floor read falls back to the cached spend, like from_db
                verbose_proxy_logger.exception("SpendCounterReseed.end_user_from_db: failed for %s", counter_key)
                return None
            return both_sides.get(end_user_id)
        try:
            row: Final = await bounded_db_lookup(
                EndUserRepository(prisma_client).table.find_unique(where=where), name="end_user_spend"
            )
        except Exception:  # noqa: BLE001  # a failed floor read falls back to the cached spend, like from_db
            verbose_proxy_logger.exception("SpendCounterReseed.end_user_from_db: failed for %s", counter_key)
            return None
        if row is None:
            return None
        return float(row.spend or 0.0)

    @staticmethod
    def _is_key_or_team_window_counter(counter_key: str) -> bool:
        for prefix in ("spend:key:", "spend:team:"):
            if not counter_key.startswith(prefix):
                continue
            _, separator, duration = counter_key.rpartition(":window:")
            if not separator or not duration:
                return False
            try:
                duration_in_seconds(duration)
            except Exception:
                return False
            return True
        return False

    @staticmethod
    async def _read_active_batch(counter_key: str) -> tuple[float | None, bool] | None:
        """The request's MGET answers for this counter; a Redis miss there is authoritative."""
        return await read_batched_spend_counter(counter_key)

    @staticmethod
    @with_service_target(SPEND_COUNTERS_TARGET)
    async def coalesced(
        prisma_client: Optional["PrismaClient"],
        spend_counter_store: SpendCounterStore,
        counter_key: str,
        require_cache_warm: bool = False,
    ) -> float | None:
        """
        Reseed a cold spend counter from the DB and warm the cache,
        coalesced via a per-counter lock so concurrent callers (read path
        + write path) collapse to one DB query per cold-cache window.

        Returns the spend value (including 0.0 from a fresh budget reset)
        when the DB read succeeds, or None when the DB is unavailable.
        """
        lock: Final = await SpendCounterReseed._get_lock(counter_key)
        async with lock:
            cached: Final = await SpendCounterReseed._read_cached(spend_counter_store, counter_key)
            if cached is not None:
                return cached

            db_spend: Final = await SpendCounterReseed.from_db(prisma_client, counter_key)
            if db_spend is None:
                return None
            # Warm even when 0 so subsequent reads hit cache, not DB.
            #
            # Seed via SET NX (cross-pod safe): only one pod initializes the
            # Redis key with db_spend; concurrent seeders read the winner's
            # value. INCRBYFLOAT-of-db_spend from N pods would multiply the
            # counter (N x db_spend) and trigger spurious budget alerts.
            try:
                seeded: Final = await spend_counter_store.seed(counter_key, db_spend, increment_if_lost=False)
            except Exception:
                verbose_proxy_logger.exception(
                    "SpendCounterReseed.coalesced: failed to warm counter %s",
                    counter_key,
                )
                if require_cache_warm:
                    raise
                return float(db_spend)
            if spend_counter_store.has_redis:
                record_spend_counter_value(counter_key, float(seeded))
            return float(seeded)

    @staticmethod
    async def _read_cached(spend_counter_store: SpendCounterStore, counter_key: str) -> float | None:
        """Re-check after acquiring the lock. A clean Redis miss, in the request's MGET or a GET, skips memory,
        which only holds this pod's writes."""
        value, _ = await SpendCounterReseed._cached_reading(spend_counter_store, counter_key)
        return None if value is None else float(value)

    @staticmethod
    async def _cached_reading(spend_counter_store: SpendCounterStore, counter_key: str) -> tuple[float | None, bool]:
        batched: Final = await SpendCounterReseed._read_active_batch(counter_key)
        return batched if batched is not None else await spend_counter_store.read(counter_key)

    @staticmethod
    async def window_from_table(
        prisma_client: Optional["PrismaClient"],
        entity_type: str,
        entity_id: str,
        window_duration: str,
        expected_window_start: datetime,
    ) -> float | None:
        """
        Read the maintained per-window spend row by primary key.

        Returns the row's spend only when the row belongs to the window the
        caller is enforcing, i.e. ``row.window_start >= expected_window_start``.
        A row at or past the expected start was rolled by a pod whose reset_at
        was at least as fresh as this caller's, so it is trusted; an older row
        means the window boundary was crossed and nothing has rolled the row
        yet, so its spend belongs to a previous window.

        Returns None for a missing, stale or unreadable row so the caller falls
        back to the spend-logs aggregate. ``entity_type`` is the counter-facing
        label ("Key"/"Team"); anything else has no row and returns None.
        """
        if prisma_client is None:
            return None
        row_entity_type: Final = _WINDOW_SPEND_ENTITY_TYPES.get(entity_type)
        if row_entity_type is None:
            return None

        try:
            row: Final = await BudgetWindowSpendRepository(prisma_client).table.find_unique(
                where={
                    "entity_type_entity_id_window_duration": {
                        "entity_type": row_entity_type,
                        "entity_id": entity_id,
                        "window_duration": window_duration,
                    }
                }
            )
        except Exception:  # noqa: BLE001  # any read failure (DB, stale prisma client) must degrade to the aggregate path
            verbose_proxy_logger.exception(
                "SpendCounterReseed.window_from_table: failed for %s=%s window=%s",
                entity_type,
                entity_id,
                window_duration,
            )
            return None

        recorded: Final = recorded_window_spend(row, entity_type, expected_window_start)
        if not windows_may_be_applied():
            return recorded
        try:
            applied: Final = _APPLIED_WINDOW_SPEND.validate_python(
                await prisma_client.db.query_raw(
                    APPLIED_WINDOW_SPEND_SQL,
                    row_entity_type,
                    entity_id,
                    window_duration,
                    _as_utc(expected_window_start).isoformat(),
                )
            )
        except Exception:  # noqa: BLE001  # any read failure must degrade to the aggregate path
            verbose_proxy_logger.exception(
                "SpendCounterReseed.window_from_table: applied read failed for %s=%s window=%s",
                entity_type,
                entity_id,
                window_duration,
            )
            return None
        return (recorded or 0.0) + float_of(applied[0]["spend"]) if applied else recorded

    @staticmethod
    async def window_from_db(
        prisma_client: Optional["PrismaClient"],
        entity_type: str,
        entity_id: str,
        window_duration: str | None,
        window_start: datetime,
    ) -> float | None:
        """
        Authoritative window spend: the maintained row first, falling back to
        the spend-logs aggregate only when no current row exists.

        The aggregate range-scans an unindexed table, so it must stay a
        transitional path (window configured before the row existed) rather
        than a steady-state read.
        """
        if window_duration is not None:
            from_table: Final = await SpendCounterReseed.window_from_table(
                prisma_client=prisma_client,
                entity_type=entity_type,
                entity_id=entity_id,
                window_duration=window_duration,
                expected_window_start=window_start,
            )
            if from_table is not None:
                return from_table
        return await SpendCounterReseed.window_from_spend_logs(
            prisma_client=prisma_client,
            entity_type=entity_type,
            entity_id=entity_id,
            window_start=window_start,
        )

    @staticmethod
    async def window_from_spend_logs(
        prisma_client: Optional["PrismaClient"],
        entity_type: str,
        entity_id: str,
        window_start: datetime,
    ) -> float | None:
        if prisma_client is None:
            return None

        group_field: Final = _WINDOW_SPEND_LOG_FIELDS.get(entity_type)
        if group_field is None:
            return None
        where: Final = {
            group_field: entity_id,
            "startTime": {"gte": window_start},
        }

        try:
            response: Final = await SpendLogsRepository(prisma_client).table.group_by(
                by=[group_field],
                where=where,
                sum={"spend": True},
            )
        except Exception:
            verbose_proxy_logger.exception(
                "SpendCounterReseed.window_from_spend_logs: failed for %s=%s",
                entity_type,
                entity_id,
            )
            return None

        if not response:
            return 0.0
        first_row: Final = response[0]
        sum_row: Final = first_row.get("_sum") if isinstance(first_row, dict) else getattr(first_row, "_sum", None)
        spend: Final = sum_row.get("spend") if isinstance(sum_row, dict) else getattr(sum_row, "spend", None)
        return float(spend or 0.0)

    @staticmethod
    @with_service_target(SPEND_COUNTERS_TARGET)
    async def coalesced_window(
        prisma_client: Optional["PrismaClient"],
        spend_counter_store: SpendCounterStore,
        counter_key: str,
        entity_type: str,
        entity_id: str,
        window_duration: str | None,
        window_start: datetime,
        *,
        require_authoritative: bool = False,
    ) -> float | None:
        strict: Final = require_authoritative or entity_type.startswith("customer_")
        lock: Final = await SpendCounterReseed._get_lock(counter_key)
        async with lock:
            cached, authoritative = await SpendCounterReseed._cached_reading(spend_counter_store, counter_key)
            if strict and spend_counter_store.has_redis and not authoritative:
                # A pod-local value or durable floor omits other workers' holds and unflushed charges.
                return None
            if cached is not None:
                return cached

            window_spend: Final = await SpendCounterReseed.window_from_db(
                prisma_client=prisma_client,
                entity_type=entity_type,
                entity_id=entity_id,
                window_duration=window_duration,
                window_start=window_start,
            )
            if window_spend is None:
                return None
            try:
                seeded: Final = await spend_counter_store.seed(counter_key, window_spend, increment_if_lost=True)
            except Exception:
                verbose_proxy_logger.exception(
                    "SpendCounterReseed.coalesced_window: failed to warm counter %s",
                    counter_key,
                )
                if strict:
                    return None
                raise
            if spend_counter_store.has_redis:
                record_spend_counter_value(counter_key, float(seeded))
            return float(seeded)
