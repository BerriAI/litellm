"""
Daily rollup for per-model PTU (provisioned throughput) flat cost.

v1 reads PTU config straight off the model deployment
(``LiteLLM_ProxyModelTable.model_info``): a deployment carrying ``ptu_count``
and ``cost_per_ptu_per_hour`` accrues flat cost of
``ptu_count * cost_per_ptu_per_hour * active_hours`` for a given UTC day, where
``active_hours`` is the overlap between the day and the optional
``[ptu_effective_from, ptu_effective_to)`` window (a window opening at 23:00
charges one hour that day). The amount is written to ``LiteLLM_DailyTeamSpend``
under a sentinel api_key so the rows are distinguishable from per-request rows
and share the existing unique constraint.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from itertools import chain, groupby
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    PTU_LAPSED_ALERT_LIMIT,
    PTU_PRUNE_SKEW_GRACE_SECONDS,
    PTU_ROLLUP_JOB_ID,
    PTU_ROLLUP_LOCK_TTL_SECONDS,
    PTU_ROLLUP_MAX_BACKFILL_DAYS,
    PTU_SENTINEL_API_KEY,
)
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.ptu_pricing import ptu_terms
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import POD_LOCK_TARGET
from litellm.proxy.db.db_transaction_queue.spend_log_cleanup import daily_spend_rollups_pruned_before
from litellm.proxy.db.destructive_migrations import destructive_migration_runner
from litellm.proxy.spend_tracking.ptu_feature_flag import is_ptu_cost_attribution_enabled
from litellm.repositories.model_repository import ModelRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.utils import get_utc_datetime

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router


class _DailyTeamSpendRepository(PrismaTableRepository["prisma_models.LiteLLM_DailyTeamSpend"]):
    table_name = "litellm_dailyteamspend"


def _daily_team_spend_table(prisma_client: "PrismaClient") -> "TableActions[prisma_models.LiteLLM_DailyTeamSpend]":
    """The sentinel rows this rollup writes, reads back and prunes."""
    return _DailyTeamSpendRepository(prisma_client).table


def _proxy_model_table(prisma_client: "PrismaClient") -> "TableActions[prisma_models.LiteLLM_ProxyModelTable]":
    """The stored deployments the rollup scans for PTU config."""
    return ModelRepository(prisma_client).table


class _SentinelBatchTable(Protocol):
    def create(self, *, data: Mapping[str, object]) -> None: ...

    def upsert(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...

    def delete_many(self, *, where: Mapping[str, object]) -> None: ...


class _SentinelBatch(Protocol):
    @property
    def litellm_dailyteamspend(self) -> _SentinelBatchTable: ...


class _SentinelBatchManager(Protocol):
    async def __aenter__(self) -> _SentinelBatch: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None: ...


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


def _sentinel_batch(prisma_client: "PrismaClient") -> _SentinelBatchManager:
    batch: Final[_SentinelBatchManager] = prisma_client.db.batch_()
    return batch


_HOURS_PER_DAY: Final = 24
_PRUNE_ID_CHUNK_SIZE: Final = 5_000
_UPSERT_ATTEMPTS: Final = 3
_UPSERT_RETRY_BACKOFF_SECONDS: Final = 0.5


@dataclass(frozen=True, slots=True)
class RollupResult:
    day: date
    models_processed: int
    rows_written: int
    rows_failed: int = 0
    lapsed: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BackfillResult:
    start: date
    end: date
    days_scanned: int
    rows_written: int
    rows_failed: int = 0


@dataclass(frozen=True, slots=True)
class PTUModel:
    """One team's holding on a deployment carrying valid manual PTU config: the whole count
    under a single team_id, or that team's share of a split deployment."""

    model_id: str
    model_name: str
    team_id: str
    ptu_count: int
    cost_per_ptu_per_hour: float
    effective_from: datetime | None = None
    effective_to: datetime | None = None


def _public_model_name(row: object, model_info: Mapping[str, object]) -> str:
    """The name an operator recognises for this deployment.

    Creating a team-scoped deployment rewrites model_name to a synthetic routing key
    (``model_name_<team_id>_<uuid4>``) and keeps the chosen name in
    ``model_info.team_public_model_name``. A PTU deployment held by one team_id carries
    that synthetic name; keying the sentinel row on it would file each charge under a
    UUID that no usage view can resolve and that never lines up with the same model's
    request rows. A deployment split into ptu_shares keeps the name it was declared with.
    """
    public_name: Final = model_info.get("team_public_model_name")
    if isinstance(public_name, str) and public_name:
        return public_name
    return str(getattr(row, "model_name", "") or "")


_DECODED_JSON: Final = TypeAdapter(object)


def _decode_model_info(raw: object) -> "Mapping[str, object] | None":
    """A deployment's model_info as a mapping, decoding a JSON string, else None.

    Valid JSON that is not an object decodes to a list or a scalar, which every caller
    would then read fields off, so it is rejected here rather than raised past them.
    """
    if isinstance(raw, str):
        try:
            decoded: Final = _DECODED_JSON.validate_python(json.loads(raw))
        except (TypeError, ValueError):
            return None
        return decoded if isinstance(decoded, dict) else None
    if isinstance(raw, Mapping):
        return raw
    return None


@dataclass(frozen=True, slots=True)
class _PTUDeployment:
    """A deployment in the shape ``_parse_ptu_models`` reads, whatever declared it.

    A ``LiteLLM_ProxyModelTable`` row already has it. A router entry does not: its id
    lives in ``model_info.id`` rather than on the entry itself.
    """

    model_id: str
    model_name: str
    model_info: Mapping[str, object]


def _router_deployment(deployment: _SupportsGet) -> _PTUDeployment | None:
    """A router ``model_list`` entry in the shape the parser reads, else None.

    An id is required rather than defaulted because it keys the sentinel row: every
    deployment without one would collapse onto a single row per team and only the last
    would be billed. The mapping is copied because the router rewrites entries in place
    while the rollup runs.
    """
    model_info: Final = _decode_model_info(deployment.get("model_info"))
    if model_info is None:
        return None
    model_id: Final = model_info.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None
    return _PTUDeployment(
        model_id=model_id,
        model_name=str(deployment.get("model_name") or ""),
        model_info=MappingProxyType(dict(model_info)),
    )


def _parse_ptu_models(row: object) -> tuple[PTUModel, ...]:
    """One PTUModel per team the deployment's valid PTU config attributes capacity to, else empty.

    A deployment held by one team_id yields one entry carrying the whole count; a deployment
    split into ptu_shares yields one per team carrying that team's share, so each team's row
    accrues its share of the flat cost.
    """
    model_info: Final = _decode_model_info(getattr(row, "model_info", None))
    if model_info is None:
        return ()
    terms: Final = ptu_terms(model_info)
    if terms is None:
        return ()
    return tuple(
        PTUModel(
            model_id=str(getattr(row, "model_id", "") or ""),
            model_name=_public_model_name(row, model_info),
            team_id=team_id,
            ptu_count=share,
            cost_per_ptu_per_hour=terms.cost_per_ptu_per_hour,
            effective_from=terms.effective_from,
            effective_to=terms.effective_to,
        )
        for team_id, share in sorted(terms.shares.items())
    )


def _active_hours_on_day(model: PTUModel, day: date) -> float:
    """Hours the model's PTU window overlaps ``day`` (UTC), clamped to [0, 24]."""
    day_start: Final = datetime.combine(day, time.min, tzinfo=timezone.utc)
    day_end: Final = day_start + timedelta(days=1)
    start: Final = max(day_start, model.effective_from) if model.effective_from else day_start
    end: Final = min(day_end, model.effective_to) if model.effective_to else day_end
    if end <= start:
        return 0.0
    return (end - start).total_seconds() / 3600.0


def _compute_daily_flat_cost(model: PTUModel, day: date) -> float:
    """Flat cost for ``day``: ptu_count * cost_per_ptu_per_hour * active_hours."""
    return float(model.ptu_count) * model.cost_per_ptu_per_hour * _active_hours_on_day(model, day)


@dataclass(frozen=True, slots=True)
class _PTUCharge:
    """One sentinel row's worth of flat cost for a deployment on a day.

    ``model_id`` is the row's identity and goes in the unique key; ``model_name`` is what
    an operator reads and rides alongside it. A deployment can be renamed, so keying on
    the name would let two runs holding different config views write the same day twice.
    """

    team_id: str
    model_id: str
    model_name: str
    flat_cost: float


def _aggregate_charges(ptu_models: tuple[PTUModel, ...], day: date) -> tuple[_PTUCharge, ...]:
    """One charge per deployment that accrues cost on ``day``. Zero-cost deployments are
    dropped, which keeps a day outside a window from writing a row.

    Deployments sharing a public name inside a team no longer need collapsing: each keys
    its own row on its own id, and the read path merges them back under the shared name.
    """
    return tuple(
        _PTUCharge(
            team_id=model.team_id,
            model_id=model.model_id,
            model_name=model.model_name,
            flat_cost=_compute_daily_flat_cost(model, day),
        )
        for model in sorted(ptu_models, key=lambda m: (m.team_id, m.model_id))
        if _compute_daily_flat_cost(model, day) > 0
    )


@dataclass(frozen=True, slots=True)
class _DeploymentDay:
    """Every team's charge for one deployment on one UTC day.

    The backfill counts a deployment day as priced once any team's row exists for it, so
    the charges are written together or not at all: a day where only some teams' rows
    landed would read as priced and the missing teams would never be billed.
    """

    date_str: str
    charges: tuple[_PTUCharge, ...]

    @property
    def model_id(self) -> str:
        return self.charges[0].model_id


def _deployment_days(charges: tuple[_PTUCharge, ...], date_str: str) -> tuple[_DeploymentDay, ...]:
    by_deployment: Final = sorted(charges, key=lambda charge: (charge.model_id, charge.team_id))
    return tuple(
        _DeploymentDay(date_str=date_str, charges=tuple(group))
        for _, group in groupby(by_deployment, key=lambda charge: charge.model_id)
    )


def _deployment_day_rows_filter(deployment_day: _DeploymentDay) -> "Mapping[str, object]":
    """Every sentinel row of the deployment day, whichever team it bills, as a plain dict for the
    same reason as ``_prune_filter``."""
    return {
        "date": deployment_day.date_str,
        "api_key": PTU_SENTINEL_API_KEY,
        "model": deployment_day.model_id,
    }


def _sentinel_row(charge: _PTUCharge, date_str: str) -> "Mapping[str, object]":
    return {
        "team_id": charge.team_id,
        "date": date_str,
        "api_key": PTU_SENTINEL_API_KEY,
        "model": charge.model_id,
        "model_group": charge.model_name,
        "custom_llm_provider": "",
        "mcp_namespaced_tool_name": "",
        "endpoint": "",
        "ptu_flat_cost": charge.flat_cost,
    }


def _queue_deployment_day(table: _SentinelBatchTable, deployment_day: _DeploymentDay) -> None:
    """Queue the replacement of one deployment day's sentinel-api_key rows on LiteLLM_DailyTeamSpend:
    the day's rows go, then one row per charged team is upserted. While an older release's
    wider unique key is in place the seven column upsert has no matching constraint, so the
    rows are created instead, which the delete just before makes equivalent.

    Both land in the day's one transaction, so rerunning a priced day after its shares moved
    bills it to the new holders alone, whether or not the run may prune. The delete is scoped
    by the day and deployment rather than by the teams no longer charged, since a share map
    names any number of teams and a negated team list would be an unbounded ``NOT IN``.

    ``model`` holds the deployment id because it is part of the table's unique key and a
    rename must not move the row. ``model_group`` carries the operator-facing name, which
    is outside the key and is what the usage views display.
    """
    now: Final = datetime.now(timezone.utc)
    table.delete_many(where=_deployment_day_rows_filter(deployment_day))
    wide_key: Final = bool(destructive_migration_runner.defaulted_key_columns("LiteLLM_DailyTeamSpend"))
    for charge in deployment_day.charges:
        if wide_key:
            table.create(data=_sentinel_row(charge, deployment_day.date_str))
        else:
            table.upsert(
                where={
                    "team_id_date_api_key_model_custom_llm_provider_mcp_namespaced_tool_name_endpoint": {
                        "team_id": charge.team_id,
                        "date": deployment_day.date_str,
                        "api_key": PTU_SENTINEL_API_KEY,
                        "model": charge.model_id,
                        "custom_llm_provider": "",
                        "mcp_namespaced_tool_name": "",
                        "endpoint": "",
                    }
                },
                data={
                    "create": _sentinel_row(charge, deployment_day.date_str),
                    "update": {
                        "model_group": charge.model_name,
                        "ptu_flat_cost": charge.flat_cost,
                        "updated_at": now,
                    },
                },
            )


async def _write_deployment_day_with_retry(prisma_client: "PrismaClient", deployment_day: _DeploymentDay) -> bool:
    """Write one deployment day's charges in one transaction, retrying transient failures.
    Returns False once attempts are spent, with none of that day's rows written.

    The upserts are idempotent on the sentinel unique key, so a retry can only rewrite the
    same amounts for the same day. Retrying in-run matters because the scheduled job moves
    on to the next date: a write lost here waits for the next night's backfill.
    """
    teams: Final = ",".join(charge.team_id for charge in deployment_day.charges)
    for attempt in range(1, _UPSERT_ATTEMPTS + 1):
        try:
            async with _sentinel_batch(prisma_client) as batch:
                _queue_deployment_day(batch.litellm_dailyteamspend, deployment_day)
            return True
        except Exception as exc:  # noqa: BLE001  # one bad deployment day must not stop the batch
            await destructive_migration_runner.refresh_after_key_mismatch(exc, prisma_client)
            if attempt < _UPSERT_ATTEMPTS:
                verbose_proxy_logger.warning(
                    "PTU rollup: write attempt %d/%d failed for model=%s teams=%s day=%s: %s",
                    attempt,
                    _UPSERT_ATTEMPTS,
                    deployment_day.charges[0].model_name,
                    teams,
                    deployment_day.date_str,
                    exc,
                )
                await asyncio.sleep(_UPSERT_RETRY_BACKOFF_SECONDS * attempt)
                continue
            verbose_proxy_logger.error(
                "PTU rollup: write failed after %d attempts for model=%s teams=%s day=%s "
                "(rerun the rollup for that date to recover): %s",
                _UPSERT_ATTEMPTS,
                deployment_day.charges[0].model_name,
                teams,
                deployment_day.date_str,
                exc,
            )
    return False


async def _write_deployment_days(prisma_client: "PrismaClient", deployment_days: tuple[_DeploymentDay, ...]) -> int:
    landed: Final = tuple(
        [await _write_deployment_day_with_retry(prisma_client, deployment_day) for deployment_day in deployment_days]
    )
    return sum(len(day.charges) for day, ok in zip(deployment_days, landed, strict=True) if ok)


@dataclass(frozen=True, slots=True)
class _LoadedDeployments:
    """The deployments a run will price, and every deployment id it looked at.

    The id set is deliberately wider than the priced set. A deployment whose PTU config
    was removed produces no charge and still has to be prunable, so bounding the prune on
    what priced would strand its old rows forever. It is also a guaranteed superset of the
    priced set, or a run could write a charge that falls outside its own delete filter.
    """

    models: tuple[PTUModel, ...]
    scanned_ids: frozenset[str]


def _config_deployments(router: "Router | None", *, owned_by_db: frozenset[str]) -> tuple[_PTUDeployment, ...]:
    """Deployments the router holds that no ``LiteLLM_ProxyModelTable`` row owns.

    ``db_model`` is forced True on every deployment loaded from that table and defaults to
    False on ModelInfo, so the complement is what config.yaml declared. A per-request
    credential clone carries ``original_model_id`` and reuses its source's PTU config under
    a fresh id, so pricing it would bill one reservation once per distinct client key.
    """
    entries: Final[tuple[object, ...]] = tuple((router.registry().all() if router is not None else None) or ())
    records: Final = tuple(_router_deployment(require_attributes(entry, _SupportsGet, "get")) for entry in entries)
    return tuple(
        record
        for record in records
        if record is not None
        and record.model_info.get("db_model") is not True
        and record.model_info.get("original_model_id") is None
        and record.model_id not in owned_by_db
    )


async def _load_ptu_models(prisma_client: "PrismaClient", *, router: "Router | None") -> _LoadedDeployments:
    """Every deployment carrying valid manual PTU config, and every id the scan saw.

    Reserved capacity is billed by the provider whichever file declared it, so a
    deployment the proxy only knows from config.yaml accrues alongside the stored ones.
    The router is handed in rather than read off the proxy module, so a run prices exactly
    the deployments its caller declares and nothing a co-resident process left behind.
    """
    rows: Final = await _proxy_model_table(prisma_client).find_many()
    db_ids: Final = frozenset(model_id for row in rows if (model_id := str(getattr(row, "model_id", "") or "")))
    config_records: Final = _config_deployments(router, owned_by_db=db_ids)
    models: Final = tuple(chain.from_iterable(_parse_ptu_models(row) for row in (*rows, *config_records)))
    return _LoadedDeployments(
        models=models,
        scanned_ids=db_ids
        | frozenset(record.model_id for record in config_records)
        | frozenset(model.model_id for model in models),
    )


async def run_ptu_flat_cost_rollup(
    prisma_client: "PrismaClient",
    target_date: date | None = None,
    may_prune: bool = True,
    router: "Router | None" = None,
) -> RollupResult:
    """Rollup one UTC day of flat PTU cost across all PTU-configured model deployments.

    Defaults to yesterday UTC. It upserts the current charges first, then deletes the
    day's sentinel rows it scanned and did not refresh, so an invalidated or
    now-out-of-window deployment leaves no stale charge. A deployment it cannot see is
    left alone, since its charge records capacity that was reserved and this run has no
    grounds to retract it.

    The prune predicate is ``updated_at < run_started`` rather than "not in the charge
    set I computed", which matters under concurrency: whether a row is garbage becomes a
    property of the row instead of one run's in-memory config snapshot, so a run can
    never delete a row a concurrent run just wrote. It is bounded to the deployments this
    run looked at, so a row it cannot account for is out of reach either way. It is still
    skipped when any charge failed to write, since a row whose replacement never landed
    would look unrefreshed.
    """
    day: Final = target_date or (datetime.now(timezone.utc).date() - timedelta(days=1))

    if prisma_client is None:
        verbose_proxy_logger.warning("PTU rollup: prisma_client is None, skipping")
        return RollupResult(day=day, models_processed=0, rows_written=0)

    date_str: Final = day.isoformat()
    run_started: Final = datetime.now(timezone.utc)

    loaded: Final = await _load_ptu_models(prisma_client, router=router)
    ptu_models: Final = loaded.models
    charges: Final = _aggregate_charges(ptu_models, day)

    rows_written: Final = await _write_deployment_days(prisma_client, _deployment_days(charges, date_str))
    rows_failed: Final = len(charges) - rows_written

    if not may_prune:
        verbose_proxy_logger.info(
            "PTU rollup for %s: ran without the cross-pod lock, skipping the prune so a "
            "concurrent pod's charges cannot be swept by this run's cutoff",
            date_str,
        )
    elif rows_failed:
        # A charge that never landed leaves its row looking unrefreshed, so the prune
        # would delete the very row the failed write was meant to replace
        verbose_proxy_logger.warning(
            "PTU rollup: %d charge(s) failed for %s, skipping the prune so a row whose "
            "replacement did not land is not deleted; rerun that date to reconcile",
            rows_failed,
            date_str,
        )
    else:
        await _prune_unrefreshed_sentinel_rows(
            prisma_client,
            date_str=date_str,
            run_started=run_started,
            scanned_ids=loaded.scanned_ids,
        )

    models_processed: Final = len(frozenset(model.model_id for model in ptu_models))
    verbose_proxy_logger.info(
        "PTU rollup for %s: %d PTU models processed, %d rows written, %d rows failed",
        date_str,
        models_processed,
        rows_written,
        rows_failed,
    )
    return RollupResult(
        day=day,
        models_processed=models_processed,
        rows_written=rows_written,
        rows_failed=rows_failed,
        lapsed=_lapsed_models(ptu_models, run_started),
    )


def _slack_safe(model_name: str) -> str:
    """``model_name`` with the characters Slack reads as markup escaped.

    A model name is operator-supplied and this alert is delivered to an operator channel, so an
    unescaped name could post a channel-wide mention or a disguised link.
    """
    return model_name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _lapsed_models(ptu_models: tuple[PTUModel, ...], now: datetime) -> tuple[str, ...]:
    """PTU deployments whose window has closed, newest bound first.

    The provider bills reserved capacity until the deployment is deleted, so a closed window
    stops this attribution without stopping the charge. The deployment is left alone: the
    window is what the operator asked to be attributed, and per-token pricing would invent a
    charge the provider does not make for reserved capacity.
    """
    return tuple(
        dict.fromkeys(
            _slack_safe(model.model_name)
            for model in sorted(
                (m for m in ptu_models if m.effective_to is not None and m.effective_to <= now),
                key=lambda m: m.effective_to or now,
                reverse=True,
            )
        )
    )


def _backfill_window(ptu_models: tuple[PTUModel, ...], end: date) -> tuple[date, ...]:
    """The UTC days the catch-up pass considers, oldest first, through ``end`` inclusive.

    Starts at the earliest declared ``ptu_effective_from``, floored at
    ``PTU_ROLLUP_MAX_BACKFILL_DAYS`` before ``end``. A start is required alongside the
    count and rate, so a deployment without one is not priced rather than being given the
    floor, which would bill it for the whole cap window. Empty when there is no PTU
    config, or when every declared window opens after ``end``.
    """
    floor: Final = end - timedelta(days=PTU_ROLLUP_MAX_BACKFILL_DAYS)
    starts: Final = tuple(model.effective_from.date() for model in ptu_models if model.effective_from)
    if not starts:
        return ()
    start: Final = max(min(starts), floor)
    return tuple(start + timedelta(days=offset) for offset in range((end - start).days + 1))


def _days_not_pruned(days: tuple[date, ...], pruned_before: str | None) -> tuple[date, ...]:
    """``days`` from ``pruned_before`` on, the day before which ``maximum_daily_spend_retention_period``
    deleted the daily rows: a day with no sentinel row there may have been priced and pruned, and pricing
    it again would restate it under today's config every night."""
    if pruned_before is None:
        return days
    kept_from: Final = date.fromisoformat(pruned_before)
    return tuple(day for day in days if day >= kept_from)


def _unpriced_deployment_days(
    ptu_models: tuple[PTUModel, ...], days: tuple[date, ...], priced: frozenset[tuple[str, str]]
) -> Iterator[_DeploymentDay]:
    for day in days:
        for deployment_day in _deployment_days(_aggregate_charges(ptu_models, day), day.isoformat()):
            if (deployment_day.model_id, deployment_day.date_str) not in priced:
                yield deployment_day


async def _existing_sentinel_keys(
    prisma_client: "PrismaClient",
    *,
    start: date,
    end: date,
) -> frozenset[tuple[str, str]]:
    """``(deployment id, date)`` of every PTU sentinel row within ``[start, end]``.

    The row's ``model`` column holds the deployment id, so this is an exact identity and
    survives a rename. The team is left out on purpose: shares reassigned after a day was
    billed must not bill that day again to the team that holds the share now.
    """
    date_range: Final = {"gte": start.isoformat(), "lte": end.isoformat()}
    rows: Final = await _daily_team_spend_table(prisma_client).find_many(
        where={"api_key": PTU_SENTINEL_API_KEY, "date": date_range}
    )
    return frozenset(
        (
            str(getattr(row, "model", "") or ""),
            str(getattr(row, "date", "") or ""),
        )
        for row in rows
    )


async def run_ptu_flat_cost_backfill(
    prisma_client: "PrismaClient",
    today: date | None = None,
    router: "Router | None" = None,
) -> BackfillResult:
    """Price the elapsed days of every PTU window that carry no sentinel row yet.

    Writes only the charges that are missing and never rewrites or deletes an existing
    row, so a day already priced keeps the amount it was billed, whatever the config says
    now. A day counts as priced when a sentinel row exists for that deployment id, for any
    team, so neither renaming a deployment nor moving its shares to another team re-prices
    its history or files a second charge beside the rows already there. That is sound
    because a deployment day's team rows are written in one transaction. Zero-cost days
    write nothing, which leaves a day outside a window reconsidered on each run rather
    than recorded as done.

    It deletes nothing. Removing a deployment stops it accruing new charges and leaves the
    days it was billed for standing, since those days were incurred.
    """
    end: Final = (today or datetime.now(timezone.utc).date()) - timedelta(days=1)

    if not prisma_client:
        verbose_proxy_logger.warning("PTU backfill: prisma_client is None, skipping")
        return BackfillResult(start=end, end=end, days_scanned=0, rows_written=0)

    ptu_models: Final = (await _load_ptu_models(prisma_client, router=router)).models
    window: Final = _backfill_window(ptu_models, end)

    if not window:
        return BackfillResult(start=end, end=end, days_scanned=0, rows_written=0)

    # The cleanup records the pruned-before day before it deletes a row, so reading that day after the sentinel
    # rows sees the day of every delete this lookup could have seen.
    priced: Final = await _existing_sentinel_keys(prisma_client, start=window[0], end=window[-1])
    days: Final = _days_not_pruned(window, await daily_spend_rollups_pruned_before(prisma_client))

    if not days:
        return BackfillResult(start=end, end=end, days_scanned=0, rows_written=0)

    missing: Final = tuple(_unpriced_deployment_days(ptu_models, days, priced))
    if not missing:
        return BackfillResult(start=days[0], end=days[-1], days_scanned=len(days), rows_written=0)

    charge_count: Final = sum(len(deployment_day.charges) for deployment_day in missing)
    rows_written: Final = await _write_deployment_days(prisma_client, missing)
    verbose_proxy_logger.info(
        "PTU backfill for %s to %s: %d unpriced charge(s) found, %d written, %d failed",
        days[0].isoformat(),
        days[-1].isoformat(),
        charge_count,
        rows_written,
        charge_count - rows_written,
    )
    return BackfillResult(
        start=days[0],
        end=days[-1],
        days_scanned=len(days),
        rows_written=rows_written,
        rows_failed=charge_count - rows_written,
    )


async def run_scheduled_ptu_rollup(
    prisma_client: "PrismaClient",
    pod_lock_manager: "PodLockManager | None" = None,
    target_date: date | None = None,
    alert: Callable[[str], Awaitable[None]] | None = None,
    router: "Router | None" = None,
    *,
    clock: Callable[[], datetime] = get_utc_datetime,
) -> RollupResult | None:
    """Run the daily rollup under a cross-pod lock so only one proxy reconciles a day.

    Every proxy process schedules this cron, and the read-charge-prune sequence is not
    atomic: two pods reading different config snapshots can have the loser's prune delete
    a row the winner just wrote. Returns None when another pod holds the lock, since that
    pod is doing the work. A deployment without a Redis-backed lock manager runs
    unguarded, as ``SpendLogCleanup`` does, and so does a run that cannot reach Redis at
    all: the lock exists to avoid duplicate work, so no lock problem may cost a day.

    The lease is a fixed TTL with no renewal, so a long scan can outlive it. That costs
    duplicate work rather than correctness: the upserts are idempotent on the sentinel
    key and the prune reads only the row's own timestamp, so a second pod arriving
    mid-run cannot corrupt the day.

    Returns None without touching the database when PTU cost attribution is off. Proxy
    startup already skips scheduling the cron, so this guards the function itself rather
    than its one caller, and a deployment that never opted in accrues nothing whatever
    reaches it.
    """
    if not is_ptu_cost_attribution_enabled():
        return None

    today: Final = clock().date()

    if pod_lock_manager is None or pod_lock_manager.redis_cache is None:
        return await _run_and_alert(
            prisma_client, target_date=target_date, today=today, alert=alert, may_prune=False, router=router
        )

    if not await pod_lock_manager.acquire_lock(cronjob_id=PTU_ROLLUP_JOB_ID, ttl=PTU_ROLLUP_LOCK_TTL_SECONDS):
        if await _lock_is_held(pod_lock_manager):
            verbose_proxy_logger.info("PTU rollup: another pod holds the rollup lock, skipping this run")
            return None
        # acquire_lock reports contention and a Redis outage the same way, so an
        # unreachable Redis would otherwise skip the day on every pod at once. The
        # reconcile is safe to run concurrently, so losing the lock costs duplicate
        # work; losing the day costs a team's charges
        verbose_proxy_logger.warning(
            "PTU rollup: could not take the rollup lock and no other pod holds it, "
            "running unguarded rather than skipping the day"
        )
        return await _run_and_alert(
            prisma_client, target_date=target_date, today=today, alert=alert, may_prune=False, router=router
        )

    try:
        return await _run_and_alert(
            prisma_client, target_date=target_date, today=today, alert=alert, may_prune=True, router=router
        )
    finally:
        await pod_lock_manager.release_lock(cronjob_id=PTU_ROLLUP_JOB_ID)


@with_service_target(POD_LOCK_TARGET)
async def _lock_is_held(pod_lock_manager: "PodLockManager") -> bool:
    """True only when the rollup lock is readable and someone is holding it.

    A Redis that cannot be read is reported as "not held" so the caller runs the day
    rather than skipping it; the cost of being wrong here is a duplicate reconcile.
    """
    try:
        lock_key: Final = pod_lock_manager.get_redis_lock_key(PTU_ROLLUP_JOB_ID)
        return bool(await pod_lock_manager.redis_cache.async_get_cache(lock_key))
    except Exception as exc:  # noqa: BLE001  # an unreadable lock must not skip the day
        verbose_proxy_logger.warning("PTU rollup: could not read the rollup lock: %s", exc)
        return False


async def _run_and_alert(
    prisma_client: "PrismaClient",
    *,
    target_date: date | None,
    today: date,
    alert: "Callable[[str], Awaitable[None]] | None",
    may_prune: bool = True,
    router: "Router | None" = None,
) -> RollupResult:
    """Reconcile the day, catch up any days left unpriced, and alert on charges that did not land.

    A charge that exhausts its retries leaves that team showing no PTU cost for the date,
    and the scheduled job moves on to the next day rather than replaying it. That is a
    silent underbill unless someone is reading proxy logs, so it is escalated to whatever
    alerting the deployment has configured.

    The catch-up pass runs only on the scheduled shape, where ``target_date`` is None. An
    explicit date means reconcile exactly that day, so it stays a single-day operation.
    Its failure is contained: the day's own result is returned either way.
    """
    rollup_date: Final = target_date or today - timedelta(days=1)
    result: Final = await run_ptu_flat_cost_rollup(
        prisma_client, target_date=rollup_date, may_prune=may_prune, router=router
    )
    if result.rows_failed:
        await _deliver_alert(
            alert,
            f"PTU flat-cost rollup for {result.day.isoformat()}: {result.rows_failed} of "
            f"{result.rows_written + result.rows_failed} team charges failed to write. Those teams show no PTU "
            f"cost for that date until the rollup is rerun for it.",
        )
    if result.lapsed:
        await _deliver_alert(
            alert,
            f"PTU flat-cost attribution has stopped for {len(result.lapsed)} deployment(s) whose effective "
            f"window has closed: {', '.join(result.lapsed[:PTU_LAPSED_ALERT_LIMIT])}. Reserved capacity is billed "
            "until the deployment is deleted, so a deployment still serving traffic is still being charged for "
            "by the provider with nothing attributing it here. Extend the window, or retire the deployment.",
        )
    if target_date is None:
        await _backfill_and_alert(prisma_client, today=today, alert=alert, router=router)
    return result


async def _backfill_and_alert(
    prisma_client: "PrismaClient",
    *,
    today: date,
    alert: "Callable[[str], Awaitable[None]] | None",
    router: "Router | None" = None,
) -> None:
    """Catch up unpriced PTU days, alerting on charges that did not land.

    Never raises: the day's own rollup has already run and its result must reach the
    caller whatever the catch-up pass does.
    """
    try:
        backfill: Final = await run_ptu_flat_cost_backfill(prisma_client, today=today, router=router)
    except Exception as exc:  # noqa: BLE001  # the catch-up pass must not fail the day's rollup
        verbose_proxy_logger.error("PTU backfill: catch-up pass failed, the day's rollup still stands: %s", exc)
        return
    if backfill.rows_failed:
        await _deliver_alert(
            alert,
            f"PTU flat-cost backfill for {backfill.start.isoformat()} to {backfill.end.isoformat()}: "
            f"{backfill.rows_failed} of {backfill.rows_written + backfill.rows_failed} previously unpriced charges "
            f"failed to write. Those days stay unpriced until a later run picks them up.",
        )


async def _deliver_alert(alert: "Callable[[str], Awaitable[None]] | None", message: str) -> None:
    """Send an operator alert when one is configured, swallowing a broken channel."""
    if alert is None:
        return
    try:
        await alert(message)
    except Exception as exc:  # noqa: BLE001  # a broken alert channel must not fail the rollup
        verbose_proxy_logger.error("PTU rollup: could not deliver the failed-charge alert: %s", exc)


def _prune_filter(*, date_str: str, cutoff: datetime, chunk: "tuple[str, ...]") -> "Mapping[str, object]":
    """One delete statement's predicate, bounded to the deployments in ``chunk``.

    Returns a plain dict because the query builder serialises the mapping it is handed and
    rejects a read-only view of one.
    """
    return {
        "date": date_str,
        "api_key": PTU_SENTINEL_API_KEY,
        "updated_at": {"lt": cutoff},
        "model": {"in": chunk},
    }


async def _prune_unrefreshed_sentinel_rows(
    prisma_client: "PrismaClient",
    *,
    date_str: str,
    run_started: datetime,
    scanned_ids: frozenset[str],
) -> None:
    """Delete the day's PTU sentinel rows this run looked at and did not refresh.

    Two conditions, and a row survives unless it meets both. It must be stale: every
    charge the run wrote bumps ``updated_at`` past ``run_started``, so anything left below
    that mark is a (team, model) the current config no longer prices. The mark is pulled
    back by ``PTU_PRUNE_SKEW_GRACE_SECONDS`` because the two timestamps come from
    different hosts, and the grace separates a row that is hours old from one written
    seconds ago without waiting on clocks agreeing.

    It must also be a deployment this run could see. A charge already written is a record
    of capacity that was reserved, so the only rows a run may retract are the ones it can
    reassess: a deployment it scanned and then declined to charge, because the window
    closed or the PTU config was removed. A row whose deployment is absent from every
    source the run reads is not evidence that the reservation never happened, only that
    this host cannot account for it. A deployment the router refused to register is in that
    same bucket as one that was removed, because neither reaches the scan.

    The ids go out in chunks, because each is one bind variable and the server rejects a
    statement carrying more than 32767 of them, which a proxy holding that many
    deployments would otherwise hit every night with no handler above here.
    """
    cutoff: Final = run_started - timedelta(seconds=PTU_PRUNE_SKEW_GRACE_SECONDS)
    ordered: Final = tuple(sorted(scanned_ids))
    chunks: Final = tuple(
        ordered[start : start + _PRUNE_ID_CHUNK_SIZE] for start in range(0, len(ordered), _PRUNE_ID_CHUNK_SIZE)
    )
    filters: Final = tuple(_prune_filter(date_str=date_str, cutoff=cutoff, chunk=chunk) for chunk in chunks)
    deletions: Final = tuple(
        [await _daily_team_spend_table(prisma_client).delete_many(where=where) for where in filters]
    )
    deleted: Final = sum(deletions)
    if deleted:
        verbose_proxy_logger.info(
            "PTU rollup for %s: pruned %s stale sentinel row(s) of %s deployment(s) considered",
            date_str,
            deleted,
            len(ordered),
        )


__all__ = (
    "PTU_ROLLUP_JOB_ID",
    "PTU_SENTINEL_API_KEY",
    "BackfillResult",
    "PTUModel",
    "RollupResult",
    "run_ptu_flat_cost_backfill",
    "run_ptu_flat_cost_rollup",
    "run_scheduled_ptu_rollup",
)
