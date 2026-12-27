import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import date, timedelta
from itertools import chain
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.models.alert import METRIC_ALERT_TYPES
from litellm.models.performance_alert import (
    BASELINE_DAYS,
    DEFAULT_THRESHOLDS,
    FREE_ALERT_LIMIT,
    AlertMonitoring,
    Claim,
    PerformanceAlertThresholds,
    PerformanceScope,
    ResourceUnreadableError,
    ResourceWindow,
    SweepOwnershipLostError,
    SweepState,
    advance,
    detect,
)
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions
from litellm.repositories.alert_repository import record_alerts
from litellm.repositories.config_repository import ConfigRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

KEY_DATE_INDEX: Final = "LiteLLM_DailyUserSpend_api_key_date_idx"


class _MonitoringRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool
    alerts_used: int | None


class _StateRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: date | None
    scope: PerformanceScope | None
    cursor: str
    wrapped: bool
    checked: int
    skipped: int
    completed: bool
    start_scope: PerformanceScope | None
    start_after: str


class _IdRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    resource_id: str


_STATE_ROWS: Final = TypeAdapter(tuple[_StateRow, ...])
_WINDOWS: Final = TypeAdapter(tuple[ResourceWindow, ...])
_ID_ROWS: Final = TypeAdapter(tuple[_IdRow, ...])


class PerformanceAlertRepository:
    def __init__(
        self,
        prisma_client: "PrismaClient",
        *,
        enterprise: bool = False,
        configured: bool = True,
        prompt_cache_configured: bool = False,
    ) -> None:
        self._database: Final = prisma_client
        self._enterprise: Final = enterprise
        self._configured: Final = configured
        self._prompt_cache_configured: Final = prompt_cache_configured
        self._config: Final = ConfigRepository(prisma_client, use_writer=True)

    async def _monitoring(self, transaction: transactions.QueryTransaction, *, lock: bool = False) -> AlertMonitoring:
        state: Final = database_rows.PerformanceAlertStateRowsRepository(transaction)
        rows: Final = await state.monitor_lock() if lock else await state.monitor()
        if not rows:
            await database_rows.PerformanceAlertStateRowsRepository(transaction).start_monitoring()
            return await self._monitoring(transaction, lock=lock)
        row: Final = _MonitoringRow.model_validate(rows[0])
        if row.alerts_used is None:
            await database_rows.PerformanceAlertStateRowsRepository(transaction).initialize_alert_usage(
                FREE_ALERT_LIMIT, list(METRIC_ALERT_TYPES)
            )
            return await self._monitoring(transaction, lock=lock)
        return AlertMonitoring(
            enabled=self._configured and row.enabled,
            alerts_used=row.alerts_used,
            alert_limit=None if self._enterprise else FREE_ALERT_LIMIT,
            disabled_by_config=not self._configured,
        )

    async def monitoring(self) -> AlertMonitoring:
        async with self._transaction() as transaction:
            monitoring: Final = await self._monitoring(transaction)
        prompt_cache: Final = await self._config.prompt_cache_alerts_enabled()
        return monitoring.model_copy(
            update={
                "model_deprecations_enabled": await self._config.model_deprecations_enabled(),
                "prompt_cache_alerts_enabled": self._prompt_cache_configured if prompt_cache is None else prompt_cache,
                "thresholds": await self._thresholds(),
            }
        )

    async def _thresholds(self) -> PerformanceAlertThresholds:
        if not self._enterprise:
            return DEFAULT_THRESHOLDS
        saved: Final = await self._config.get_param("performance_alert_thresholds")
        return DEFAULT_THRESHOLDS if saved is None else PerformanceAlertThresholds.model_validate(saved.param_value)

    async def set_thresholds(self, thresholds: PerformanceAlertThresholds) -> AlertMonitoring:
        if not self._enterprise:
            raise PermissionError("Custom alert thresholds require Enterprise")
        await self._config.set_param("performance_alert_thresholds", thresholds.model_dump(mode="json"))
        return await self.monitoring()

    async def set_model_deprecations_enabled(self, enabled: bool) -> AlertMonitoring:
        await self._config.set_model_deprecations_enabled(enabled)
        return await self.monitoring()

    async def set_prompt_cache_alerts_enabled(self, enabled: bool) -> AlertMonitoring:
        await self._config.set_prompt_cache_alerts_enabled(enabled)
        return await self.monitoring()

    async def set_enabled(self, enabled: bool) -> AlertMonitoring:
        async with transactions.transaction(
            self._database, timeout_ms=10_000, statement_timeout_ms=6000, lock_timeout_ms=5000
        ) as transaction:
            await self._monitoring(transaction, lock=True)
            await database_rows.PerformanceAlertStateRowsRepository(transaction).set_monitoring(enabled)
        return await self.monitoring()

    @asynccontextmanager
    async def _transaction(self) -> AsyncGenerator[transactions.QueryTransaction]:
        async with transactions.transaction(
            self._database, statement_timeout_ms=2000, lock_timeout_ms=100
        ) as transaction:
            await database_rows.PerformanceAlertStateRowsRepository(transaction).limit_scan_resources()
            yield transaction

    async def claim(self, interval: timedelta) -> Claim | None:
        """Take this deployment's next run, at most one per `interval` across every worker and pod. A worker whose
        timer fires up to 30 seconds early still takes it, so the claim's own delay never pushes a run back a whole
        interval."""
        owner: Final = uuid.uuid4().hex
        try:
            async with self._transaction() as transaction:
                if not (await self._monitoring(transaction)).active:
                    return None
                rows: Final = _STATE_ROWS.validate_python(
                    await database_rows.PerformanceAlertStateRowsRepository(transaction).claim_sweep(
                        owner, f"{int(interval.total_seconds())} seconds"
                    )
                )
        except transactions.QueryFailure as exc:
            if PrismaDBExceptionHandler.is_lock_timeout_error(exc):
                return None
            raise
        if not rows:
            return None
        row: Final = rows[0]
        if row.day is None or row.scope is None:
            return Claim(owner, None)
        return Claim(owner, SweepState.model_validate(row.model_dump()))

    async def key_index_ready(self) -> bool:
        async with self._transaction() as transaction:
            return bool(
                await database_rows.PerformanceAlertStateRowsRepository(transaction).index_ready(f'"{KEY_DATE_INDEX}"')
            )

    async def evaluate_page(self, owner: str, state: SweepState, limit: int) -> SweepState | None:
        """Evaluate the next `limit` resources and save their alerts together with the new position."""
        try:
            return await self._evaluate_page(owner, state, limit)
        except ValidationError as exc:
            raise ResourceUnreadableError() from exc
        except transactions.QueryFailure as exc:
            if PrismaDBExceptionHandler.is_statement_timeout_error(exc):
                raise ResourceUnreadableError() from exc
            raise

    async def _evaluate_page(self, owner: str, state: SweepState, limit: int) -> SweepState | None:
        thresholds: Final = await self._thresholds()
        async with self._transaction() as transaction:
            monitoring: Final = await self._monitoring(transaction, lock=True)
            if not monitoring.active:
                return None
            windows: Final = _WINDOWS.validate_python(await self._read_page(transaction, state, limit, skip=False))
            saved: Final = await record_alerts(
                transaction,
                tuple(chain.from_iterable(detect(state.scope, window, state.day, thresholds) for window in windows)),
                None if self._enterprise else FREE_ALERT_LIMIT - monitoring.alerts_used,
            )
            if saved:
                await database_rows.PerformanceAlertStateRowsRepository(transaction).count_new_alerts(
                    FREE_ALERT_LIMIT, saved
                )
            if not self._enterprise and monitoring.alerts_used + saved >= FREE_ALERT_LIMIT:
                await self._save(transaction, owner, state)
                return None
            advanced: Final = advance(state, tuple(window.resource_id for window in windows), limit)
            await self._save(transaction, owner, advanced)
            return advanced

    async def skip_next(self, owner: str, state: SweepState) -> SweepState | None:
        """Step over the next resource without evaluating it, for one that cannot be read within the limits."""
        async with self._transaction() as transaction:
            if not (await self._monitoring(transaction, lock=True)).active:
                return None
            rows: Final = (
                (_IdRow(resource_id="gateway"),)
                if state.scope == "gateway"
                else _ID_ROWS.validate_python(await self._read_page(transaction, state, 1, skip=True))
            )
            advanced: Final = advance(state, tuple(row.resource_id for row in rows), 1, skipped=len(rows))
            await self._save(transaction, owner, advanced)
            return advanced

    @staticmethod
    async def _read_page(
        transaction: transactions.QueryTransaction, state: SweepState, limit: int, *, skip: bool
    ) -> Sequence[Mapping[str, object]]:
        reader: Final = database_rows.PerformanceAlertStateRowsRepository(transaction)
        window: Final = (state.day.isoformat(), (state.day - timedelta(days=BASELINE_DAYS)).isoformat(), limit)
        if state.scope == "gateway":
            return await reader.gateway_page(*window)
        pages: Final = {
            "key": reader.key_next if skip else reader.key_page,
            "model": reader.model_next if skip else reader.model_page,
            "team": reader.team_next if skip else reader.team_page,
            "user": reader.user_next if skip else reader.user_page,
        }
        return await pages[state.scope](*window, state.cursor, state.start if state.wrapped else None)

    @staticmethod
    async def _save(transaction: transactions.QueryTransaction, owner: str, state: SweepState) -> None:
        updated: Final = await database_rows.PerformanceAlertStateRowsRepository(transaction).advance_sweep(
            owner,
            state.day.isoformat(),
            state.scope,
            state.cursor,
            state.wrapped,
            state.checked,
            state.skipped,
            state.completed,
            state.start_scope,
            state.start_after,
        )
        if updated != 1:
            raise SweepOwnershipLostError()
