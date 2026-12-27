import hashlib
import json
from collections.abc import Sequence
from datetime import date as Date
from datetime import timedelta
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.models.alert import (
    METRIC_ALERT_TYPES,
    SUMMARY_ALERT_TYPES,
    Alert,
    AlertBulkUpdate,
    AlertDetection,
    AlertFilter,
    AlertHistoryPoint,
    AlertPage,
    AlertRecipient,
    AlertStatus,
    AlertSummary,
    AlertSummaryGroup,
    AlertView,
)
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions
from litellm.repositories.prisma_protocols import PrismaRecord

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


class _HistoryRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    resource_name: str | None
    date: Date | None
    spend: float
    requests: int
    failed: int
    response_ms: int
    timed: int

    def point(self, kind: str) -> AlertHistoryPoint | None:
        if self.date is None or (kind == "latency" and not self.timed) or (kind == "reliability" and not self.requests):
            return None
        value: Final = {
            "spend": self.spend,
            "traffic": float(self.requests),
            "latency": self.response_ms / self.timed if self.timed else 0,
            "reliability": min(1.0, self.failed / self.requests) if self.requests else 0,
        }[kind]
        return AlertHistoryPoint(date=self.date, value=value)


_HISTORY_ROWS: Final = TypeAdapter(tuple[_HistoryRow, ...])
_SUMMARIES: Final = TypeAdapter(tuple[AlertSummary, ...])
_RECIPIENTS: Final = TypeAdapter(tuple[AlertRecipient, ...])


class _LatestAlert(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int


_LATEST_ALERT: Final = TypeAdapter(tuple[_LatestAlert, ...])


def _detection_key(detection: AlertDetection) -> str:
    return hashlib.sha256(json.dumps(detection.identity()).encode()).hexdigest()


async def record_alerts(
    transaction: transactions.QueryTransaction, detections: Sequence[AlertDetection], limit: int | None = None
) -> int:
    if not detections:
        return 0
    return await database_rows.AlertRowsRepository(transaction).record_detections(
        json.dumps(
            tuple(
                {**detection.model_dump(mode="json"), "detection_key": _detection_key(detection)}
                for detection in detections
            )
        ),
        limit,
    )


def _alert(row: PrismaRecord) -> Alert:
    values: Final = row.dict()
    return Alert.model_validate(
        {**{key: value for key, value in values.items() if key != "detection_key"}, "id": str(values["id"])}
    )


class AlertRepository:
    def __init__(self, prisma_client: "PrismaClient") -> None:
        self._prisma_client: Final = prisma_client

    async def latest_id(self) -> int:
        async with transactions.transaction(
            self._prisma_client, timeout_ms=5000, statement_timeout_ms=2000
        ) as transaction:
            rows: Final = _LATEST_ALERT.validate_python(
                await database_rows.AlertRowsRepository(transaction).latest_alert_id()
            )
        return rows[0].id

    async def recipients(self, after: str) -> tuple[AlertRecipient, ...]:
        async with transactions.transaction(
            self._prisma_client, timeout_ms=5000, statement_timeout_ms=2000
        ) as transaction:
            rows: Final = await database_rows.AlertRowsRepository(transaction).alert_recipients(after)
        return _RECIPIENTS.validate_python(rows)

    async def summaries(self, after: int, through: int, group: AlertSummaryGroup = "all") -> tuple[AlertSummary, ...]:
        async with transactions.transaction(
            self._prisma_client, timeout_ms=5000, statement_timeout_ms=2000
        ) as transaction:
            rows: Final = await database_rows.AlertRowsRepository(transaction).alert_summaries(
                after, through, list(SUMMARY_ALERT_TYPES[group])
            )
        return _SUMMARIES.validate_python(rows)

    async def record(self, detection: AlertDetection) -> Alert:
        key: Final = _detection_key(detection)
        values: Final = {
            **detection.model_dump(exclude={"evidence"}),
            "detection_key": key,
            "evidence": detection.evidence.model_dump(mode="json"),
        }
        try:
            row: Final = await database_rows.AlertRowsRepository(self._prisma_client).create_alert(values)
        except transactions.QueryFailure as error:
            if error.sqlstate != "23505":
                raise
            existing: Final = await database_rows.AlertRowsRepository(self._prisma_client).record_by_detection_key(
                key, use_writer=True
            )
            if existing is None:
                raise
            return _alert(existing)
        return _alert(row)

    async def list(
        self, status: AlertStatus, limit: int, cursor: int | None, alert_type: AlertFilter | None = None
    ) -> AlertPage:
        size: Final = max(1, min(limit, 100))
        categories: Final = (
            tuple(METRIC_ALERT_TYPES)
            if alert_type == "performance"
            else (alert_type,)
            if alert_type is not None
            else None
        )
        rows: Final = await database_rows.AlertRowsRepository(self._prisma_client).alert_page(
            status, cursor, categories, size + 1
        )
        data: Final = tuple(_alert(row) for row in rows[:size])
        return AlertPage(data=data, next_cursor=data[-1].id if len(rows) > size else None)

    async def get(self, alert_id: int) -> Alert | None:
        row: Final = await database_rows.AlertRowsRepository(self._prisma_client).record_by_id(
            alert_id, use_writer=True
        )
        return None if row is None else _alert(row)

    async def set_status(self, alert_id: int, status: AlertStatus, actor: str) -> Alert | None:
        row: Final = await database_rows.AlertRowsRepository(self._prisma_client).set_alert_status(
            alert_id, status, actor
        )
        return None if row is None else _alert(row)

    async def set_open_status(self, data: AlertBulkUpdate, actor: str) -> int:
        async with transactions.transaction(
            self._prisma_client, timeout_ms=10000, statement_timeout_ms=6000
        ) as transaction:
            return await database_rows.AlertRowsRepository(transaction).set_open_status(
                data.status, actor, data.type, list(METRIC_ALERT_TYPES)
            )

    async def enrich(self, alerts: tuple[Alert, ...]) -> tuple[AlertView, ...]:

        requested: Final = tuple(
            {
                "id": alert.id,
                "resource_id": alert.resource_id,
                "resource_type": alert.resource_type,
                "day": alert.window_start.date().isoformat(),
                "start": (alert.window_start.date() - timedelta(days=7)).isoformat(),
            }
            for alert in alerts
            if alert.type in METRIC_ALERT_TYPES
        )
        if not requested:
            return tuple(AlertView.model_validate(alert.model_dump()) for alert in alerts)

        try:
            async with transactions.transaction(
                self._prisma_client, timeout_ms=3000, statement_timeout_ms=2000
            ) as transaction:
                await database_rows.PerformanceAlertStateRowsRepository(transaction).limit_scan_resources()
                rows: Final = _HISTORY_ROWS.validate_python(
                    await database_rows.AlertRowsRepository(transaction).alert_history(json.dumps(requested))
                )
            return tuple(_view(alert, rows) for alert in alerts)
        except (transactions.QueryFailure, TimeoutError, ValueError) as error:
            verbose_proxy_logger.warning("Alert Usage history unavailable (%s)", type(error).__name__)
            return tuple(AlertView.model_validate(alert.model_dump()) for alert in alerts)


def _view(alert: Alert, rows: tuple[_HistoryRow, ...]) -> AlertView:
    history: Final = tuple(row for row in rows if row.id == alert.id)
    points: Final = tuple(point for row in history if (point := row.point(alert.type)) is not None)
    return AlertView.model_validate(
        {
            **alert.model_dump(),
            "resource_name": history[0].resource_name if history else None,
            "history": points,
        }
    )
