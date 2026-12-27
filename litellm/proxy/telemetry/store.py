import json
import secrets
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Final, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.proxy.telemetry.settings import TelemetryDestination
from litellm.repositories import rows as database_rows
from litellm.telemetry.consent import ConsentError, TelemetryConsent, parse_consent
from litellm.telemetry.report import Report, report_to_json
from litellm.telemetry.sink import ExportOutcome

INSTANCE_ID_PARAM: Final = "telemetry_instance_id"
HASH_SECRET_PARAM: Final = "telemetry_deployment_hash_secret"
SETTINGS_PARAM: Final = "telemetry_settings"


class Database(Protocol):
    def query_raw(self, query: LiteralString, *args: object) -> Awaitable[object]: ...
    def execute_raw(self, query: LiteralString, *args: object) -> Awaitable[int]: ...


class _ValueRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: str


class StoredReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    window_start: float
    window_end: float
    report: JsonValue


class _StoredGroups(BaseModel):
    model_config = ConfigDict(frozen=True)

    groups: tuple[str, ...]
    destination: TelemetryDestination | None = None


@dataclass(frozen=True, slots=True)
class StoredSettings:
    consent: TelemetryConsent | ConsentError
    destination: TelemetryDestination | None


class _SettingsRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    param_value: _StoredGroups


_SETTINGS_ROWS: Final = TypeAdapter(tuple[_SettingsRow, ...])
_VALUE_ROWS: Final = TypeAdapter(tuple[_ValueRow, ...])
_REPORT_ROWS: Final = TypeAdapter(tuple[StoredReport, ...])


class TelemetryStore:
    """The proxy DB side of telemetry: the install's stable instance id, deployment hash secret and report table"""

    def __init__(self, db: Database, retention_days: int) -> None:
        self._db: Final = db
        self._retention_days: Final = retention_days

    async def instance_id(self) -> str:
        return await self._persisted(INSTANCE_ID_PARAM, uuid.uuid4().hex)

    async def deployment_hash_secret(self) -> bytes:
        return (await self._persisted(HASH_SECRET_PARAM, secrets.token_hex(32))).encode()

    async def _persisted(self, param: str, candidate: str) -> str:
        await database_rows.ConfigRowsRepository(self._db).insert_instance_setting(param, candidate)
        rows: Final = _VALUE_ROWS.validate_python(
            await database_rows.ConfigRowsRepository(self._db).instance_setting(param)
        )
        return rows[0].value

    async def settings(self) -> StoredSettings | None:
        rows: Final = _SETTINGS_ROWS.validate_python(
            await database_rows.ConfigRowsRepository(self._db).telemetry_settings(SETTINGS_PARAM)
        )
        if not rows:
            return None
        stored: Final = rows[0].param_value
        return StoredSettings(consent=parse_consent(stored.groups), destination=stored.destination)

    async def save_settings(self, consent: TelemetryConsent, destination: TelemetryDestination | None) -> None:
        await database_rows.ConfigRowsRepository(self._db).save_telemetry_settings(
            SETTINGS_PARAM,
            json.dumps(
                {
                    "groups": sorted(group.value for group in consent.groups),
                    "destination": destination.value if destination is not None else None,
                }
            ),
        )

    async def save(self, report_id: str, report: Report) -> None:
        await database_rows.TelemetryReportRowsRepository(self._db).save_report(
            report_id, report.window_start, report.window_end, json.dumps(report_to_json(report))
        )

    async def prune(self) -> None:
        await database_rows.TelemetryReportRowsRepository(self._db).prune_reports(self._retention_days)

    async def reports_after(self, window_end: float, report_id: str, limit: int) -> tuple[StoredReport, ...]:
        return _REPORT_ROWS.validate_python(
            await database_rows.TelemetryReportRowsRepository(self._db).reports_after(window_end, report_id, limit)
        )


def store_read_errors() -> tuple[type[Exception], ...]:
    from prisma.errors import PrismaError
    from pydantic import ValidationError

    return (PrismaError, OSError, httpx.HTTPError, ValidationError)


class LocalTableExporter:
    """``Exporter`` that keeps reports in the proxy DB for manual export instead of sending them"""

    def __init__(self, store: TelemetryStore) -> None:
        self._store: Final = store
        self._retrying: tuple[float, str] | None = None

    def _report_id(self, report: Report) -> str:
        retrying: Final = self._retrying
        return retrying[1] if retrying is not None and retrying[0] == report.window_start else uuid.uuid4().hex

    async def export(self, report: Report) -> ExportOutcome:
        if not (report.requests or report.attempts or report.ui_events or report.dropped_records):
            return ExportOutcome.SENT
        report_id: Final = self._report_id(report)
        try:
            await self._store.save(report_id, report)
        except store_read_errors() as e:
            verbose_proxy_logger.debug("telemetry: could not store the report locally: %s", e)
            self._retrying = (report.window_start, report_id)
            return ExportOutcome.RETRY
        self._retrying = None
        try:
            await self._store.prune()
        except store_read_errors() as e:
            verbose_proxy_logger.debug("telemetry: could not prune old local reports: %s", e)
        return ExportOutcome.SENT
