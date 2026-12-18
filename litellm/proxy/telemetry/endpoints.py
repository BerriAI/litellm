from collections.abc import Mapping
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.proxy.telemetry.oss_runtime import OssTelemetryRuntime
from litellm.proxy.telemetry.runtime import StoredChoice, TelemetryRuntime
from litellm.proxy.telemetry.settings import FLUSH_INTERVAL_SECONDS, TelemetryDestination
from litellm.proxy.telemetry.store import Database, StoredReport, TelemetryStore, store_read_errors
from litellm.telemetry.consent import OFF, REQUIRES, TelemetryConsent, parse_consent
from litellm.telemetry.records import TelemetryGroup, UIAction, UIEvent
from litellm.telemetry.report import report_to_json
from litellm.telemetry.sample import sample_report
from litellm.telemetry.sink import TelemetrySink

router: Final = APIRouter()


class TelemetryReportsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    reports: tuple[StoredReport, ...]
    next_after: float | None
    next_after_id: str | None


class UIEventAccepted(BaseModel):
    model_config = ConfigDict(frozen=True)

    accepted: Literal[True] = True


class UIEventBody(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    page: str = Field(max_length=48, pattern=r"^[a-z]+(-[a-z]+)*$")
    action: UIAction
    target: str | None = Field(default=None, max_length=48, pattern=r"^([a-z]+_)?tab=[a-z]+(-[a-z]+)*$")


def telemetry_store() -> TelemetryStore | None:
    from litellm.proxy.proxy_server import prisma_client, telemetry_runtime

    known: Final = telemetry_runtime.store
    if known is not None or prisma_client is None:
        return known
    return TelemetryStore(
        prisma_client.writer_db,  # pyright: ignore[reportArgumentType]  # PrismaWrapper forwards raw queries via __getattr__
        telemetry_runtime.settings.retention_days,
    )


def telemetry_sink() -> TelemetrySink | None:
    from litellm.proxy.proxy_server import telemetry_runtime

    return telemetry_runtime.sink


@router.post(
    "/telemetry/ui_events",
    openapi_extra=route_category(RouteCategory.PUBLIC),
    tags=["Telemetry"],
    response_model=UIEventAccepted,
    description="Count one Admin UI page view or tab click. Events are dropped unless Page navigation is on",
)
async def record_ui_event(
    body: UIEventBody,
    _user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    sink: Annotated[TelemetrySink | None, Depends(telemetry_sink)],
) -> UIEventAccepted:
    if sink is not None:
        sink.record_ui_event(UIEvent(page=body.page, action=body.action, target=body.target))
    return UIEventAccepted()


@router.get("/telemetry/reports", tags=["Telemetry"], response_model=TelemetryReportsResponse)
async def export_telemetry_reports(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    store: Annotated[TelemetryStore | None, Depends(telemetry_store)],
    after: Annotated[float, Query(description="window_end of the last report already exported")] = 0.0,
    after_id: Annotated[str, Query(description="id of the last report already exported")] = "",
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> TelemetryReportsResponse:
    """Stored telemetry reports, oldest first, for installs that keep telemetry local instead of sending it.
    Page with ``after=next_after&after_id=next_after_id`` until ``next_after`` is null. Another worker can commit a
    report just after a newer one is exported, so resume a later export a few windows before the last cursor and skip
    ids already seen"""
    if user_api_key_dict.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        raise HTTPException(status_code=403, detail="Only proxy admin roles can export telemetry reports")
    if store is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    reports: Final = await store.reports_after(after, after_id, limit)
    if len(reports) < limit:
        return TelemetryReportsResponse(reports=reports, next_after=None, next_after_id=None)
    return TelemetryReportsResponse(reports=reports, next_after=reports[-1].window_end, next_after_id=reports[-1].id)


_EVERYTHING: Final = TelemetryConsent(frozenset(TelemetryGroup))
_REPORT_JSON: Final = TypeAdapter(Mapping[str, JsonValue])


class TelemetryGroupInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    group: TelemetryGroup
    requires: TelemetryGroup | None
    enabled: bool


class TelemetrySettingsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    groups: tuple[TelemetryGroupInfo, ...]
    stored_groups: tuple[TelemetryGroup, ...] | None
    vetoed: bool
    set_by_environment: bool
    environment_variables: tuple[str, ...]
    editable: bool
    destination: TelemetryDestination | None
    stored_destination: TelemetryDestination | None
    destination_set_by_environment: bool
    available_destinations: tuple[TelemetryDestination, ...]
    flush_interval_seconds: float
    retention_days: int
    report: Mapping[str, JsonValue] | None
    report_is_sample: bool


class TelemetrySettingsUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    groups: tuple[str, ...]
    destination: TelemetryDestination | None = None


def telemetry_runtime_dependency() -> TelemetryRuntime:
    from litellm.proxy.proxy_server import telemetry_runtime

    return telemetry_runtime


def _available_destinations(runtime: TelemetryRuntime, has_database: bool) -> tuple[TelemetryDestination, ...]:
    return tuple(
        destination
        for destination, available in (
            (TelemetryDestination.LOCAL_TABLE, has_database),
            (TelemetryDestination.HTTP, runtime.settings.endpoint is not None),
        )
        if available
    )


_STORE_UNAVAILABLE: Final = "Could not reach the stored telemetry settings, try again"


async def _settings_response(
    runtime: TelemetryRuntime, stored: StoredChoice, has_database: bool, caller: UserAPIKeyAuth
) -> TelemetrySettingsResponse:
    policy: Final = runtime.policy
    effective: Final = policy.effective(stored.consent) if policy is not None else OFF
    last: Final = runtime.last_report
    preview: Final = (
        last
        if last is not None
        else await sample_report(
            effective if effective != OFF else _EVERYTHING, litellm_version=runtime.litellm_version
        )
    )
    return TelemetrySettingsResponse(
        groups=tuple(
            TelemetryGroupInfo(group=group, requires=REQUIRES[group], enabled=group in effective.groups)
            for group in TelemetryGroup
        ),
        stored_groups=(
            tuple(sorted(stored.consent.groups, key=tuple(TelemetryGroup).index))
            if stored.consent is not None
            else None
        ),
        vetoed=policy is None or policy.vetoed,
        set_by_environment=policy is None or policy.vetoed or policy.pinned is not None,
        environment_variables=policy.set_variables if policy is not None else (),
        editable=caller.user_role == LitellmUserRoles.PROXY_ADMIN
        and policy is not None
        and not policy.vetoed
        and policy.pinned is None
        and runtime.store is not None,
        destination=policy.effective_destination(stored.destination) if policy is not None else None,
        stored_destination=stored.destination,
        destination_set_by_environment=policy is not None and policy.destination is not None,
        available_destinations=_available_destinations(runtime, has_database),
        flush_interval_seconds=FLUSH_INTERVAL_SECONDS,
        retention_days=runtime.settings.retention_days,
        report=_REPORT_JSON.validate_python(report_to_json(preview)) if preview is not None else None,
        report_is_sample=last is None,
    )


async def _stored(runtime: TelemetryRuntime) -> StoredChoice:
    try:
        return await runtime.stored_choice()
    except store_read_errors() as e:
        verbose_proxy_logger.warning("telemetry: could not read the stored settings: %s", e)
        raise HTTPException(status_code=503, detail=_STORE_UNAVAILABLE) from e


@router.get("/telemetry/settings", tags=["Telemetry"], response_model=TelemetrySettingsResponse)
async def get_telemetry_settings(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    runtime: Annotated[TelemetryRuntime, Depends(telemetry_runtime_dependency)],
    store: Annotated[TelemetryStore | None, Depends(telemetry_store)],
) -> TelemetrySettingsResponse:
    """Which telemetry groups are on, whether env vars control them, where reports go and a last or sample report.
    Nothing is recorded until a destination is chosen by ``LITELLM_TELEMETRY_DESTINATION`` or a saved setting"""
    if user_api_key_dict.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        raise HTTPException(status_code=403, detail="Only proxy admin roles can view telemetry settings")
    return await _settings_response(runtime, await _stored(runtime), store is not None, user_api_key_dict)


@router.put("/telemetry/settings", tags=["Telemetry"], response_model=TelemetrySettingsResponse)
async def update_telemetry_settings(
    update: TelemetrySettingsUpdate,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    runtime: Annotated[TelemetryRuntime, Depends(telemetry_runtime_dependency)],
) -> TelemetrySettingsResponse:
    """Store the telemetry groups and destination for every worker, applied from the next report window"""
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only the proxy admin can change telemetry settings")
    policy: Final = runtime.policy
    if policy is None or policy.vetoed or policy.pinned is not None:
        raise HTTPException(status_code=409, detail="Telemetry is set by LITELLM_TELEMETRY_* environment variables")
    store: Final = runtime.store
    if store is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    consent: Final = parse_consent(update.groups)
    if not isinstance(consent, TelemetryConsent):
        raise HTTPException(status_code=400, detail=consent.message())
    if update.destination is not None and policy.destination is not None:
        raise HTTPException(status_code=409, detail="The destination is set by LITELLM_TELEMETRY_DESTINATION")
    if update.destination is TelemetryDestination.HTTP and runtime.settings.endpoint is None:
        raise HTTPException(status_code=400, detail="Set LITELLM_TELEMETRY_ENDPOINT to send reports over HTTP")
    try:
        await store.save_settings(consent, update.destination)
    except store_read_errors() as e:
        verbose_proxy_logger.warning("telemetry: could not save the settings: %s", e)
        raise HTTPException(status_code=503, detail=_STORE_UNAVAILABLE) from e
    verbose_proxy_logger.info(
        "telemetry: %s set groups to %s and destination to %s",
        user_api_key_dict.user_id,
        sorted(g.value for g in consent.groups),
        update.destination and update.destination.value,
    )
    return await _settings_response(runtime, StoredChoice(consent, update.destination), True, user_api_key_dict)


class UIEventsEnabledResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool


def telemetry_consent() -> TelemetryConsent:
    from litellm.proxy.proxy_server import telemetry_runtime

    sink: Final = telemetry_runtime.sink
    return sink.consent if sink is not None else OFF


@router.get(
    "/telemetry/ui_events/enabled",
    openapi_extra=route_category(RouteCategory.PUBLIC),
    tags=["Telemetry"],
    response_model=UIEventsEnabledResponse,
)
async def ui_events_enabled(
    _user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    consent: Annotated[TelemetryConsent, Depends(telemetry_consent)],
) -> UIEventsEnabledResponse:
    return UIEventsEnabledResponse(enabled=consent.allows(TelemetryGroup.PAGE_NAVIGATION))


class OssTelemetryConsentResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool
    stored_consent: bool | None
    editable: bool
    locked_by_environment: bool


class OssTelemetryConsentUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool


def oss_telemetry_runtime_dependency() -> OssTelemetryRuntime:
    from litellm.proxy.proxy_server import oss_telemetry_runtime

    return oss_telemetry_runtime


def _oss_telemetry_db() -> Database | None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return None
    return prisma_client.writer_db  # pyright: ignore[reportReturnType]  # PrismaWrapper forwards raw queries via __getattr__


@router.get("/telemetry/oss", tags=["Telemetry"], response_model=OssTelemetryConsentResponse)
async def get_oss_telemetry_consent(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    runtime: Annotated[OssTelemetryRuntime, Depends(oss_telemetry_runtime_dependency)],
) -> OssTelemetryConsentResponse:
    if user_api_key_dict.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        raise HTTPException(status_code=403, detail="Only proxy admin roles can view OSS telemetry settings")
    db: Final = _oss_telemetry_db()
    effective, stored, locked = await runtime.consent_status(database=db)
    editable: Final = (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN and db is not None and not locked
    )
    return OssTelemetryConsentResponse(
        enabled=effective,
        stored_consent=stored,
        editable=editable,
        locked_by_environment=locked,
    )


@router.put("/telemetry/oss", tags=["Telemetry"], response_model=OssTelemetryConsentResponse)
async def update_oss_telemetry_consent(
    update: OssTelemetryConsentUpdate,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    runtime: Annotated[OssTelemetryRuntime, Depends(oss_telemetry_runtime_dependency)],
) -> OssTelemetryConsentResponse:
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only the proxy admin can change OSS telemetry settings")
    db: Final = _oss_telemetry_db()
    if db is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    _, _, locked = await runtime.consent_status(database=db)
    if locked:
        raise HTTPException(status_code=409, detail="OSS telemetry is locked by environment or license configuration")
    try:
        await runtime.set_consent(update.enabled, database=db)
    except store_read_errors() as e:
        verbose_proxy_logger.warning("oss_telemetry: could not save consent: %s", e)
        raise HTTPException(status_code=503, detail=_STORE_UNAVAILABLE) from e
    effective, stored, locked = await runtime.consent_status(database=db)
    return OssTelemetryConsentResponse(
        enabled=effective,
        stored_consent=stored,
        editable=not locked,
        locked_by_environment=locked,
    )
