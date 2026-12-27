import asyncio
from collections.abc import Callable, Mapping
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Final

import httpx2 as httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import ConfigDict, SecretStr, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.models.plugin_upload import (
    PluginPublicationBase,
    PluginPublicationError,
    PluginSnapshot,
    PluginUploadStore,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.periodic_reload_schedule import (
    SKILL_HUB_REFRESH_PARAM_NAME,
    SKILL_HUB_REFRESH_RESULT_PARAM_NAME,
    claim_shared_run,
    clear_reload_interval,
    next_run_at,
    read_reload_schedule,
    shared_run_is_due,
    utc_now,
    write_reload_interval,
)
from litellm.proxy.common_utils.resource_ownership import is_proxy_admin
from litellm.proxy.deps.database import DatabaseDep
from litellm.repositories.config_repository import ConfigRepository
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.skill_hub import (
    SkillHubRefreshResult,
    SkillHubRefreshSchedule,
    SkillHubRefreshScheduleRequest,
    SkillHubRefreshSkip,
)

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

AUTO_REFRESH_PUBLISHER: Final = "skill-hub-auto-refresh"

router: Final = APIRouter(prefix="/skill-hub/refresh-schedule", tags=["Skills Hub"])


_HOST_TOKEN_ENTRIES: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_SETTING: Final = "general_settings.skill_hub_refresh_tokens"


def _configured_host_tokens() -> Mapping[str, SecretStr]:
    from litellm.proxy.proxy_server import proxy_config  # noqa: PLC0415  # lazy: proxy_server imports this module's job

    try:
        entries: Final = _HOST_TOKEN_ENTRIES.validate_python(proxy_config.skill_hub_refresh_tokens or {})
    except ValidationError:
        verbose_proxy_logger.warning("%s must map each Git host to a token, so it is ignored", _SETTING)
        return {}
    resolved: Final = {host: _resolve_token(value) for host, value in entries.items()}
    unusable: Final = sorted(host for host, token in resolved.items() if not token)
    if unusable:
        verbose_proxy_logger.warning(
            "%s has no token value for %s, so those hosts are read without one", _SETTING, ", ".join(unusable)
        )
    return {host.strip().lower(): SecretStr(token) for host, token in resolved.items() if token}


def _resolve_token(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if not value.startswith("os.environ/"):
        return value.strip()
    try:
        return (get_secret_str(value) or "").strip()
    except Exception:  # noqa: BLE001  # a secret manager error for one host must not stop the other hosts
        return None


class _Outcome(Enum):
    REFRESHED = "refreshed"
    UNCHANGED = "unchanged"
    NOT_REMOTE = "not_remote"


def _stored_archive_url(existing: PluginSnapshot) -> Callable[[str, str], str] | None:
    """A scheduled run has no request to read the proxy's public URL from, so the new archive URL keeps the
    base the skill was last published under"""
    match existing.manifest.get("source"):
        case {"url": str() as url} if "/" in url:
            base: Final = url.rpartition("/")[0]
            return lambda _name, digest: f"{base}/{digest}.zip"
        case _:
            return None


async def _refresh_skill(
    name: str, store: PluginUploadStore, client: httpx.AsyncClient, host_tokens: Mapping[str, SecretStr]
) -> _Outcome | str:
    """Returns the outcome, or the reason the skill could not be refreshed"""
    from litellm.proxy.discovery_endpoints.skill_hub_endpoints import (  # noqa: PLC0415  # lazy: keeps the Skills Hub routes out of proxy startup
        RESTORED_OVER_DIGEST_KEY,
        SourceRefresh,
        fetch_source_refresh,
        prepare_source_refresh,
    )
    from litellm.proxy.discovery_endpoints.skill_import import (  # noqa: PLC0415  # lazy: keeps the Skills Hub routes out of proxy startup
        SkillImportError,
        read_import_source,
        resolve_refresh_sources,
    )
    from litellm.repositories.plugin_publication import (  # noqa: PLC0415  # lazy: keeps the Skills Hub routes out of proxy startup
        read_plugin_review,
    )

    existing: Final = await store.get_plugin(name)
    stored_source: Final = read_import_source(existing.manifest) if existing is not None else None
    if existing is None or stored_source is None:
        return _Outcome.NOT_REMOTE
    if read_plugin_review(existing.manifest) is not None:
        return "it was approved from a submission, so a change to its source needs an admin review"
    archive_url: Final = _stored_archive_url(existing)
    if archive_url is None:
        return "the skill has no stored archive URL"
    sources: Final = resolve_refresh_sources(stored_source)
    fetched: Final = await fetch_source_refresh(
        existing,
        client,
        access_token=None if isinstance(sources, SkillImportError) else host_tokens.get(sources[0][0].netloc.lower()),
    )
    if not isinstance(fetched, SourceRefresh):
        return fetched.message
    if not fetched.changed:
        if RESTORED_OVER_DIGEST_KEY in existing.manifest:
            await store.drop_manifest_key(existing, RESTORED_OVER_DIGEST_KEY)
        return _Outcome.UNCHANGED
    if existing.manifest.get(RESTORED_OVER_DIGEST_KEY) == fetched.archive.digest:
        return "an admin restored or uploaded other content and the source has not changed since, so refresh it by hand to follow the source again"
    try:
        publication: Final = await prepare_source_refresh(archive_url, fetched, existing, None, AUTO_REFRESH_PUBLISHER)
    except HTTPException as e:
        return str(e.detail)
    published: Final = await store.publish(publication, PluginPublicationBase(existing.id, existing.updated_at))
    return published.message if isinstance(published, PluginPublicationError) else _Outcome.REFRESHED


async def _refresh_skill_or_reason(
    name: str, store: PluginUploadStore, client: httpx.AsyncClient, host_tokens: Mapping[str, SecretStr]
) -> _Outcome | str:
    try:
        return await _refresh_skill(name, store, client, host_tokens)
    except Exception as e:  # noqa: BLE001  # one skill that cannot be read or stored must not stop the rest of the run
        return f"{type(e).__name__}: {e}"


async def refresh_cached_skills(store: PluginUploadStore, client: httpx.AsyncClient) -> SkillHubRefreshResult:
    """Re-fetch every public or private skill that was imported from a remote Git source and publish a new
    version of each one whose source changed. A source is read with the token general_settings names for its
    host, and without credentials when there is none"""
    host_tokens: Final = await asyncio.to_thread(_configured_host_tokens)
    names: Final = [metadata.name async for metadata in store.all_metadata() if metadata.has_agent_skill_metadata]
    outcomes: Final = [(name, await _refresh_skill_or_reason(name, store, client, host_tokens)) for name in names]
    for name, outcome in outcomes:
        if isinstance(outcome, str):
            verbose_proxy_logger.warning("Skills Hub auto refresh skipped %s: %s", name, outcome)
    return SkillHubRefreshResult(
        refreshed=tuple(name for name, outcome in outcomes if outcome is _Outcome.REFRESHED),
        unchanged=tuple(name for name, outcome in outcomes if outcome is _Outcome.UNCHANGED),
        skipped=tuple(
            SkillHubRefreshSkip(name=name, reason=outcome) for name, outcome in outcomes if isinstance(outcome, str)
        ),
    )


async def _run_when_due(prisma_client: "PrismaClient") -> SkillHubRefreshResult | None:
    schedule: Final = await read_reload_schedule(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME)
    current_time: Final = utc_now()
    if schedule is None or not shared_run_is_due(schedule, current_time):
        return None
    if not await claim_shared_run(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME, schedule, current_time):
        return None

    from litellm.proxy.discovery_endpoints.skill_hub_endpoints import (  # noqa: PLC0415  # lazy: keeps the Skills Hub routes out of proxy startup
        import_http_client,
    )
    from litellm.repositories.plugin_upload_repository import (  # noqa: PLC0415  # lazy: keeps the Skills Hub routes out of proxy startup
        PluginUploadRepository,
    )

    summary: Final = await refresh_cached_skills(PluginUploadRepository(prisma_client), import_http_client())
    verbose_proxy_logger.info(
        "Skills Hub auto refresh finished. Refreshed: %s, unchanged: %s, skipped: %s",
        len(summary.refreshed),
        len(summary.unchanged),
        len(summary.skipped),
    )
    await _store_result_unless_a_later_run_finished_first(prisma_client, summary, current_time)
    return summary


async def run_scheduled_skill_refresh(prisma_client: "PrismaClient") -> SkillHubRefreshResult | None:
    """Runs the admin-configured refresh when its interval has elapsed. The skills live in the database, so
    one pod claims each interval and the others skip it"""
    try:
        return await _run_when_due(prisma_client)
    except Exception as e:  # noqa: BLE001  # a failed refresh must not stop the other periodic reloads
        verbose_proxy_logger.exception("Error in Skills Hub auto refresh: %s", e)
        return None


class _FinishedRun(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    claimed_at: datetime
    result: SkillHubRefreshResult


async def _last_finished_run(prisma_client: "PrismaClient") -> _FinishedRun | None:
    stored: Final = await ConfigRepository(prisma_client).get_param(SKILL_HUB_REFRESH_RESULT_PARAM_NAME)
    return _finished_run(stored.param_value) if stored is not None else None


def _finished_run(stored: object) -> _FinishedRun | None:
    try:
        return _FinishedRun.model_validate(stored) if stored is not None else None
    except ValidationError:
        return None


async def _store_result_unless_a_later_run_finished_first(
    prisma_client: "PrismaClient", result: SkillHubRefreshResult, claimed_at: datetime
) -> None:
    def newest_finished_run(stored: object) -> tuple[object, None]:
        finished: Final = _finished_run(stored)
        if finished is not None and finished.claimed_at > claimed_at:
            return None, None
        return _FinishedRun(claimed_at=claimed_at, result=result).model_dump(mode="json"), None

    await ConfigRepository(prisma_client).edit_param(SKILL_HUB_REFRESH_RESULT_PARAM_NAME, newest_finished_run)


async def _schedule_response(prisma_client: "PrismaClient") -> SkillHubRefreshSchedule:
    schedule: Final = await read_reload_schedule(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME)
    finished: Final = await _last_finished_run(prisma_client)
    return SkillHubRefreshSchedule(
        scheduled=schedule is not None and schedule.interval_hours is not None,
        interval_hours=schedule.interval_hours if schedule is not None else None,
        last_run=schedule.last_run_at if schedule is not None else None,
        next_run=next_run_at(schedule) if schedule is not None else None,
        last_result=finished.result if finished is not None else None,
    )


async def _admin_database(
    database: DatabaseDep, caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
) -> "PrismaClient":
    if not is_proxy_admin(caller):
        raise HTTPException(403, "Only proxy admins may manage the Skills Hub refresh schedule")
    if database is None:
        raise HTTPException(503, "Skills Hub requires a connected database")
    return database.prisma


@router.get("", response_model=SkillHubRefreshSchedule)
async def get_refresh_schedule(
    prisma_client: Annotated["PrismaClient", Depends(_admin_database)],
) -> SkillHubRefreshSchedule:
    """Read the schedule that refreshes cached skills from their remote Git sources."""
    return await _schedule_response(prisma_client)


@router.post("", response_model=SkillHubRefreshSchedule)
async def set_refresh_schedule(
    schedule: SkillHubRefreshScheduleRequest,
    prisma_client: Annotated["PrismaClient", Depends(_admin_database)],
) -> SkillHubRefreshSchedule:
    """Refresh every cached skill from its stored remote Git source on an interval.

    Each run reads a source with the token `general_settings.skill_hub_refresh_tokens` holds for its Git host,
    and without credentials when the host has none, so a skill whose source needs a token the proxy was not
    given is skipped and stays on the manual refresh. A skill an admin approved from a member's submission is skipped too, so its
    source cannot change what is served without a review. A new version is published only when the source
    content changed.
    """
    await write_reload_interval(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME, schedule.interval_hours)
    return await _schedule_response(prisma_client)


@router.delete("", response_model=SkillHubRefreshSchedule)
async def cancel_refresh_schedule(
    prisma_client: Annotated["PrismaClient", Depends(_admin_database)],
) -> SkillHubRefreshSchedule:
    """Stop refreshing cached skills on an interval."""
    await clear_reload_interval(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME)
    return await _schedule_response(prisma_client)
