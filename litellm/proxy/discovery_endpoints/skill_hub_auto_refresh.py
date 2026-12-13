from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Final

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query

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
    ReloadSchedule,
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
from litellm.types.proxy.skill_hub import SkillHubRefreshSchedule

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

AUTO_REFRESH_PUBLISHER: Final = "skill-hub-auto-refresh"
MAX_REFRESH_INTERVAL_HOURS: Final = 168

router: Final = APIRouter(prefix="/skill-hub/refresh-schedule", tags=["Skills Hub"])


class _Outcome(Enum):
    REFRESHED = "refreshed"
    UNCHANGED = "unchanged"
    NOT_REMOTE = "not_remote"


@dataclass(frozen=True, slots=True)
class SkillRefreshSummary:
    refreshed: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()


def _stored_archive_url(existing: PluginSnapshot) -> Callable[[str, str], str] | None:
    """A scheduled run has no request to read the proxy's public URL from, so the new archive URL keeps the
    base the skill was last published under"""
    source: Final = existing.manifest.get("source")
    url: Final = source.get("url") if isinstance(source, dict) else None
    if not isinstance(url, str) or "/" not in url:
        return None
    base: Final = url.rpartition("/")[0]
    return lambda _name, digest: f"{base}/{digest}.zip"


async def _refresh_skill(name: str, store: PluginUploadStore, client: httpx.AsyncClient) -> _Outcome | str:
    """Returns the outcome, or the reason the skill could not be refreshed"""
    from litellm.proxy.discovery_endpoints.skill_hub_endpoints import (  # noqa: PLC0415  # lazy: keeps the Skills Hub routes out of proxy startup
        SourceRefresh,
        fetch_source_refresh,
        prepare_source_refresh,
    )
    from litellm.proxy.discovery_endpoints.skill_import import (  # noqa: PLC0415  # lazy: keeps the Skills Hub routes out of proxy startup
        read_import_source,
    )

    existing: Final = await store.get_plugin(name)
    if existing is None or not existing.enabled or read_import_source(existing.manifest) is None:
        return _Outcome.NOT_REMOTE
    archive_url: Final = _stored_archive_url(existing)
    if archive_url is None:
        return "the skill has no stored archive URL"
    fetched: Final = await fetch_source_refresh(existing, client)
    if not isinstance(fetched, SourceRefresh):
        return fetched.message
    if not fetched.changed:
        return _Outcome.UNCHANGED
    try:
        publication: Final = await prepare_source_refresh(archive_url, fetched, existing, None, AUTO_REFRESH_PUBLISHER)
    except HTTPException as e:
        return str(e.detail)
    published: Final = await store.publish(publication, PluginPublicationBase(existing.id, existing.updated_at))
    return published.message if isinstance(published, PluginPublicationError) else _Outcome.REFRESHED


async def refresh_cached_skills(store: PluginUploadStore, client: httpx.AsyncClient) -> SkillRefreshSummary:
    """Re-fetch every published skill that was imported from a remote Git source, without credentials, and
    publish a new version of each one whose source changed"""
    names: Final = [metadata.name async for metadata in store.public_metadata() if metadata.has_agent_skill_metadata]
    refreshed: Final[list[str]] = []
    unchanged: Final[list[str]] = []
    failed: Final[list[str]] = []
    for name in names:
        outcome = await _refresh_skill(name, store, client)
        if outcome is _Outcome.REFRESHED:
            refreshed.append(name)
        elif outcome is _Outcome.UNCHANGED:
            unchanged.append(name)
        elif isinstance(outcome, str):
            failed.append(name)
            verbose_proxy_logger.warning("Skills Hub auto refresh skipped %s: %s", name, outcome)
    return SkillRefreshSummary(tuple(refreshed), tuple(unchanged), tuple(failed))


async def run_scheduled_skill_refresh(prisma_client: "PrismaClient") -> SkillRefreshSummary | None:
    """Runs the admin-configured refresh when its interval has elapsed. The skills live in the database, so
    one pod claims each interval and the others skip it"""
    try:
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
            "Skills Hub auto refresh finished. Refreshed: %s, unchanged: %s, failed: %s",
            len(summary.refreshed),
            len(summary.unchanged),
            len(summary.failed),
        )
        return summary
    except Exception as e:  # noqa: BLE001  # a failed refresh must not stop the other periodic reloads
        verbose_proxy_logger.exception("Error in Skills Hub auto refresh: %s", e)
        return None


def _schedule_response(schedule: ReloadSchedule | None) -> SkillHubRefreshSchedule:
    return SkillHubRefreshSchedule(
        scheduled=schedule is not None and schedule.interval_hours is not None,
        interval_hours=schedule.interval_hours if schedule is not None else None,
        last_run=schedule.last_run_at if schedule is not None else None,
        next_run=next_run_at(schedule) if schedule is not None else None,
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
    return _schedule_response(await read_reload_schedule(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME))


@router.post("", response_model=SkillHubRefreshSchedule)
async def set_refresh_schedule(
    hours: Annotated[int, Query(ge=1, le=MAX_REFRESH_INTERVAL_HOURS, description="Hours between refreshes")],
    prisma_client: Annotated["PrismaClient", Depends(_admin_database)],
) -> SkillHubRefreshSchedule:
    """Refresh every cached skill from its stored remote Git source on an interval.

    Each run downloads without credentials, so a skill whose source needs an access token is skipped and
    stays on the manual refresh. A new version is published only when the source content changed.
    """
    await write_reload_interval(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME, hours)
    return _schedule_response(await read_reload_schedule(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME))


@router.delete("", response_model=SkillHubRefreshSchedule)
async def cancel_refresh_schedule(
    prisma_client: Annotated["PrismaClient", Depends(_admin_database)],
) -> SkillHubRefreshSchedule:
    """Stop refreshing cached skills on an interval."""
    await clear_reload_interval(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME)
    return _schedule_response(await read_reload_schedule(prisma_client, SKILL_HUB_REFRESH_PARAM_NAME))
