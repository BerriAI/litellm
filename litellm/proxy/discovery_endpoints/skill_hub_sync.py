import asyncio
import hashlib
import json
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Annotated, Final, Literal, Protocol

import httpx
import yaml
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from semver import Version

from litellm._logging import verbose_proxy_logger
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.models.plugin_upload import (
    PluginPublication,
    PluginPublicationBase,
    PluginPublicationError,
    PluginSnapshot,
    PluginUploadStore,
    has_agent_skill_metadata,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.claude_code_endpoints.claude_code_marketplace import (
    build_plugin_manifest,
    build_uploaded_skill_archive,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.resource_ownership import is_proxy_admin
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.deps.repositories import PluginUploadRepositoryDep
from litellm.proxy.discovery_endpoints.agent_skills_archive import (
    SkillArchive,
    build_agent_skill_archive,
)
from litellm.proxy.discovery_endpoints.skill_import import (
    DiscoveredSkill,
    ExtractedSkillRepository,
    GitHubSkillSource,
    SkillImportError,
    canonical_import_source,
    extract_imported_skills,
    fetch_skill_source,
    parse_skill_source,
)
from litellm.proxy.utils import get_custom_url
from litellm.repositories.plugin_upload_repository import PluginUploadRepository
from litellm.secret_managers.main import get_secret_str
from litellm.types.proxy.claude_code_endpoints import RegisterPluginRequest
from litellm.types.proxy.skill_hub import SkillHubAgentSkill, SkillImportSource
from litellm.types.proxy.skill_hub_sync import (
    SkillHubSyncFailure,
    SkillHubSyncRequest,
    SkillHubSyncResult,
    SkillHubSyncSettings,
    SkillHubSyncStatus,
)

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

SKILL_HUB_SYNC_JOB_ID: Final = "skill_hub_github_sync"
SKILL_HUB_SYNC_CONFIG_KEY: Final = "skill_hub_github_sync_state"
SKILL_HUB_SYNC_ACTOR: Final = "GitHub sync"

router: Final = APIRouter(prefix="/skill-hub/sync", tags=["Skills Hub"])


class SkillHubSyncScheduler(Protocol):
    def add_job(
        self,
        func: Callable[[], Awaitable[None]],
        trigger: str,
        *,
        minutes: float,
        next_run_time: datetime,
        id: str,
        replace_existing: bool,
        max_instances: int,
        coalesce: bool,
    ) -> object: ...


class _EnabledFlag(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    enabled: bool = False


class _PersistedSyncState(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    last_synced_at: datetime | None = None
    last_commit_sha: str | None = None
    last_added: tuple[str, ...] = ()
    last_updated: tuple[str, ...] = ()
    last_unchanged: int = 0
    last_error: str | None = None


def skill_hub_sync_settings(general_settings: Mapping[str, object]) -> SkillHubSyncSettings | None:
    raw: Final = general_settings.get("skill_hub_sync")
    if raw is None or not _EnabledFlag.model_validate(raw).enabled:
        return None
    return SkillHubSyncSettings.model_validate(raw)


def resolve_sync_access_token(settings: SkillHubSyncSettings) -> str | None:
    if settings.access_token is None:
        return None
    raw: Final = settings.access_token.get_secret_value().strip()
    if not raw:
        return None
    if raw.startswith("os.environ/"):
        resolved: Final = get_secret_str(raw.removeprefix("os.environ/"))
        return resolved.strip() if resolved and resolved.strip() else None
    return raw


def format_repo_display(source: GitHubSkillSource) -> str:
    return source.project_path or f"{source.owner}/{source.repository}"


_METADATA_MAPPING: Final = TypeAdapter(Mapping[str, object])
_FRONTMATTER_BLOCK: Final = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)


def _parsed_frontmatter(manifest: bytes) -> Mapping[str, object]:
    match: Final = _FRONTMATTER_BLOCK.match(manifest.decode("utf-8", errors="replace"))
    if match is None:
        return {}
    try:
        loaded: Final = yaml.safe_load(match.group(1))
        return _METADATA_MAPPING.validate_python(loaded) if isinstance(loaded, Mapping) else {}
    except (yaml.YAMLError, ValidationError):
        return {}


def _declared_semver(archive: SkillArchive) -> str | None:
    frontmatter: Final = _parsed_frontmatter(archive.manifest_content)
    top_version: Final = frontmatter.get("version")
    raw_metadata: Final = frontmatter.get("metadata")
    nested_version: Final = (
        _METADATA_MAPPING.validate_python(raw_metadata).get("version") if isinstance(raw_metadata, Mapping) else None
    )
    raw_version: Final = top_version if isinstance(top_version, str) else nested_version
    if not isinstance(raw_version, str):
        return None
    candidate: Final = raw_version.strip()
    try:
        return str(Version.parse(candidate))
    except ValueError:
        return None


def _target_version(archive: SkillArchive, current_version: str | None, *, updating: bool) -> str | None:
    declared: Final = _declared_semver(archive)
    if not updating:
        return declared or "1.0.0"
    if declared is None or current_version is None:
        return None
    try:
        if Version.parse(declared).compare(Version.parse(current_version)) > 0:
            return declared
    except ValueError:
        return declared
    return None


def _skill_import_source(source: GitHubSkillSource, discovered: DiscoveredSkill) -> SkillImportSource:
    canonical: Final = canonical_import_source(source)
    return canonical.model_copy(
        update={
            "path": discovered.relative_path or None,
            "skill": discovered.archive.declared_name,
        }
    )


def _matches_import_source(existing: SkillHubAgentSkill, incoming: SkillImportSource) -> bool:
    recorded: Final = existing.import_source
    if recorded is None:
        return False
    return (
        recorded.url.rstrip("/") == incoming.url.rstrip("/")
        and (recorded.path or "") == (incoming.path or "")
        and recorded.git_host == incoming.git_host
    )


async def _build_skill_publication(
    archive: SkillArchive,
    version: str | None,
    import_source: SkillImportSource,
    *,
    base_url: str,
    existing: PluginSnapshot | None = None,
) -> PluginPublication | str:
    name: Final = existing.name if existing is not None else archive.declared_name
    if not name:
        return "SKILL.md must declare a skill name"
    plugin: Final = await asyncio.to_thread(build_uploaded_skill_archive, archive.content, name)
    if plugin is None:
        return "Skill ZIP exceeds the supported archive limits"
    portable: Final = await asyncio.to_thread(build_agent_skill_archive, plugin, plugin_name=name)
    if portable is None or portable.digest != archive.digest:
        return "Skill ZIP exceeds the supported archive limits after compatibility packaging"
    digest: Final = hashlib.sha256(plugin).hexdigest()
    source: Final = {
        "source": "archive",
        "url": get_custom_url(request_base_url=base_url, route=f"claude-code/plugins/{name}/archive/{digest}.zip"),
        "sha256": digest,
    }
    description: Final = _resolve_description(archive, existing)
    spec: Final = RegisterPluginRequest.model_validate(
        {
            "name": name,
            "description": description,
            "version": version,
            "source": source,
        }
    )
    manifest: Final[Mapping[str, object]] = {
        **build_plugin_manifest(name, spec),
        "agent_skill": {
            "name": archive.declared_name,
            "description": archive.declared_description,
            "digest": archive.digest,
            "origin": import_source.url,
            "import_source": import_source.model_dump(exclude_none=True),
        },
    }
    publication: Final = PluginPublication(
        name=name,
        version=version,
        description=description,
        manifest=manifest,
        content=plugin,
        created_by=SKILL_HUB_SYNC_ACTOR,
    )
    if existing is None:
        return publication
    return replace(
        publication,
        manifest={
            **{key: value for key, value in existing.manifest.items() if key != "description"},
            **manifest,
        },
    )


def _resolve_description(archive: SkillArchive, existing: PluginSnapshot | None) -> str | None:
    if existing is None:
        return archive.declared_description
    declared: Final = (
        SkillHubAgentSkill.model_validate(existing.manifest["agent_skill"])
        if has_agent_skill_metadata(existing.manifest)
        else None
    )
    if declared is not None and existing.description == declared.description:
        return archive.declared_description
    return existing.description


async def _read_sync_state(prisma_client: "PrismaClient | None") -> _PersistedSyncState | None:
    if prisma_client is None:
        return None
    try:
        record: Final = await prisma_client.db.litellm_config.find_unique(
            where={"param_name": SKILL_HUB_SYNC_CONFIG_KEY}
        )
    except Exception as exc:  # noqa: BLE001  # state read must not block status endpoint
        verbose_proxy_logger.warning("Failed to read skill_hub_sync state: %s", exc)
        return None
    if record is None or record.param_value is None:
        return None
    try:
        payload: Final = json.loads(record.param_value) if isinstance(record.param_value, str) else record.param_value
        return _PersistedSyncState.model_validate(payload)
    except (ValueError, ValidationError):
        return None


async def _write_sync_state(prisma_client: "PrismaClient | None", result: SkillHubSyncResult) -> None:
    if prisma_client is None:
        return
    state: Final = _PersistedSyncState(
        last_synced_at=result.synced_at,
        last_commit_sha=result.commit_sha,
        last_added=result.added,
        last_updated=result.updated,
        last_unchanged=len(result.unchanged),
        last_error=result.error,
    )
    serialized: Final = state.model_dump_json()
    try:
        await prisma_client.writer_db.litellm_config.upsert(
            where={"param_name": SKILL_HUB_SYNC_CONFIG_KEY},
            data={
                "create": {"param_name": SKILL_HUB_SYNC_CONFIG_KEY, "param_value": serialized},
                "update": {"param_value": serialized},
            },
        )
    except Exception as exc:  # noqa: BLE001  # persistence failure should not abort a completed sync
        verbose_proxy_logger.warning("Failed to persist skill_hub_sync state: %s", exc)


class SkillHubSync:
    def __init__(
        self,
        settings: SkillHubSyncSettings,
        uploads: PluginUploadStore,
        prisma_client: "PrismaClient | None" = None,
        pod_lock_manager: PodLockManager | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.uploads = uploads
        self.prisma_client = prisma_client
        self.pod_lock_manager = pod_lock_manager
        self._http_client = http_client
        self._local_lock = asyncio.Lock()
        self.lease_seconds = max(30, math.ceil(settings.interval_minutes * 60) - 1)

    def _source(self) -> GitHubSkillSource | SkillImportError:
        return parse_skill_source(
            self.settings.url,
            skill=None,
            ref=self.settings.ref,
            path=self.settings.path,
            git_host=self.settings.git_host,
        )

    def _client(self) -> httpx.AsyncClient:
        if self._http_client is not None:
            return self._http_client
        return get_async_httpx_client(llm_provider="skill_hub_import").client

    async def status(self) -> SkillHubSyncStatus:
        source: Final = self._source()
        repo: Final = format_repo_display(source) if isinstance(source, GitHubSkillSource) else self.settings.url
        persisted: Final = await _read_sync_state(self.prisma_client)
        return SkillHubSyncStatus(
            enabled=True,
            repo=repo,
            url=self.settings.url,
            ref=self.settings.ref,
            interval_minutes=self.settings.interval_minutes,
            last_synced_at=persisted.last_synced_at if persisted else None,
            last_commit_sha=persisted.last_commit_sha if persisted else None,
            last_added=persisted.last_added if persisted else (),
            last_updated=persisted.last_updated if persisted else (),
            last_unchanged=persisted.last_unchanged if persisted else 0,
            last_error=persisted.last_error if persisted else None,
        )

    async def _fetch_repository(self, source: GitHubSkillSource) -> ExtractedSkillRepository | SkillImportError:
        token: Final = resolve_sync_access_token(self.settings)
        archive_bytes: Final = await fetch_skill_source(source, self._client(), token)
        if isinstance(archive_bytes, SkillImportError):
            return archive_bytes
        return await asyncio.to_thread(extract_imported_skills, archive_bytes, source)

    async def _sync_one_skill(
        self,
        discovered: DiscoveredSkill,
        source: GitHubSkillSource,
        *,
        base_url: str,
    ) -> Literal["added", "updated", "unchanged"] | SkillHubSyncFailure:
        name: Final = discovered.archive.declared_name or ""
        if not name:
            return SkillHubSyncFailure(skill=discovered.relative_path or "unknown", error="Missing skill name")
        existing: Final = await self.uploads.get_plugin(name)
        import_source: Final = _skill_import_source(source, discovered)
        if existing is not None:
            if not has_agent_skill_metadata(existing.manifest):
                return SkillHubSyncFailure(
                    skill=name, error="Existing skill is not an Agent Skill archive and cannot be overwritten"
                )
            declared: Final = SkillHubAgentSkill.model_validate(existing.manifest["agent_skill"])
            if not _matches_import_source(declared, import_source):
                return SkillHubSyncFailure(
                    skill=name,
                    error="Existing skill is managed by a different source and cannot be overwritten automatically",
                )
            if declared.name != discovered.archive.declared_name:
                return SkillHubSyncFailure(
                    skill=name, error="Synced SKILL.md declared name does not match existing skill"
                )
            if discovered.archive.digest == declared.digest:
                return "unchanged"
        updating: Final = existing is not None
        version: Final = _target_version(
            discovered.archive, existing.version if existing is not None else None, updating=updating
        )
        publication: Final = await _build_skill_publication(
            discovered.archive,
            version,
            import_source,
            base_url=base_url,
            existing=existing,
        )
        if isinstance(publication, str):
            return SkillHubSyncFailure(skill=name, error=publication)
        expected: Final = None if existing is None else PluginPublicationBase(existing.id, existing.updated_at)
        published: Final = await self.uploads.publish(publication, expected)
        if isinstance(published, PluginPublicationError):
            return SkillHubSyncFailure(skill=name, error=published.message)
        return "updated" if updating else "added"

    async def _sync_skill_isolated(
        self,
        discovered: DiscoveredSkill,
        source: GitHubSkillSource,
        *,
        base_url: str,
    ) -> tuple[str, Literal["added", "updated", "unchanged"] | SkillHubSyncFailure]:
        name: Final = discovered.archive.declared_name or discovered.relative_path or "unknown"
        try:
            return name, await self._sync_one_skill(discovered, source, base_url=base_url)
        except Exception as exc:  # noqa: BLE001  # isolate per-skill failures so remaining skills still sync
            return name, SkillHubSyncFailure(skill=name, error=str(exc))

    async def sync_now(self, *, base_url: str = "") -> SkillHubSyncResult:
        async with self._local_lock:
            synced_at: Final = datetime.now(timezone.utc)
            source: Final = self._source()
            if isinstance(source, SkillImportError):
                error_result: Final = SkillHubSyncResult(
                    status="error",
                    repo=self.settings.url,
                    ref=self.settings.ref,
                    synced_at=synced_at,
                    error=source.message,
                )
                await _write_sync_state(self.prisma_client, error_result)
                return error_result
            repo: Final = format_repo_display(source)
            extracted: Final = await self._fetch_repository(source)
            if isinstance(extracted, SkillImportError):
                fetch_error: Final = SkillHubSyncResult(
                    status="error",
                    repo=repo,
                    ref=self.settings.ref,
                    synced_at=synced_at,
                    error=extracted.message,
                )
                await _write_sync_state(self.prisma_client, fetch_error)
                return fetch_error
            outcomes: Final = tuple(
                [
                    await self._sync_skill_isolated(discovered, source, base_url=base_url)
                    for discovered in extracted.skills
                ]
            )
            added: Final = tuple(name for name, outcome in outcomes if outcome == "added")
            updated: Final = tuple(name for name, outcome in outcomes if outcome == "updated")
            unchanged: Final = tuple(name for name, outcome in outcomes if outcome == "unchanged")
            failed: Final = tuple(outcome for _, outcome in outcomes if isinstance(outcome, SkillHubSyncFailure))
            result: Final = SkillHubSyncResult(
                status="success",
                repo=repo,
                ref=self.settings.ref,
                commit_sha=extracted.commit_sha,
                synced_at=synced_at,
                added=added,
                updated=updated,
                unchanged=unchanged,
                failed=failed,
            )
            await _write_sync_state(self.prisma_client, result)
            verbose_proxy_logger.info(
                "Skill Hub sync repo=%s ref=%s commit=%s added=%d updated=%d unchanged=%d failed=%d",
                repo,
                self.settings.ref,
                extracted.commit_sha or "unknown",
                len(added),
                len(updated),
                len(unchanged),
                len(failed),
            )
            return result

    async def run_scheduled(self) -> None:
        if self.pod_lock_manager is not None and self.pod_lock_manager.redis_cache is not None:
            acquired: Final = await self.pod_lock_manager.acquire_lock(
                cronjob_id=SKILL_HUB_SYNC_JOB_ID,
                ttl=self.lease_seconds,
                allow_reentrant=False,
            )
            if acquired is not True:
                return
        await self.sync_now()


def initialize_skill_hub_sync(
    scheduler: SkillHubSyncScheduler,
    settings: SkillHubSyncSettings,
    prisma_client: "PrismaClient",
    pod_lock_manager: PodLockManager | None = None,
) -> SkillHubSync:
    job: Final = SkillHubSync(
        settings=settings,
        uploads=PluginUploadRepository(prisma_client),
        prisma_client=prisma_client,
        pod_lock_manager=pod_lock_manager,
    )
    scheduler.add_job(
        job.run_scheduled,
        "interval",
        minutes=settings.interval_minutes,
        next_run_time=datetime.now(timezone.utc) + timedelta(seconds=1),
        id=SKILL_HUB_SYNC_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    return job


def _current_sync_settings() -> SkillHubSyncSettings | None:
    from litellm.proxy.proxy_server import general_settings_view

    return skill_hub_sync_settings(general_settings_view())


def _current_prisma_client() -> "PrismaClient | None":
    from litellm.proxy.proxy_server import prisma_client

    return prisma_client


def _sync_http_client() -> httpx.AsyncClient:
    return get_async_httpx_client(llm_provider="skill_hub_import").client


@router.get("", response_model=SkillHubSyncStatus)
async def get_skill_hub_sync_status(
    uploads: PluginUploadRepositoryDep,
    caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> SkillHubSyncStatus:
    """Return the configured GitHub repository sync status for Skills Hub."""
    _ = caller
    settings: Final = _current_sync_settings()
    if settings is None:
        return SkillHubSyncStatus(enabled=False)
    if uploads is None:
        source: Final = parse_skill_source(
            settings.url, skill=None, ref=settings.ref, path=settings.path, git_host=settings.git_host
        )
        repo: Final = format_repo_display(source) if isinstance(source, GitHubSkillSource) else settings.url
        return SkillHubSyncStatus(
            enabled=True,
            repo=repo,
            url=settings.url,
            ref=settings.ref,
            interval_minutes=settings.interval_minutes,
        )
    service: Final = SkillHubSync(settings, uploads, _current_prisma_client())
    return await service.status()


@router.post("", response_model=SkillHubSyncResult)
async def trigger_skill_hub_sync(
    request: Request,
    uploads: PluginUploadRepositoryDep,
    caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    client: Annotated[httpx.AsyncClient, Depends(_sync_http_client)],
    body: SkillHubSyncRequest | None = None,
) -> SkillHubSyncResult:
    """Immediately pull skills from the configured Git repository and publish new or changed versions."""
    if not is_proxy_admin(caller):
        raise HTTPException(403, "Only proxy admins may trigger a Skills Hub repository sync.")
    base_settings: Final = _current_sync_settings()
    if base_settings is None:
        raise HTTPException(400, "Skills Hub repository sync is not enabled in general_settings.skill_hub_sync.")
    try:
        settings: Final = (
            SkillHubSyncSettings.model_validate({**base_settings.model_dump(), "ref": body.ref})
            if body is not None and body.ref is not None
            else base_settings
        )
    except ValidationError as exc:
        raise HTTPException(400, str(exc)) from exc
    if uploads is None:
        raise HTTPException(503, "Skills Hub requires a connected database")
    service: Final = SkillHubSync(settings, uploads, _current_prisma_client(), http_client=client)
    return await service.sync_now(base_url=str(request.base_url))
