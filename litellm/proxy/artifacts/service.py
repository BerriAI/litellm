"""Publish, list, read and delete artifacts: one metadata row in Postgres per artifact, the HTML in object storage."""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.llms.base_llm.files.litellm_db_storage_backend import (
    LITELLM_DB_STORAGE_BACKEND_NAME,
    LITELLM_DB_STORAGE_URL_PREFIX,
    LiteLLMDbStorageBackend,
)
from litellm.llms.base_llm.files.s3_storage_backend import S3StorageBackend, S3StorageSettings
from litellm.llms.base_llm.files.storage_backend import BaseFileStorageBackend
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts.access import (
    ArtifactVisibility,
    Viewer,
    can_edit,
    can_view,
    listing_filter,
    normalize_email,
)
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import ArtifactRepository
from litellm.repositories.user_repository import UserRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

ARTIFACT_SETTINGS_KEY: Final = "artifact_settings"
ARTIFACT_NOT_FOUND: Final = "Artifact not found"
# The MCP transport refuses request bodies over 4 MB, so a page has to fit one with room for JSON escaping.
MAX_ARTIFACT_BYTES: Final = 3 * 1024 * 1024
MAX_LISTED_ARTIFACTS: Final = 100
_HTML_CONTENT_TYPE: Final = "text/html; charset=utf-8"


class ArtifactSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    storage_backend: Literal["litellm_db", "s3", "azure_storage"] = LITELLM_DB_STORAGE_BACKEND_NAME
    s3_bucket_name: str | None = None
    s3_region_name: str | None = None
    s3_endpoint_url: str | None = None
    s3_path: str = "artifacts"
    allow_public_links: bool = False

    @model_validator(mode="after")
    def _s3_needs_bucket_and_region(self) -> "ArtifactSettings":
        if self.storage_backend == "s3" and not (self.s3_bucket_name and self.s3_region_name):
            raise ValueError("artifact_settings with storage_backend s3 needs s3_bucket_name and s3_region_name")
        return self


class ArtifactError(Exception):
    """A publish, list or delete the caller cannot do, with a message that is safe to show the caller."""


class PublishRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    html: str = Field(min_length=1)
    title: str = Field(min_length=1, max_length=200)
    artifact_id: str | None = None
    description: str | None = Field(default=None, max_length=1000)
    tags: tuple[str, ...] | None = Field(default=None, max_length=20)
    visibility: ArtifactVisibility | None = None
    share_with: tuple[str, ...] | None = Field(default=None, max_length=100)


class ArtifactSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact_id: str
    title: str
    description: str | None
    tags: tuple[str, ...]
    visibility: str
    shared_with: tuple[str, ...]
    owner_user_id: str
    team_id: str | None
    updated_at: str | None
    is_owner: bool


def load_artifact_settings(general_settings: Mapping[str, object]) -> ArtifactSettings | None:
    """None when artifacts are off. Settings that do not validate also leave artifacts off, never half-configured."""
    raw: Final = general_settings.get(ARTIFACT_SETTINGS_KEY)
    if raw is None:
        return None
    try:
        return ArtifactSettings.model_validate(raw)
    except ValidationError as error:
        verbose_proxy_logger.error("Ignoring invalid %s, artifacts stay disabled: %s", ARTIFACT_SETTINGS_KEY, error)
        return None


@lru_cache(maxsize=4)
def _s3_backend(settings: S3StorageSettings) -> S3StorageBackend:
    return S3StorageBackend(settings)


def storage_backend_for(settings: ArtifactSettings, prisma_client: "PrismaClient") -> BaseFileStorageBackend:
    """Where new pages are written: the proxy database by default, or the configured object storage."""
    if settings.storage_backend == "s3":
        assert settings.s3_bucket_name is not None and settings.s3_region_name is not None
        return _s3_backend(
            S3StorageSettings(
                bucket=settings.s3_bucket_name,
                region=settings.s3_region_name,
                endpoint_url=settings.s3_endpoint_url,
                prefix=settings.s3_path,
            )
        )
    from litellm.llms.base_llm.files.storage_backend_factory import get_storage_backend

    return get_storage_backend(settings.storage_backend, prisma_client)


def _backend_holding(
    storage_url: str, settings: ArtifactSettings, prisma_client: "PrismaClient"
) -> BaseFileStorageBackend:
    """The backend a stored page lives in. Pages written to the database stay readable after an admin moves new
    pages to object storage."""
    if storage_url.startswith(LITELLM_DB_STORAGE_URL_PREFIX):
        return LiteLLMDbStorageBackend(prisma_client)
    return storage_backend_for(settings, prisma_client)


async def _discard(storage_url: str, settings: ArtifactSettings, prisma_client: "PrismaClient") -> None:
    """Drop a page nothing points to any more. The metadata row is already correct, so a failure here only leaves
    an orphan object and must not fail the caller's request."""
    try:
        await _backend_holding(storage_url, settings, prisma_client).delete_file(storage_url)
    except Exception as error:  # noqa: BLE001  # any storage failure here only orphans an object
        verbose_proxy_logger.warning("Could not delete artifact object %s: %s", storage_url, error)


def _table(prisma_client: "PrismaClient") -> TableActions["prisma_models.LiteLLM_ArtifactTable"]:
    return ArtifactRepository(prisma_client).table


async def viewer_for_user(
    prisma_client: "PrismaClient", user_id: str | None, *, key_team_id: str | None = None, key_is_admin: bool = False
) -> Viewer:
    """Email, teams and role are read from the user row on every call, so leaving a team or losing admin takes
    effect on the next request. A user with no row keeps only what the key itself proves."""
    if not user_id:
        return Viewer()
    user: Final = await UserRepository(prisma_client).find_by_id(user_id)
    key_teams: Final = frozenset({key_team_id} if key_team_id else ())
    if user is None:
        return Viewer(user_id=user_id, team_ids=key_teams, is_admin=key_is_admin)
    return Viewer(
        user_id=user_id,
        email=normalize_email(user.user_email) if user.user_email else None,
        team_ids=key_teams | frozenset(user.teams),
        is_admin=key_is_admin or user.user_role == LitellmUserRoles.PROXY_ADMIN.value,
    )


async def viewer_for_key(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer:
    return await viewer_for_user(
        prisma_client,
        key.user_id,
        key_team_id=key.team_id,
        key_is_admin=key.user_role == LitellmUserRoles.PROXY_ADMIN,
    )


def _summary(row: "prisma_models.LiteLLM_ArtifactTable", viewer: Viewer) -> ArtifactSummary:
    return ArtifactSummary(
        artifact_id=row.artifact_id,
        title=row.title,
        description=row.description,
        tags=tuple(row.tags),
        visibility=row.visibility,
        shared_with=tuple(row.shared_with) if can_edit(row, viewer) else (),
        owner_user_id=row.user_id,
        team_id=row.team_id,
        updated_at=row.updated_at.isoformat() if row.updated_at else None,
        is_owner=row.user_id == viewer.user_id,
    )


def _shared_with(emails: Sequence[str]) -> tuple[str, ...]:
    normalized: Final = tuple(sorted({normalize_email(email) for email in emails}))
    invalid: Final = [email for email in normalized if "@" not in email]
    if invalid:
        raise ArtifactError(f"share_with entries must be email addresses: {', '.join(invalid)}")
    return normalized


def _tags(tags: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({tag.strip().lower() for tag in tags if tag.strip()}))


async def publish_artifact(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, request: PublishRequest
) -> ArtifactSummary:
    """Create an artifact, or replace the page of one the viewer owns when ``artifact_id`` is given. The owner and
    team come from the viewer, never from the request."""
    if viewer.user_id is None:
        raise ArtifactError("Publishing an artifact needs a key that belongs to a user")
    content: Final = request.html.encode()
    if len(content) > MAX_ARTIFACT_BYTES:
        raise ArtifactError(f"Artifact HTML is larger than {MAX_ARTIFACT_BYTES} bytes")
    table: Final = _table(prisma_client)
    existing: Final = (
        await table.find_unique(where={"artifact_id": request.artifact_id}) if request.artifact_id else None
    )
    if request.artifact_id and (existing is None or not can_edit(existing, viewer)):
        raise ArtifactError(ARTIFACT_NOT_FOUND)
    visibility: Final = request.visibility or (
        ArtifactVisibility(existing.visibility) if existing else ArtifactVisibility.PRIVATE
    )
    team_id: Final = existing.team_id if existing else next(iter(sorted(viewer.team_ids)), None)
    if visibility == ArtifactVisibility.PUBLIC and not settings.allow_public_links:
        raise ArtifactError("Public links are disabled on this gateway")
    if visibility == ArtifactVisibility.TEAM and team_id is None:
        raise ArtifactError("Team visibility needs a key that belongs to a team")
    fields: Final[Mapping[str, object]] = {
        "title": request.title,
        "visibility": visibility.value,
        **({"description": request.description} if request.description is not None else {}),
        **({"tags": list(_tags(request.tags))} if request.tags is not None else {}),
        **({"shared_with": list(_shared_with(request.share_with))} if request.share_with is not None else {}),
    }
    artifact_id: Final = existing.artifact_id if existing else str(uuid.uuid4())
    backend: Final = storage_backend_for(settings, prisma_client)
    storage_url: Final = await backend.upload_file(
        content, f"{artifact_id}.html", _HTML_CONTENT_TYPE, file_naming_strategy="original_filename"
    )
    if existing:
        updated: Final = await table.update(
            where={"artifact_id": artifact_id}, data={**fields, "storage_url": storage_url}
        )
        if updated is None:
            if storage_url != existing.storage_url:
                await _discard(storage_url, settings, prisma_client)
            raise ArtifactError(ARTIFACT_NOT_FOUND)
        if storage_url != existing.storage_url:
            await _discard(existing.storage_url, settings, prisma_client)
        return _summary(updated, viewer)
    try:
        created: Final = await table.create(
            data={
                **fields,
                "artifact_id": artifact_id,
                "user_id": viewer.user_id,
                "team_id": team_id,
                "storage_url": storage_url,
            }
        )
    except Exception:
        await _discard(storage_url, settings, prisma_client)
        raise
    return _summary(created, viewer)


async def list_artifacts(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    *,
    search: str | None = None,
    tag: str | None = None,
) -> tuple[ArtifactSummary, ...]:
    access: Final = listing_filter(viewer)
    text: Final = search.strip() if search else ""
    wanted_tag: Final = tag.strip().lower() if tag else ""
    clauses: Final[tuple[Mapping[str, object], ...]] = (
        *([access] if access is not None else []),
        *(
            [
                {
                    "OR": [
                        {"title": {"contains": text, "mode": "insensitive"}},
                        {"description": {"contains": text, "mode": "insensitive"}},
                    ]
                }
            ]
            if text
            else []
        ),
        *([{"tags": {"has": wanted_tag}}] if wanted_tag else []),
    )
    rows: Final = await _table(prisma_client).find_many(
        where={"AND": list(clauses)}, order={"updated_at": "desc"}, take=MAX_LISTED_ARTIFACTS
    )
    return tuple(
        _summary(row, viewer) for row in rows if can_view(row, viewer, allow_public_links=settings.allow_public_links)
    )


async def delete_artifact(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> None:
    table: Final = _table(prisma_client)
    existing: Final = await table.find_unique(where={"artifact_id": artifact_id})
    if existing is None or not can_edit(existing, viewer):
        raise ArtifactError(ARTIFACT_NOT_FOUND)
    await table.delete(where={"artifact_id": artifact_id})
    await _discard(existing.storage_url, settings, prisma_client)


async def read_artifact_html(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> bytes | None:
    """The page bytes, or None when the artifact does not exist or the viewer may not open it. Storage is only
    touched after the access check passes."""
    row: Final = await _table(prisma_client).find_unique(where={"artifact_id": artifact_id})
    if row is None or not can_view(row, viewer, allow_public_links=settings.allow_public_links):
        return None
    return await _backend_holding(row.storage_url, settings, prisma_client).download_file(row.storage_url)
