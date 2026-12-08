"""Publish, list, read and delete artifacts: one metadata row in Postgres per artifact, the HTML in object storage."""

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import LITELLM_PROXY_ADMIN_NAME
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
MAX_TAG_LENGTH: Final = 64
MAX_EMAIL_LENGTH: Final = 254
MAX_SHARE_RECIPIENTS: Final = 100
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
    tags: tuple[Annotated[str, StringConstraints(max_length=MAX_TAG_LENGTH)], ...] | None = Field(
        default=None, max_length=20
    )
    visibility: ArtifactVisibility | None = None
    share_with: tuple[Annotated[str, StringConstraints(max_length=MAX_EMAIL_LENGTH)], ...] | None = Field(
        default=None, max_length=MAX_SHARE_RECIPIENTS
    )


class ArtifactSharingUpdate(BaseModel):
    """A change to who can open an artifact, made from the dashboard. The page itself is replaced by publishing."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    visibility: ArtifactVisibility | None = None
    share_with: tuple[Annotated[str, StringConstraints(max_length=MAX_EMAIL_LENGTH)], ...] | None = Field(
        default=None, max_length=MAX_SHARE_RECIPIENTS
    )


class ArtifactSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact_id: str
    title: str
    description: str | None
    tags: tuple[str, ...]
    visibility: ArtifactVisibility
    shared_with: tuple[str, ...]
    owner_user_id: str
    team_id: str | None
    updated_at: str | None
    is_owner: bool
    can_edit: bool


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
    """Always the primary. A replica that lags would keep serving a page after its owner revoked access."""
    return ArtifactRepository(prisma_client, use_writer=True).table


async def viewer_for_user(prisma_client: "PrismaClient", user_id: str | None) -> Viewer:
    """A browser session. Teams and role are read from the user row on every call, so leaving a team or losing admin
    takes effect on the next request."""
    if not user_id:
        return Viewer()
    user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(user_id)
    if user is None:
        return Viewer(user_id=user_id)
    return Viewer(
        user_id=user_id,
        team_ids=frozenset(user.teams),
        is_admin=user.user_role == LitellmUserRoles.PROXY_ADMIN.value,
    )


async def _key_speaks_for_its_user(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> bool:
    """A key carries its user's ownership only when that user or a proxy admin issued it. A team admin can mint a
    key for a teammate, and that key must not open, replace or delete the teammate's private artifacts."""
    if key.created_by is None or key.created_by in (key.user_id, LITELLM_PROXY_ADMIN_NAME):
        return True
    creator: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(key.created_by)
    return creator is not None and creator.user_role == LitellmUserRoles.PROXY_ADMIN.value


async def viewer_for_key(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer:
    """An API key. Its team reach is the one team the key is bound to, never the other teams its user is in, so a
    Team A key neither lists Team B's artifacts nor publishes into Team B."""
    if not key.user_id or not await _key_speaks_for_its_user(prisma_client, key):
        return Viewer()
    user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(key.user_id)
    return Viewer(
        user_id=key.user_id,
        team_ids=frozenset({key.team_id} if key.team_id else ()),
        is_admin=key.user_role == LitellmUserRoles.PROXY_ADMIN
        or (user is not None and user.user_role == LitellmUserRoles.PROXY_ADMIN.value),
        publish_team_id=key.team_id,
    )


def _summary(row: "prisma_models.LiteLLM_ArtifactTable", viewer: Viewer) -> ArtifactSummary:
    return ArtifactSummary(
        artifact_id=row.artifact_id,
        title=row.title,
        description=row.description,
        tags=tuple(row.tags),
        visibility=ArtifactVisibility(row.visibility),
        shared_with=tuple(row.shared_with) if can_edit(row, viewer) else (),
        owner_user_id=row.user_id,
        team_id=row.team_id,
        updated_at=row.updated_at.isoformat() if row.updated_at else None,
        is_owner=row.user_id == viewer.user_id,
        can_edit=can_edit(row, viewer),
    )


async def _invited_user_ids(prisma_client: "PrismaClient", emails: Sequence[str]) -> tuple[str, ...]:
    """Bind each invited address to the one account holding it now. Access is then checked against the user id, so
    someone who later edits their own profile email to an invited address gains nothing."""
    if not emails:
        return ()
    users: Final = await UserRepository(prisma_client, use_writer=True).table.find_many(
        where={"OR": [{"user_email": {"equals": email, "mode": "insensitive"}} for email in emails]},
        take=MAX_SHARE_RECIPIENTS * 2,
    )
    holders: Final = Counter(normalize_email(user.user_email) for user in users if user.user_email)
    unusable: Final = [email for email in emails if holders[email] != 1]
    if unusable:
        raise ArtifactError(
            "share_with needs addresses that belong to exactly one gateway user who has signed in: "
            + ", ".join(unusable)
        )
    return tuple(sorted(user.user_id for user in users))


def _shared_with(emails: Sequence[str]) -> tuple[str, ...]:
    normalized: Final = tuple(sorted({normalize_email(email) for email in emails}))
    invalid: Final = [email for email in normalized if "@" not in email]
    if invalid:
        raise ArtifactError(f"share_with entries must be email addresses: {', '.join(invalid)}")
    return normalized


def _tags(tags: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({tag.strip().lower() for tag in tags if tag.strip()}))


async def _share_fields(prisma_client: "PrismaClient", share_with: Sequence[str] | None) -> Mapping[str, object]:
    """The columns a new invite list writes, or nothing when the caller left the list alone."""
    if share_with is None:
        return {}
    invited: Final = _shared_with(share_with)
    return {
        "shared_with": list(invited),
        "shared_with_user_ids": list(await _invited_user_ids(prisma_client, invited)),
    }


def _check_visibility(visibility: ArtifactVisibility, team_id: str | None, settings: ArtifactSettings) -> None:
    if visibility == ArtifactVisibility.PUBLIC and not settings.allow_public_links:
        raise ArtifactError("Public links are disabled on this gateway")
    if visibility == ArtifactVisibility.TEAM and team_id is None:
        raise ArtifactError("Team visibility needs an artifact published with a key that belongs to a team")


async def publish_artifact(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, request: PublishRequest
) -> ArtifactSummary:
    """Create an artifact, or replace the page of one the viewer owns when ``artifact_id`` is given. The owner and
    team come from the viewer, never from the request."""
    if viewer.user_id is None:
        raise ArtifactError(
            "Publishing an artifact needs a key that belongs to a user and was issued by that user or an admin"
        )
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
    team_id: Final = existing.team_id if existing else viewer.publish_team_id
    _check_visibility(visibility, team_id, settings)
    # An omitted visibility is left out of the write, so a republish that raced a sharing change cannot restore
    # the audience it read before uploading.
    fields: Final[Mapping[str, object]] = {
        "title": request.title,
        **({"visibility": visibility.value} if request.visibility is not None or existing is None else {}),
        **({"description": request.description} if request.description is not None else {}),
        **({"tags": list(_tags(request.tags))} if request.tags is not None else {}),
        **await _share_fields(prisma_client, request.share_with),
    }
    artifact_id: Final = existing.artifact_id if existing else str(uuid.uuid4())
    backend: Final = storage_backend_for(settings, prisma_client)
    storage_url: Final = await backend.upload_file(
        content, f"{artifact_id}.html", _HTML_CONTENT_TYPE, path_prefix=artifact_id, file_naming_strategy="uuid"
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
    visibility: ArtifactVisibility | None = None,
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
        *([{"visibility": visibility.value}] if visibility is not None else []),
    )
    rows: Final = await _table(prisma_client).find_many(
        where={"AND": list(clauses)}, order={"updated_at": "desc"}, take=MAX_LISTED_ARTIFACTS
    )
    return tuple(
        _summary(row, viewer) for row in rows if can_view(row, viewer, allow_public_links=settings.allow_public_links)
    )


async def update_artifact(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    artifact_id: str,
    request: ArtifactSharingUpdate,
) -> ArtifactSummary:
    table: Final = _table(prisma_client)
    existing: Final = await table.find_unique(where={"artifact_id": artifact_id})
    if existing is None or not can_edit(existing, viewer):
        raise ArtifactError(ARTIFACT_NOT_FOUND)
    if request.visibility is not None:
        _check_visibility(request.visibility, existing.team_id, settings)
    updated: Final = await table.update(
        where={"artifact_id": artifact_id},
        data={
            **({"visibility": request.visibility.value} if request.visibility is not None else {}),
            **await _share_fields(prisma_client, request.share_with),
        },
    )
    if updated is None:
        raise ArtifactError(ARTIFACT_NOT_FOUND)
    return _summary(updated, viewer)


async def delete_artifact(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> None:
    table: Final = _table(prisma_client)
    existing: Final = await table.find_unique(where={"artifact_id": artifact_id})
    if existing is None or not can_edit(existing, viewer):
        raise ArtifactError(ARTIFACT_NOT_FOUND)
    await table.delete(where={"artifact_id": artifact_id})
    await _discard(existing.storage_url, settings, prisma_client)


async def forget_users(
    prisma_client: "PrismaClient", settings: ArtifactSettings | None, user_ids: Sequence[str]
) -> None:
    """Drop everything artifacts hold for deleted users. A user id can be reused by ``/user/new`` once the user is
    gone, so their artifacts are deleted and their invites withdrawn instead of passing to whoever recreates it."""
    if not user_ids:
        return
    table: Final = _table(prisma_client)
    while owned := await table.find_many(where={"user_id": {"in": list(user_ids)}}, take=MAX_LISTED_ARTIFACTS):
        _ = await table.delete_many(where={"artifact_id": {"in": [row.artifact_id for row in owned]}})
        for row in owned:
            if settings is not None or row.storage_url.startswith(LITELLM_DB_STORAGE_URL_PREFIX):
                await _discard(row.storage_url, settings or ArtifactSettings(), prisma_client)
    while invited := await table.find_many(
        where={"shared_with_user_ids": {"hasSome": list(user_ids)}}, take=MAX_LISTED_ARTIFACTS
    ):
        for row in invited:
            _ = await table.update(
                where={"artifact_id": row.artifact_id},
                data={"shared_with_user_ids": [kept for kept in row.shared_with_user_ids if kept not in user_ids]},
            )


async def read_artifact_html(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> bytes | None:
    """The page bytes, or None when the artifact does not exist or the viewer may not open it. Storage is only
    touched after the access check passes."""
    row: Final = await _table(prisma_client).find_unique(where={"artifact_id": artifact_id})
    if row is None or not can_view(row, viewer, allow_public_links=settings.allow_public_links):
        return None
    return await _backend_holding(row.storage_url, settings, prisma_client).download_file(row.storage_url)
