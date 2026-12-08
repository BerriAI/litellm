"""Publish, list, read and delete artifacts: one metadata row in Postgres per artifact, the HTML in object storage."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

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
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts.access import (
    ArtifactVisibility,
    Viewer,
    can_edit,
    can_view,
    listing_filter,
    normalize_email,
)
from litellm.proxy.management_helpers.access_group_team_sync import TEAM_ADVISORY_LOCK_SQL
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE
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
DEFAULT_MAX_ARTIFACTS_PER_USER: Final = 200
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
    max_artifacts_per_user: int = Field(default=DEFAULT_MAX_ARTIFACTS_PER_USER, ge=1)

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


class ArtifactPage(BaseModel):
    """One page of a listing. ``has_more`` says another page follows at ``offset + MAX_LISTED_ARTIFACTS``."""

    model_config = ConfigDict(frozen=True)

    artifacts: tuple[ArtifactSummary, ...]
    has_more: bool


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


class _UserFlags(BaseModel):
    model_config = ConfigDict(frozen=True)

    metadata: Mapping[str, object] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def _no_metadata_is_empty(cls, value: object) -> object:
        return {} if value is None else value


_USER_FLAGS: Final = TypeAdapter(_UserFlags)


def _deactivated(user: LiteLLM_UserTable) -> bool:
    """SCIM deactivation blocks the user's stored keys, but a browser session cookie that carries its own claims
    outlives it, so the live user row is checked here."""
    return _USER_FLAGS.validate_python(user.model_dump(include={"metadata"})).metadata.get("scim_active") is False


VIEW_ONLY_ROLES: Final = frozenset(
    {LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value}
)


async def viewer_for_user(prisma_client: "PrismaClient", user_id: str | None) -> Viewer:
    """A browser session. Teams and role are read from the user row on every call, so leaving a team or losing admin
    takes effect on the next request."""
    if not user_id:
        return Viewer()
    user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(user_id)
    if user is None:
        return Viewer(user_id=user_id)
    if _deactivated(user):
        return Viewer()
    return Viewer(
        user_id=user_id,
        team_ids=frozenset(user.teams),
        is_admin=user.user_role == LitellmUserRoles.PROXY_ADMIN.value,
        read_only=user.user_role in VIEW_ONLY_ROLES,
    )


async def key_speaks_for_its_user(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> bool:
    """A key carries its user's ownership only when that user or a proxy admin issued it. A team admin can mint a
    key for a teammate, and that key must not open, replace or delete the teammate's private artifacts."""
    if key.created_by is None or key.created_by in (key.user_id, LITELLM_PROXY_ADMIN_NAME):
        return True
    creator: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(key.created_by)
    return creator is not None and creator.user_role == LitellmUserRoles.PROXY_ADMIN.value


async def viewer_for_key(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer:
    """An API key. Its team reach is the one team the key is bound to, never the other teams its user is in, so a
    Team A key neither lists Team B's artifacts nor publishes into Team B."""
    if not key.user_id or not await key_speaks_for_its_user(prisma_client, key):
        return Viewer()
    user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(key.user_id)
    if user is not None and _deactivated(user):
        return Viewer()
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


_INVITED_USERS_SQL: Final = """
SELECT invited.user_id, invited.user_email, (
    $2::text IS NULL
    OR EXISTS (
      SELECT 1
      FROM "LiteLLM_OrganizationMembership" AS theirs
      JOIN "LiteLLM_OrganizationMembership" AS mine ON mine.organization_id = theirs.organization_id
      WHERE theirs.user_id = invited.user_id AND mine.user_id = $2
    )
  ) AS invitable
FROM "LiteLLM_UserTable" AS invited
WHERE lower(invited.user_email) = ANY($1::text[])
LIMIT $3
"""


class _InvitedUser(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str
    invitable: bool


_INVITED_USERS: Final = TypeAdapter(tuple[_InvitedUser, ...])


async def _inviter_limited_to_own_orgs(viewer: Viewer) -> str | None:
    """The inviter whose invites must stay inside their organizations, or None when any gateway user can be
    invited. With ``scope_user_search_to_org`` on, an address outside the inviter's organizations is refused the
    same way as one nobody holds, so an invite cannot be used to learn who has an account."""
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import get_ui_settings_cached

    if viewer.is_admin or not (await get_ui_settings_cached()).get("scope_user_search_to_org", False):
        return None
    return viewer.user_id


async def _invited_user_ids(prisma_client: "PrismaClient", emails: Sequence[str], viewer: Viewer) -> tuple[str, ...]:
    """Bind each invited address to the one account holding it now. Access is then checked against the user id, so
    someone who later edits their own profile email to an invited address gains nothing. The match is an equality
    on ``lower(user_email)``, which the table indexes and which takes ``_`` and ``%`` in an address literally.
    Holders are counted across the whole gateway before the organization limit applies, so an account inside the
    inviter's organizations that copies the address of one outside them makes the address unusable, not theirs."""
    if not emails:
        return ()
    async with prisma_client.tx() as tx:
        users: Final = _INVITED_USERS.validate_python(
            await tx.query_raw(
                _INVITED_USERS_SQL, list(emails), await _inviter_limited_to_own_orgs(viewer), MAX_SHARE_RECIPIENTS * 2
            )
        )
    holders: Final = Counter(normalize_email(user.user_email) for user in users)
    invitable: Final = {normalize_email(user.user_email) for user in users if user.invitable}
    unusable: Final = [email for email in emails if holders[email] != 1 or email not in invitable]
    if unusable:
        raise ArtifactError(
            "share_with needs addresses that belong to exactly one gateway user who has signed in: "
            + ", ".join(unusable)
        )
    # In the order of the addresses, so each id sits at the position of the address it was resolved from.
    holder_of: Final = {normalize_email(user.user_email): user.user_id for user in users}
    return tuple(holder_of[email] for email in emails)


def _shared_with(emails: Sequence[str]) -> tuple[str, ...]:
    normalized: Final = tuple(sorted({normalize_email(email) for email in emails}))
    invalid: Final = [email for email in normalized if "@" not in email]
    if invalid:
        raise ArtifactError(f"share_with entries must be email addresses: {', '.join(invalid)}")
    return normalized


def _tags(tags: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({tag.strip().lower() for tag in tags if tag.strip()}))


async def _share_fields(
    prisma_client: "PrismaClient", share_with: Sequence[str] | None, viewer: Viewer
) -> Mapping[str, object]:
    """The columns a new invite list writes, or nothing when the caller left the list alone."""
    if share_with is None:
        return {}
    invited: Final = _shared_with(share_with)
    return {
        "shared_with": list(invited),
        "shared_with_user_ids": list(await _invited_user_ids(prisma_client, invited, viewer)),
    }


def _check_visibility(visibility: ArtifactVisibility, team_id: str | None, settings: ArtifactSettings) -> None:
    if visibility == ArtifactVisibility.PUBLIC and not settings.allow_public_links:
        raise ArtifactError("Public links are disabled on this gateway")
    if visibility == ArtifactVisibility.TEAM and team_id is None:
        raise ArtifactError("Team visibility needs an artifact published with a key that belongs to a team")


@dataclass(frozen=True, slots=True)
class _WithinTransaction:
    """Stands where a Prisma client does so a repository runs its statements inside an open transaction."""

    writer_db: object


async def _create(prisma_client: "PrismaClient", data: Mapping[str, object]) -> "prisma_models.LiteLLM_ArtifactTable":
    """Insert the row. A team artifact goes in under the team's advisory lock, the one ``/team/delete`` holds while
    it detaches the team's artifacts, and only while the team row is still there. Without that an insert landing
    after the delete would keep the team id, and a team later recreated under that id would open the page."""
    team_id: Final = data.get("team_id")
    if not isinstance(team_id, str):
        return await _table(prisma_client).create(data=data)
    async with prisma_client.tx() as tx:
        _ = await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
        if await tx.litellm_teamtable.find_unique(where={"team_id": team_id}) is None:
            raise ArtifactError("The team this key belongs to no longer exists")
        return await ArtifactRepository(_WithinTransaction(tx), use_writer=True).table.create(data=data)


async def _swap_page(
    table: TableActions["prisma_models.LiteLLM_ArtifactTable"],
    existing: "prisma_models.LiteLLM_ArtifactTable",
    data: Mapping[str, object],
) -> "prisma_models.LiteLLM_ArtifactTable | None":
    """Point the artifact at its new page only while it still holds the page this publish read. Two publishes
    that raced would otherwise both discard that one old page and leave the loser's upload behind for good."""
    swapped: Final = await table.update_many(
        where={"artifact_id": existing.artifact_id, "storage_url": existing.storage_url}, data=data
    )
    if not swapped and await table.find_unique(where={"artifact_id": existing.artifact_id}) is not None:
        raise ArtifactError("This artifact was republished at the same time. Publish again to replace that version.")
    return await table.find_unique(where={"artifact_id": existing.artifact_id})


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
    if existing is None and await table.count(where={"user_id": viewer.user_id}) >= settings.max_artifacts_per_user:
        raise ArtifactError(
            f"You already have {settings.max_artifacts_per_user} artifacts, the most this gateway allows per user. "
            "Delete one, or update an existing artifact by passing its artifact_id."
        )
    # An omitted visibility is left out of the write, so a republish that raced a sharing change cannot restore
    # the audience it read before uploading.
    fields: Final[Mapping[str, object]] = {
        "title": request.title,
        **({"visibility": visibility.value} if request.visibility is not None or existing is None else {}),
        **({"description": request.description} if request.description is not None else {}),
        **({"tags": list(_tags(request.tags))} if request.tags is not None else {}),
        **await _share_fields(prisma_client, request.share_with, viewer),
    }
    artifact_id: Final = existing.artifact_id if existing else str(uuid.uuid4())
    backend: Final = storage_backend_for(settings, prisma_client)
    storage_url: Final = await backend.upload_file(
        content, f"{artifact_id}.html", _HTML_CONTENT_TYPE, path_prefix=artifact_id, file_naming_strategy="uuid"
    )
    try:
        saved: Final = (
            await _swap_page(table, existing, {**fields, "storage_url": storage_url})
            if existing
            else await _create(
                prisma_client,
                {
                    **fields,
                    "artifact_id": artifact_id,
                    "user_id": viewer.user_id,
                    "team_id": team_id,
                    "storage_url": storage_url,
                },
            )
        )
    except Exception:
        if existing is None or storage_url != existing.storage_url:
            await _discard(storage_url, settings, prisma_client)
        raise
    if saved is None:
        if existing is None or storage_url != existing.storage_url:
            await _discard(storage_url, settings, prisma_client)
        raise ArtifactError(ARTIFACT_NOT_FOUND)
    if existing and storage_url != existing.storage_url:
        await _discard(existing.storage_url, settings, prisma_client)
    return _summary(saved, viewer)


async def list_artifacts(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    *,
    search: str | None = None,
    tag: str | None = None,
    visibility: ArtifactVisibility | None = None,
    offset: int = 0,
) -> ArtifactPage:
    """One page of the artifacts the viewer can open, newest first."""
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
        where={"AND": list(clauses)} if clauses else None,
        order=[{"updated_at": "desc"}, {"artifact_id": "asc"}],
        skip=max(offset, 0),
        take=MAX_LISTED_ARTIFACTS + 1,
    )
    return ArtifactPage(
        artifacts=tuple(
            _summary(row, viewer)
            for row in rows[:MAX_LISTED_ARTIFACTS]
            if can_view(row, viewer, allow_public_links=settings.allow_public_links)
        ),
        has_more=len(rows) > MAX_LISTED_ARTIFACTS,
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
            **await _share_fields(prisma_client, request.share_with, viewer),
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
    # The row may have been republished since it was read, so the page to discard is the one the delete removed.
    deleted: Final = await table.delete(where={"artifact_id": artifact_id})
    await _discard((deleted or existing).storage_url, settings, prisma_client)


_WITHDRAW_INVITES_SQL: Final = """
UPDATE "LiteLLM_ArtifactTable"
SET shared_with_user_ids = ARRAY(
    SELECT kept.user_id FROM unnest(shared_with_user_ids) WITH ORDINALITY AS kept(user_id, position)
    WHERE kept.user_id <> ALL($1::text[])
    ORDER BY kept.position
), shared_with = ARRAY(
    SELECT listed.email
    FROM unnest(shared_with, shared_with_user_ids) WITH ORDINALITY AS listed(email, user_id, position)
    WHERE listed.email IS NOT NULL AND listed.user_id <> ALL($1::text[])
    ORDER BY listed.position
)
WHERE shared_with_user_ids && $1::text[]
"""


async def forget_users(
    prisma_client: "PrismaClient", settings: ArtifactSettings | None, user_ids: Sequence[str]
) -> None:
    """Drop everything artifacts hold for deleted users. A user id can be reused by ``/user/new`` once the user is
    gone, so their artifacts are deleted and their invites withdrawn instead of passing to whoever recreates it."""
    if not user_ids:
        return
    table: Final = _table(prisma_client)
    for start in range(0, len(user_ids), IN_LIST_CHUNK_SIZE):
        batch = list(user_ids[start : start + IN_LIST_CHUNK_SIZE])
        owners = {"user_id": {"in": batch}}  # bounded-ok: one IN_LIST_CHUNK_SIZE batch of user ids
        while owned := await table.find_many(where=owners, take=MAX_LISTED_ARTIFACTS):
            artifact_ids = [row.artifact_id for row in owned]
            _ = await table.delete_many(
                where={"artifact_id": {"in": artifact_ids}}  # bounded-ok: at most MAX_LISTED_ARTIFACTS rows
            )
            for row in owned:
                if settings is not None or row.storage_url.startswith(LITELLM_DB_STORAGE_URL_PREFIX):
                    await _discard(row.storage_url, settings or ArtifactSettings(), prisma_client)
    # One statement filters both lists in place, so an invite the owner withdraws meanwhile is not written back.
    # The lists are written position for position, so the address dropped is the one the deleted id was resolved
    # from, whatever address any remaining recipient holds now.
    async with prisma_client.tx() as tx:
        _ = await tx.execute_raw(_WITHDRAW_INVITES_SQL, list(user_ids))


async def read_artifact_html(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> bytes | None:
    """The page bytes, or None when the artifact does not exist or the viewer may not open it. Storage is only
    touched after the access check passes."""
    row: Final = await _table(prisma_client).find_unique(where={"artifact_id": artifact_id})
    if row is None or not can_view(row, viewer, allow_public_links=settings.allow_public_links):
        return None
    return await _backend_holding(row.storage_url, settings, prisma_client).download_file(row.storage_url)
