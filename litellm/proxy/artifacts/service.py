"""Publish, list, read and delete artifacts: one metadata row in Postgres per artifact, the HTML in object storage."""

import asyncio
from collections.abc import Awaitable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias, TypeVar

import anyio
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
from litellm.constants import LITELLM_PROXY_ADMIN_NAME, UI_SESSION_TOKEN_TEAM_ID
from litellm.llms.base_llm.files.litellm_db_storage_backend import (
    LITELLM_DB_STORAGE_BACKEND_NAME,
    LITELLM_DB_STORAGE_URL_PREFIX,
    LiteLLMDbStorageBackend,
)
from litellm.llms.base_llm.files.s3_storage_backend import (
    S3_STORAGE_URL_PREFIX,
    S3StorageBackend,
    S3StorageSettings,
)
from litellm.llms.base_llm.files.storage_backend import BaseFileStorageBackend
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts.access import (
    ANONYMOUS,
    ArtifactAccessRow,
    ArtifactVisibility,
    Audience,
    Viewer,
    can_edit,
    can_view,
    listing_filter,
    owned_filter,
)
from litellm.proxy.management_helpers.access_group_team_sync import TEAM_ADVISORY_LOCK_SQL
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import ArtifactRepository
from litellm.repositories.user_repository import UserRepository

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

ARTIFACT_SETTINGS_KEY: Final = "artifact_settings"
ARTIFACT_NOT_FOUND: Final = "Artifact not found"
NO_IDENTITY: Final = (
    "Artifacts need a key that belongs to a gateway user. A key bound to a team works for a member of that team, "
    "and a key bound to no team has to be issued by its user or by a proxy admin."
)
# The MCP transport refuses request bodies over 4 MB, so a page has to fit one with room for JSON escaping.
MAX_ARTIFACT_BYTES: Final = 3 * 1024 * 1024
MAX_LISTED_ARTIFACTS: Final = 100
DEFAULT_MAX_ARTIFACTS_PER_USER: Final = 200
MAX_TAG_LENGTH: Final = 64
MAX_SEARCH_LENGTH: Final = 200
MAX_USER_ID_LENGTH: Final = 256
MAX_SHARE_RECIPIENTS: Final = 100
# Never text/html: if the bucket were ever reachable from a browser, the page would render there with none of the
# sandboxing the gateway serves it under.
_STORED_CONTENT_TYPE: Final = "application/octet-stream"
_DISCARD_CONCURRENCY: Final = 8
_DISCARD_DEADLINE_SECONDS: Final = 30.0
ListScope: TypeAlias = Literal["mine", "shared", "all"]
_UserId: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=MAX_USER_ID_LENGTH)]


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


@dataclass(frozen=True, slots=True)
class Refused:
    """A publish, share or delete the caller cannot do. The route or tool that asked turns it into its own kind of
    error. ``reason`` is safe to show the caller."""

    reason: str

    @property
    def not_found(self) -> bool:
        return self.reason == ARTIFACT_NOT_FOUND


NOT_FOUND: Final = Refused(ARTIFACT_NOT_FOUND)


class PublishRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    html: str = Field(min_length=1, max_length=MAX_ARTIFACT_BYTES)
    title: str = Field(min_length=1, max_length=200)
    artifact_id: str | None = None
    description: str | None = Field(default=None, max_length=1000)
    tags: tuple[Annotated[str, StringConstraints(max_length=MAX_TAG_LENGTH)], ...] | None = Field(
        default=None, max_length=20
    )
    visibility: ArtifactVisibility | None = None
    share_with: tuple[_UserId, ...] | None = Field(default=None, max_length=MAX_SHARE_RECIPIENTS)


class ArtifactSharingUpdate(BaseModel):
    """A change to who can open an artifact, made from the dashboard. The page itself is replaced by publishing."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    visibility: ArtifactVisibility | None = None
    share_with: tuple[_UserId, ...] | None = Field(default=None, max_length=MAX_SHARE_RECIPIENTS)


class ArtifactRecipient(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None


class ArtifactSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact_id: str
    title: str
    description: str | None
    tags: tuple[str, ...]
    visibility: ArtifactVisibility
    shared_with: tuple[ArtifactRecipient, ...]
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
    pages to object storage. A page in a bucket the gateway is no longer configured for cannot be reached."""
    if storage_url.startswith(LITELLM_DB_STORAGE_URL_PREFIX):
        return LiteLLMDbStorageBackend(prisma_client)
    object_storage: Final = "s3" if storage_url.startswith(S3_STORAGE_URL_PREFIX) else "azure_storage"
    if object_storage != settings.storage_backend:
        raise ValueError("The page is stored in a backend this gateway is no longer configured for")
    return storage_backend_for(settings, prisma_client)


async def _discard(storage_url: str, settings: ArtifactSettings, prisma_client: "PrismaClient") -> None:
    """Drop a page nothing points to any more. The metadata row is already correct, so a failure here only leaves
    an orphan object and must not fail the caller's request."""
    try:
        await _backend_holding(storage_url, settings, prisma_client).delete_file(storage_url)
    except Exception as error:  # noqa: BLE001  # any storage failure here only orphans an object
        verbose_proxy_logger.warning("Could not delete artifact object %s: %s", storage_url, error)


async def discard_pages(
    prisma_client: "PrismaClient", settings: ArtifactSettings | None, storage_urls: Sequence[str]
) -> None:
    """Drop the stored pages of rows that are already gone. With artifacts turned off only the pages in the
    database can be reached. A storage that hangs is given up on, so it cannot hold up the request that deleted
    the rows."""
    limit: Final = asyncio.Semaphore(_DISCARD_CONCURRENCY)

    async def discard(storage_url: str) -> None:
        async with limit:
            await _discard(storage_url, settings or ArtifactSettings(), prisma_client)

    reachable: Final = [
        url for url in storage_urls if settings is not None or url.startswith(LITELLM_DB_STORAGE_URL_PREFIX)
    ]
    if not reachable:
        return
    try:
        _ = await asyncio.wait_for(asyncio.gather(*(discard(url) for url in reachable)), _DISCARD_DEADLINE_SECONDS)
    except asyncio.TimeoutError:
        verbose_proxy_logger.warning("Gave up deleting %s artifact objects, storage is too slow", len(reachable))


async def audience_for(prisma_client: "PrismaClient", settings: ArtifactSettings) -> Audience:
    """``scope_user_search_to_org`` is how an admin says the gateway's organizations are kept apart. It decides
    who can open a page, so it is read from the primary on every call: the cached copy lives ten minutes in each
    worker and would keep sharing across organizations after an admin turned that off."""
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import ui_setting_from_primary

    organizations_kept_apart: Final = await ui_setting_from_primary(prisma_client, "scope_user_search_to_org") is True
    return Audience(public_links=settings.allow_public_links, everyone=not organizations_kept_apart)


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
    """A browser session. Teams and role are read from the user row on every call, so leaving a team, losing
    admin or being deleted takes effect on the next request."""
    if not user_id:
        return ANONYMOUS
    user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(user_id)
    if user is None or _deactivated(user):
        return ANONYMOUS
    return Viewer(
        user_id=user_id,
        team_ids=frozenset(user.teams),
        is_admin=user.user_role == LitellmUserRoles.PROXY_ADMIN.value,
        read_only=user.user_role in VIEW_ONLY_ROLES,
    )


async def key_speaks_for_its_user(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> bool:
    """Whether a key bound to no team was issued by its own user or by a proxy admin. Such a key reaches what is
    the user's alone, so one that somebody else minted for the user must not."""
    if key.created_by is None or key.created_by in (key.user_id, LITELLM_PROXY_ADMIN_NAME):
        return True
    creator: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(key.created_by)
    return creator is not None and creator.user_role == LitellmUserRoles.PROXY_ADMIN.value


async def viewer_for_key(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer:
    """An API key stands for its user inside the one team it is bound to and nowhere else, since that team's
    admins can issue or rotate it. A dashboard session key is bound to no real team. The user has to be a gateway
    user who is still in that team; the master key is the one identity that needs no user row."""
    if not key.user_id:
        return ANONYMOUS
    team_id: Final = None if key.team_id in (None, UI_SESSION_TOKEN_TEAM_ID) else key.team_id
    if team_id is None and not await key_speaks_for_its_user(prisma_client, key):
        return ANONYMOUS
    user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(key.user_id)
    if user is None and key.user_id != LITELLM_PROXY_ADMIN_NAME:
        return ANONYMOUS
    if user is not None and (_deactivated(user) or team_id not in (None, *user.teams)):
        return ANONYMOUS
    roles: Final = frozenset(
        {key.user_role.value if key.user_role is not None else None, user.user_role if user is not None else None}
    )
    return Viewer(
        user_id=key.user_id,
        team_ids=frozenset({team_id} if team_id else ()),
        is_admin=LitellmUserRoles.PROXY_ADMIN.value in roles,
        publish_team_id=team_id,
        read_only=not roles.isdisjoint(VIEW_ONLY_ROLES),
        key_bound=True,
    )


_USER_EMAILS_SQL: Final = 'SELECT user_id, user_email FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[])'


class _UserEmail(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None


_USER_EMAILS: Final = TypeAdapter(tuple[_UserEmail, ...])


def _recipients_shown_to(viewer: Viewer, rows: Sequence[ArtifactAccessRow]) -> Iterator[str]:
    for row in rows:
        if can_edit(row, viewer):
            yield from row.shared_with_user_ids


async def _emails_of(prisma_client: "PrismaClient", user_ids: Sequence[str]) -> Mapping[str, str | None]:
    if not user_ids:
        return MappingProxyType({})
    async with prisma_client.tx() as tx:
        users: Final = _USER_EMAILS.validate_python(await tx.query_raw(_USER_EMAILS_SQL, list(user_ids)))
    return MappingProxyType({user.user_id: user.user_email for user in users})


def _summary(
    row: "prisma_models.LiteLLM_ArtifactTable", viewer: Viewer, emails: Mapping[str, str | None]
) -> ArtifactSummary:
    editable: Final = can_edit(row, viewer)
    return ArtifactSummary(
        artifact_id=row.artifact_id,
        title=row.title,
        description=row.description,
        tags=tuple(row.tags),
        visibility=ArtifactVisibility(row.visibility),
        shared_with=tuple(
            ArtifactRecipient(user_id=user_id, user_email=emails.get(user_id)) for user_id in row.shared_with_user_ids
        )
        if editable
        else (),
        owner_user_id=row.user_id,
        team_id=row.team_id,
        updated_at=row.updated_at.isoformat() if row.updated_at else None,
        is_owner=row.user_id == viewer.user_id,
        can_edit=editable,
    )


async def _summaries(
    prisma_client: "PrismaClient", rows: Sequence["prisma_models.LiteLLM_ArtifactTable"], viewer: Viewer
) -> tuple[ArtifactSummary, ...]:
    """Recipients are listed only for someone who can edit the artifact, each with the email their account holds
    now, so the list always names the accounts that have access."""
    emails: Final = await _emails_of(prisma_client, sorted(frozenset(_recipients_shown_to(viewer, rows))))
    return tuple(_summary(row, viewer, emails) for row in rows)


_INVITABLE_USERS_SQL: Final = """
SELECT invited.user_id
FROM "LiteLLM_UserTable" AS invited
WHERE invited.user_id = ANY($1::text[])
  AND (
    $2::text IS NULL
    OR EXISTS (
      SELECT 1
      FROM "LiteLLM_OrganizationMembership" AS theirs
      JOIN "LiteLLM_OrganizationMembership" AS mine ON mine.organization_id = theirs.organization_id
      WHERE theirs.user_id = invited.user_id AND mine.user_id = $2
    )
  )
"""


class _InvitableUser(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str


_INVITABLE_USERS: Final = TypeAdapter(tuple[_InvitableUser, ...])


async def _invited_user_ids(
    prisma_client: "PrismaClient", user_ids: Sequence[str], viewer: Viewer, audience: Audience
) -> tuple[str, ...] | Refused:
    """An invite names an account by its user id, never by an email a user can set on their own profile. On a
    gateway that keeps organizations apart the invited user has to share one with the inviter, which is also who
    the dashboard's user search shows them. An id out of the inviter's reach is refused in the same words as one
    nobody holds, so an invite cannot be used to learn who has an account."""
    wanted: Final = tuple(dict.fromkeys(user_ids))
    if not wanted:
        return ()
    inviter_kept_to_own_orgs: Final = None if viewer.is_admin or audience.everyone else viewer.user_id
    async with prisma_client.tx() as tx:
        users: Final = _INVITABLE_USERS.validate_python(
            await tx.query_raw(_INVITABLE_USERS_SQL, list(wanted), inviter_kept_to_own_orgs)
        )
    invitable: Final = frozenset(user.user_id for user in users)
    refused: Final = [user_id for user_id in wanted if user_id not in invitable]
    return _not_invitable(refused) if refused else wanted


def _not_invitable(user_ids: Sequence[str]) -> Refused:
    return Refused(
        "share_with takes the user IDs of gateway users you can invite, and these are not: "
        + ", ".join(user_ids)
        + ". Pick people by name or email with Share on the dashboard's Artifacts tab."
    )


_USERS_HELD_SQL: Final = (
    'SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[]) ORDER BY user_id COLLATE "C" FOR KEY SHARE'
)


async def _held(tx: "Prisma", user_ids: Sequence[str]) -> frozenset[str]:
    """The users among these that still exist, with their rows held until the transaction ends. Whatever deletes
    a user locks the row first and cleans up its artifacts and invites after, so it either waits for this write
    and cleans it up too, or finishes first and the user is missing here. The rows are taken in the order a
    deletion takes them, so the two cannot deadlock."""
    wanted: Final = sorted(set(user_ids))
    if not wanted:
        return frozenset()
    held: Final = _INVITABLE_USERS.validate_python(await tx.query_raw(_USERS_HELD_SQL, wanted))
    return frozenset(user.user_id for user in held)


async def _invited_gone(tx: "Prisma", invited: Sequence[str] | None) -> Refused | None:
    """An invite list is checked before the page is stored and saved after it. An invited user deleted in between
    had their invites withdrawn before this one existed, and whoever is next given that user id would inherit it.
    So the write that saves the list holds the invited rows and is refused when one of them is gone."""
    return _missing(invited, await _held(tx, invited or ()))


def _missing(invited: Sequence[str] | None, held: frozenset[str]) -> Refused | None:
    gone: Final = [user_id for user_id in dict.fromkeys(invited or ()) if user_id not in held]
    return _not_invitable(gone) if gone else None


def _tags(tags: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({tag.strip().lower() for tag in tags if tag.strip()}))


async def _share_fields(
    prisma_client: "PrismaClient", share_with: Sequence[str] | None, viewer: Viewer, audience: Audience
) -> Mapping[str, object] | Refused:
    """The column a new invite list writes, or nothing when the caller left the list alone."""
    if share_with is None:
        return {}
    invited: Final = await _invited_user_ids(prisma_client, share_with, viewer, audience)
    return invited if isinstance(invited, Refused) else {"shared_with_user_ids": list(invited)}


def _sharing_refused(
    visibility: ArtifactVisibility, team_id: str | None, viewer: Viewer, audience: Audience
) -> Refused | None:
    if visibility == ArtifactVisibility.PUBLIC and not audience.public_links:
        return Refused("Public links are disabled on this gateway")
    if visibility == ArtifactVisibility.TEAM and team_id is None:
        return Refused("Team visibility needs an artifact published with a key that belongs to a team")
    if visibility == ArtifactVisibility.ORG and not (audience.everyone or viewer.is_admin):
        return Refused(
            "This gateway keeps its organizations separate, so only a proxy admin can share a page with every "
            "signed-in user. Share it with your team or invite people instead."
        )
    return None


def _visibility_change(
    requested: ArtifactVisibility | None, existing: ArtifactAccessRow, viewer: Viewer
) -> ArtifactVisibility | None:
    """The visibility this request sets, or None when it leaves sharing as it is. The dashboard's Share dialog
    and many agents send the current visibility back with every save. From anyone but a proxy admin that neither
    shares the page again nor withdraws what an admin shared, while an admin saving it has approved it."""
    if requested is None or (requested.value == existing.visibility and not viewer.is_admin):
        return None
    return requested


def _visibility_fields(visibility: ArtifactVisibility | None, viewer: Viewer) -> Mapping[str, object]:
    """``shared_by_admin`` records that a proxy admin was the one who shared the page with every signed-in user,
    which is what keeps it open on a gateway that keeps its organizations apart."""
    if visibility is None:
        return {}
    return {
        "visibility": visibility.value,
        "shared_by_admin": visibility == ArtifactVisibility.ORG and viewer.is_admin,
    }


@dataclass(frozen=True, slots=True)
class _WithinTransaction:
    """Stands where a Prisma client does so a repository runs its statements inside an open transaction."""

    writer_db: object


_OWNER_LOCK_SQL: Final = "SELECT pg_advisory_xact_lock(hashtext('artifact-owner:' || $1)) IS NULL AS locked"
_TEAM_STILL_THERE_SQL: Final = 'SELECT 1 AS found FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR KEY SHARE'


_Written = TypeVar("_Written")


async def _past_cancellation(write: Awaitable[_Written]) -> _Written:
    """Run a write to its end even when the caller cancels meanwhile. A page is stored and its row is saved in two
    steps, and a caller that could stop in between would leave a stored page that no limit counts and no one can
    delete."""
    with anyio.CancelScope(shield=True):
        return await write
    raise AssertionError("a shielded scope does not swallow what runs inside it")


def _quota_reached(settings: ArtifactSettings) -> Refused:
    return Refused(
        f"You already have {settings.max_artifacts_per_user} artifacts, the most this gateway allows. "
        "Delete one, or update an existing artifact by passing its artifact_id."
    )


async def _create(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    data: Mapping[str, object],
    invited: Sequence[str] | None,
) -> "prisma_models.LiteLLM_ArtifactTable | Refused":
    """Insert the row only while its team, its owner and the users it invites still exist, and hold those rows
    until the insert commits. Whatever deletes a team or a user locks that row first and then cleans up its
    artifacts, so it either waits for this insert and cleans it up too, or finishes first and this insert is
    refused. Otherwise the row would outlive them and open for whoever is later given that team id or user id.
    ``/team/delete`` detaches a team's artifacts before it reaches the team row, so the team's advisory lock it
    holds is taken here as well. The owner's advisory lock makes the count against the limit exact when one user
    publishes several pages at once."""
    team_id: Final = data.get("team_id")
    owner: Final = viewer.user_id
    assert owner is not None
    async with prisma_client.tx() as tx:
        if isinstance(team_id, str):
            _ = await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
            if not await tx.query_raw(_TEAM_STILL_THERE_SQL, team_id):
                return Refused("The team this key belongs to no longer exists")
        _ = await tx.query_raw(_OWNER_LOCK_SQL, owner)
        held: Final = await _held(tx, [owner, *(invited or ())])
        if owner != LITELLM_PROXY_ADMIN_NAME and owner not in held:
            return Refused("The user this key belongs to no longer exists")
        gone: Final = _missing(invited, held)
        if gone is not None:
            return gone
        table: Final = ArtifactRepository(_WithinTransaction(tx), use_writer=True).table
        if await table.count(where=owned_filter(viewer)) >= settings.max_artifacts_per_user:
            return _quota_reached(settings)
        return await table.create(data=data)


async def _stored(
    prisma_client: "PrismaClient", settings: ArtifactSettings, artifact_id: str, content: bytes
) -> str | Refused:
    try:
        return await storage_backend_for(settings, prisma_client).upload_file(
            content, f"{artifact_id}.html", _STORED_CONTENT_TYPE, path_prefix=artifact_id, file_naming_strategy="uuid"
        )
    except Exception as error:  # noqa: BLE001  # whatever the storage raised may name buckets or accounts
        verbose_proxy_logger.exception("Could not store artifact %s: %s", artifact_id, error)
        return Refused("The page could not be stored. Ask the gateway admin to check artifact storage.")


async def _replace_page(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    existing: "prisma_models.LiteLLM_ArtifactTable",
    fields: Mapping[str, object],
    new_page: str,
    invited: Sequence[str] | None,
) -> "prisma_models.LiteLLM_ArtifactTable | Refused":
    """Point the artifact at its new page only while it still holds the page this publish read, then drop that
    old page. Two publishes that raced would otherwise both discard the one old page and leave the loser's upload
    behind for good. An artifact deleted right after it took the new page is not found, and that delete has
    discarded the new page."""
    try:
        async with prisma_client.tx() as tx:
            gone: Final = await _invited_gone(tx, invited)
            swapped: Final = (
                0
                if gone is not None
                else await ArtifactRepository(_WithinTransaction(tx), use_writer=True).table.update_many(
                    where={"artifact_id": existing.artifact_id, "storage_url": existing.storage_url},
                    data={**fields, "storage_url": new_page},
                )
            )
    except BaseException:
        await _discard(new_page, settings, prisma_client)
        raise
    if gone is not None:
        await _discard(new_page, settings, prisma_client)
        return gone
    saved: Final = await _table(prisma_client).find_unique(where={"artifact_id": existing.artifact_id})
    if not swapped:
        await _discard(new_page, settings, prisma_client)
        return (
            Refused("This artifact was republished at the same time. Publish again to replace that version.")
            if saved is not None
            else NOT_FOUND
        )
    await _discard(existing.storage_url, settings, prisma_client)
    return saved if saved is not None else NOT_FOUND


def _written_fields(
    request: PublishRequest, visibility: Mapping[str, object], shared: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        "title": request.title,
        **visibility,
        **({"description": request.description} if request.description is not None else {}),
        **({"tags": list(_tags(request.tags))} if request.tags is not None else {}),
        **shared,
    }


async def _published(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    audience: Audience,
    request: PublishRequest,
    content: bytes,
) -> "prisma_models.LiteLLM_ArtifactTable | Refused":
    visibility: Final = request.visibility or ArtifactVisibility.PRIVATE
    refused: Final = _sharing_refused(visibility, viewer.publish_team_id, viewer, audience)
    if refused is not None:
        return refused
    if await _table(prisma_client).count(where=owned_filter(viewer)) >= settings.max_artifacts_per_user:
        return _quota_reached(settings)
    shared: Final = await _share_fields(prisma_client, request.share_with, viewer, audience)
    if isinstance(shared, Refused):
        return shared
    artifact_id: Final = str(uuid.uuid4())
    page: Final = await _stored(prisma_client, settings, artifact_id, content)
    if isinstance(page, Refused):
        return page
    row: Final = {
        **_written_fields(request, _visibility_fields(visibility, viewer), shared),
        "artifact_id": artifact_id,
        "user_id": viewer.user_id,
        "team_id": viewer.publish_team_id,
        "storage_url": page,
    }
    try:
        created: Final = await _create(prisma_client, settings, viewer, row, request.share_with)
    except BaseException:
        await _discard(page, settings, prisma_client)
        raise
    if isinstance(created, Refused):
        await _discard(page, settings, prisma_client)
    return created


async def _republished(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    audience: Audience,
    request: PublishRequest,
    content: bytes,
) -> "prisma_models.LiteLLM_ArtifactTable | Refused":
    """An omitted visibility is left out of the write, so a republish that raced a sharing change cannot restore
    the audience it read before uploading."""
    existing: Final = await _table(prisma_client).find_unique(where={"artifact_id": request.artifact_id})
    if existing is None or not can_edit(existing, viewer):
        return NOT_FOUND
    change: Final = _visibility_change(request.visibility, existing, viewer)
    refused: Final = None if change is None else _sharing_refused(change, existing.team_id, viewer, audience)
    if refused is not None:
        return refused
    shared: Final = await _share_fields(prisma_client, request.share_with, viewer, audience)
    if isinstance(shared, Refused):
        return shared
    page: Final = await _stored(prisma_client, settings, existing.artifact_id, content)
    if isinstance(page, Refused):
        return page
    return await _replace_page(
        prisma_client,
        settings,
        existing,
        _written_fields(request, _visibility_fields(change, viewer), shared),
        page,
        request.share_with,
    )


async def publish_artifact(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, request: PublishRequest
) -> ArtifactSummary | Refused:
    """Create an artifact, or replace the page of one the viewer owns when ``artifact_id`` is given. The owner and
    team come from the viewer, never from the request."""
    if viewer.user_id is None:
        return Refused(NO_IDENTITY)
    if viewer.read_only:
        return Refused("A view-only user cannot publish or change artifacts")
    content: Final = request.html.encode()
    if len(content) > MAX_ARTIFACT_BYTES:
        return Refused(f"Artifact HTML is larger than {MAX_ARTIFACT_BYTES} bytes")
    audience: Final = await audience_for(prisma_client, settings)
    saved: Final = await _past_cancellation(
        _republished(prisma_client, settings, viewer, audience, request, content)
        if request.artifact_id
        else _published(prisma_client, settings, viewer, audience, request, content)
    )
    return saved if isinstance(saved, Refused) else (await _summaries(prisma_client, [saved], viewer))[0]


def _scope_filter(viewer: Viewer, audience: Audience, scope: ListScope) -> Mapping[str, object] | None:
    if viewer.user_id is None:
        return listing_filter(viewer, audience)
    if scope == "mine":
        return owned_filter(viewer)
    access: Final = listing_filter(viewer, audience)
    if scope == "all":
        return access
    return {"AND": [*([access] if access is not None else []), {"NOT": owned_filter(viewer)}]}


async def list_artifacts(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    *,
    search: str | None = None,
    tag: str | None = None,
    visibility: ArtifactVisibility | None = None,
    offset: int = 0,
    scope: ListScope = "all",
) -> ArtifactPage:
    """One page of the artifacts the viewer can open, newest first: the ones they own, the ones other people
    shared with them, or both."""
    audience: Final = await audience_for(prisma_client, settings)
    reach: Final = _scope_filter(viewer, audience, scope)
    text: Final = search.strip() if search else ""
    wanted_tag: Final = tag.strip().lower() if tag else ""
    clauses: Final[tuple[Mapping[str, object], ...]] = (
        *([reach] if reach is not None else []),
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
    viewable: Final = [row for row in rows[:MAX_LISTED_ARTIFACTS] if can_view(row, viewer, audience)]
    return ArtifactPage(
        artifacts=await _summaries(prisma_client, viewable, viewer), has_more=len(rows) > MAX_LISTED_ARTIFACTS
    )


async def update_artifact(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    artifact_id: str,
    request: ArtifactSharingUpdate,
) -> ArtifactSummary | Refused:
    table: Final = _table(prisma_client)
    existing: Final = await table.find_unique(where={"artifact_id": artifact_id})
    if existing is None or not can_edit(existing, viewer):
        return NOT_FOUND
    audience: Final = await audience_for(prisma_client, settings)
    change: Final = _visibility_change(request.visibility, existing, viewer)
    refused: Final = None if change is None else _sharing_refused(change, existing.team_id, viewer, audience)
    if refused is not None:
        return refused
    shared: Final = await _share_fields(prisma_client, request.share_with, viewer, audience)
    if isinstance(shared, Refused):
        return shared
    async with prisma_client.tx() as tx:
        gone: Final = await _invited_gone(tx, request.share_with)
        if gone is not None:
            return gone
        updated: Final = await ArtifactRepository(_WithinTransaction(tx), use_writer=True).table.update(
            where={"artifact_id": artifact_id},
            data={**_visibility_fields(change, viewer), **shared},
        )
    return NOT_FOUND if updated is None else (await _summaries(prisma_client, [updated], viewer))[0]


async def _delete_row_then_page(
    prisma_client: "PrismaClient", settings: ArtifactSettings, existing: "prisma_models.LiteLLM_ArtifactTable"
) -> None:
    """The row may have been republished since it was read, so the page to discard is the one the delete removed."""
    deleted: Final = await _table(prisma_client).delete(where={"artifact_id": existing.artifact_id})
    await _discard((deleted or existing).storage_url, settings, prisma_client)


async def delete_artifact(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> Refused | None:
    table: Final = _table(prisma_client)
    existing: Final = await table.find_unique(where={"artifact_id": artifact_id})
    if existing is None or not can_edit(existing, viewer):
        return NOT_FOUND
    await _past_cancellation(_delete_row_then_page(prisma_client, settings, existing))
    return None


_DELETE_OWNED_SQL: Final = 'DELETE FROM "LiteLLM_ArtifactTable" WHERE user_id = ANY($1::text[]) RETURNING storage_url'
_WITHDRAW_INVITES_SQL: Final = """
UPDATE "LiteLLM_ArtifactTable"
SET shared_with_user_ids = ARRAY(
    SELECT kept.user_id FROM unnest(shared_with_user_ids) WITH ORDINALITY AS kept(user_id, position)
    WHERE kept.user_id <> ALL($1::text[])
    ORDER BY kept.position
)
WHERE shared_with_user_ids && $1::text[]
"""


class _DeletedPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    storage_url: str


_DELETED_PAGES: Final = TypeAdapter(tuple[_DeletedPage, ...])


async def forget_users(tx: "Prisma", user_ids: Sequence[str]) -> tuple[str, ...]:
    """Inside the transaction that deletes the users, and after it locked their rows, delete the artifacts they
    own and withdraw the invites made out to them. Returns the stored pages left to discard once it commits. A
    user id can be given to someone else by ``/user/new`` once the user is gone, and that person must start with
    nothing."""
    owners: Final = sorted(user_ids)
    if not owners:
        return ()
    deleted: Final = _DELETED_PAGES.validate_python(await tx.query_raw(_DELETE_OWNED_SQL, owners))
    _ = await tx.execute_raw(_WITHDRAW_INVITES_SQL, owners)
    return tuple(page.storage_url for page in deleted)


async def viewable_artifact(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> "prisma_models.LiteLLM_ArtifactTable | None":
    """The artifact, or None when it does not exist or the viewer may not open it."""
    row: Final = await _table(prisma_client).find_unique(where={"artifact_id": artifact_id})
    return row if row is not None and can_view(row, viewer, await audience_for(prisma_client, settings)) else None


async def stored_page(
    prisma_client: "PrismaClient", settings: ArtifactSettings, artifact: "prisma_models.LiteLLM_ArtifactTable"
) -> bytes:
    return await _backend_holding(artifact.storage_url, settings, prisma_client).download_file(artifact.storage_url)
