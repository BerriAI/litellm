"""Artifacts: HTML pages and Markdown documents an agent publishes through the gateway's MCP tools and people open in the dashboard.

Three rules keep this small. A key is its user, as everywhere else on the gateway, so whoever holds a user's key
can do what that user can. The database removes an artifact with its owner and an invite with its invited user,
through foreign keys. A page kept in S3 or Azure Blob that could not be deleted is logged and left behind."""

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from typing_extensions import ReadOnly, TypedDict, assert_never

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.llms.base_llm.files.litellm_db_storage_backend import LITELLM_DB_STORAGE_BACKEND_NAME
from litellm.llms.base_llm.files.s3_storage_backend import S3_STORAGE_URL_PREFIX, S3StorageBackend, S3StorageSettings
from litellm.llms.base_llm.files.storage_backend import BaseFileStorageBackend
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import limits
from litellm.proxy.artifacts.domains import ArtifactDomains
from litellm.proxy.artifacts.limits import UNLIMITED, Audience, Limit, Scope
from litellm.proxy.list_api.common import escape_like
from litellm.repositories.config_repository import CONFIG_PARAM_SHARED_LOCK_SQL
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.repeatable_read_transaction import (
    RepeatableReadConnection,
    RepeatableReadTransaction,
    repeatable_read_transaction,
    transaction_with_isolation,
)
from litellm.repositories.table_repositories import ArtifactCommentRepository, ArtifactRepository
from litellm.repositories.user_repository import UserRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

ARTIFACT_SETTINGS_KEY: Final = "artifact_settings"
ARTIFACT_CAPACITY_SETTING: Final = "artifact_max_per_user"
ARTIFACT_NOT_FOUND: Final = "Artifact not found"
NO_USER: Final = "Artifacts need a key that belongs to a gateway user"
# The MCP transport refuses request bodies over 4 MB, so a page has to fit one with room for JSON escaping.
MAX_ARTIFACT_BYTES: Final = 3 * 1024 * 1024
MAX_LISTED_ARTIFACTS: Final = 100
MAX_SHARE_RECIPIENTS: Final = 100
MAX_SHARE_CHANGES: Final = 10
_MATCHES_SHOWN: Final = 5
# Never text/html: a bucket that became reachable from a browser must not serve a page there.
_STORED_CONTENT_TYPE: Final = "application/octet-stream"
_WITH_SHARES: Final = {"owner": True, "shares": {"include": {"user": True}}}
_ARTIFACT_ID: Final = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_UserId: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=256)]


ArtifactBrowseScope: TypeAlias = Literal["accessible", "library", "shared", "explore", "manage"]
ArtifactListScope: TypeAlias = ArtifactBrowseScope | Literal["others"]


class DirectShare(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["direct"]


class TeamShare(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["team"]
    team_id: str
    team_alias: str | None


SharedVia: TypeAlias = Annotated[DirectShare | TeamShare, Field(discriminator="kind")]


class ArtifactVisibility(str, Enum):
    PRIVATE = "private"
    TEAM = "team"
    ORG = "org"
    EVERYONE = "everyone"
    PUBLIC = "public"


class ArtifactSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    viewer_domains: ArtifactDomains = ArtifactDomains()
    storage_backend: Literal["litellm_db", "s3", "azure_storage"] = LITELLM_DB_STORAGE_BACKEND_NAME
    s3_bucket_name: str | None = None
    s3_region_name: str | None = None
    s3_endpoint_url: str | None = None
    s3_path: str = "artifacts"
    allow_public_links: bool = False
    max_artifacts_per_user: int = Field(default=200, ge=1)

    @field_validator("max_artifacts_per_user", mode="before")
    @classmethod
    def _reject_boolean_capacity(cls, value: object) -> object:
        if value is True or value is False:
            raise ValueError("Artifact capacity must be a positive integer")
        return value

    @property
    def capacity_managed_by_config(self) -> bool:
        return "max_artifacts_per_user" in self.model_fields_set

    @model_validator(mode="after")
    def _s3_needs_bucket_and_region(self) -> "ArtifactSettings":
        if self.storage_backend == "s3" and not (self.s3_bucket_name and self.s3_region_name):
            raise ValueError("artifact_settings with storage_backend s3 needs s3_bucket_name and s3_region_name")
        return self


class ArtifactCapacity(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_artifacts_per_user: int
    managed_by_config: bool


class ArtifactCapacityUpdate(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifact_max_per_user: int = Field(strict=True, ge=1)


@dataclass(frozen=True, slots=True)
class Refused:
    """An artifact operation the caller cannot do. ``reason`` is safe to show the caller."""

    reason: str

    @property
    def not_found(self) -> bool:
        return self.reason == ARTIFACT_NOT_FOUND


NOT_FOUND: Final = Refused(ARTIFACT_NOT_FOUND)
MANAGE_REQUIRES_ADMIN: Final = Refused("Only a proxy admin can manage all artifacts")


ArtifactFormat: TypeAlias = Literal["html", "markdown"]


class ArtifactSource(BaseModel):
    """What was published, as written. ``format`` names the viewer that renders it."""

    model_config = ConfigDict(frozen=True)

    format: ArtifactFormat
    content: str


class PublishRequest(ArtifactSource):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    content: Annotated[str, StringConstraints(strip_whitespace=False, min_length=1, max_length=MAX_ARTIFACT_BYTES)]
    title: str = Field(min_length=1, max_length=200)
    artifact_id: str | None = None
    visibility: ArtifactVisibility | None = None
    share_with: tuple[_UserId, ...] | None = Field(default=None, max_length=MAX_SHARE_RECIPIENTS)

    @field_validator("content")
    @classmethod
    def _storable(cls, content: str) -> str:
        if not content.strip():
            raise ValueError("the page is blank")
        if "\x00" in content:
            raise ValueError("the page contains a NUL character")
        if len(content.encode()) > MAX_ARTIFACT_BYTES:
            raise ValueError(f"the page is larger than {MAX_ARTIFACT_BYTES} bytes")
        return content


class ArtifactSharingUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    expected_updated_at: datetime | None = None

    visibility: ArtifactVisibility | None = None
    share_with: tuple[_UserId, ...] | None = Field(default=None, max_length=MAX_SHARE_RECIPIENTS)


class ArtifactRecipient(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None


class Artifact(BaseModel):
    """``team_id``, ``shared_with``, ``max_audience`` and ``organization_id`` are filled only for someone who may
    change the sharing. ``max_audience`` is the widest audience an admin's limit allows this artifact, and None
    where no admin set one. ``organization_id`` is the organization an ``org`` share would reach."""

    model_config = ConfigDict(frozen=True)

    artifact_id: str
    title: str
    visibility: ArtifactVisibility
    owner_user_id: str
    owner_user_email: str | None = None
    team_id: str | None
    shared_with: tuple[ArtifactRecipient, ...]
    updated_at: str | None
    can_edit: bool
    shared_via: SharedVia | None = None
    in_explore: bool = False
    max_audience: Audience | None = None
    organization_id: str | None = None


class OpenedArtifact(Artifact):
    source: ArtifactSource
    content_hash: str
    viewer_policy: ArtifactDomains | None = None
    allow_public_links: bool = False
    allow_sharing_with_everyone: bool = False


class ArtifactPage(BaseModel):
    """``next_offset`` advances through the rows visible at selection time and is None after the last page."""

    model_config = ConfigDict(frozen=True)

    artifacts: tuple[Artifact, ...]
    has_more: bool
    next_offset: int | None = None


@dataclass(frozen=True, slots=True)
class Viewer:
    """Who is asking. ``key_team_id`` is the team of the key in use, which a newly published page belongs to."""

    user_id: str
    is_admin: bool = False
    team_ids: frozenset[str] = frozenset()
    key_team_id: str | None = None
    has_user_row: bool = True
    user_email: str | None = None
    organization_ids: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Sharing:
    """What the gateway's settings allow. ``everyone`` is off where an admin keeps organizations apart. For one
    artifact it also holds the admin's ``limit`` on its audience and the organization an ``org`` share reaches."""

    public_links: bool
    everyone: bool
    limit: Limit = UNLIMITED
    organization_id: str | None = None
    viewer_policy: ArtifactDomains | None = None

    @property
    def opens_public_links(self) -> bool:
        return self.public_links and self.limit.allows("public")

    @property
    def opens_to_everyone(self) -> bool:
        return self.everyone and self.limit.allows("everyone")


_SETTINGS_MAPPING: Final = TypeAdapter(dict[str, object])


def load_artifact_settings(general_settings: Mapping[str, object]) -> ArtifactSettings | None:
    """None when artifacts are off. Settings that do not validate also leave artifacts off, never half-configured."""
    if general_settings.get("artifacts_enabled") is not True:
        return None
    if ARTIFACT_SETTINGS_KEY not in general_settings:
        return ArtifactSettings()
    try:
        raw: Final = _SETTINGS_MAPPING.validate_python(general_settings[ARTIFACT_SETTINGS_KEY])
        if "viewer_domains" in raw:
            verbose_proxy_logger.error(
                "Set allowed_link_domains, allowed_image_domains, and allowed_data_origins directly under artifact_settings"
            )
            return None
        domains: Final = {key: value for key, value in raw.items() if key in ArtifactDomains.model_fields}
        settings: Final = {key: value for key, value in raw.items() if key not in domains}
        return ArtifactSettings.model_validate({**settings, "viewer_domains": domains})
    except ValidationError as error:
        # Without the rejected values: a credential pasted into the wrong setting must not reach the log.
        problems: Final = error.errors(include_input=False, include_context=False, include_url=False)
        verbose_proxy_logger.error("Ignoring invalid %s, artifacts stay disabled: %s", ARTIFACT_SETTINGS_KEY, problems)
        return None


class ArtifactSettingsError(Enum):
    DISABLED = "artifacts_disabled"
    DISABLED_BY_CONFIG = "artifacts_disabled_by_config"
    INVALID = "invalid_artifact_settings"
    UNAVAILABLE = "artifact_settings_unavailable"

    @property
    def message(self) -> str:
        if self is ArtifactSettingsError.UNAVAILABLE:
            return "Unable to verify gateway settings. Please retry."
        if self is ArtifactSettingsError.INVALID:
            return "Ask your gateway admin to check the Artifacts configuration."
        return "Artifacts are not enabled on your gateway. Ask your gateway admin to turn them on."


def artifacts_disabled_by_config(config: Mapping[str, object]) -> bool:
    return _set_by_config(config) and config.get("artifacts_enabled") is not True


def _set_by_config(config: Mapping[str, object]) -> bool:
    from litellm.proxy.config_resolvers import SettingsStore

    if isinstance(config, SettingsStore):
        return config.owned_by_config("artifacts_enabled")
    return "artifacts_enabled" in config


async def resolve_artifact_settings(
    prisma_client: "PrismaClient", config: Mapping[str, object]
) -> ArtifactSettings | ArtifactSettingsError:
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import ui_setting_from_primary

    if artifacts_disabled_by_config(config):
        return ArtifactSettingsError.DISABLED_BY_CONFIG
    if not _set_by_config(config):
        try:
            enabled: Final = await ui_setting_from_primary(prisma_client, "artifacts_enabled")
        except Exception:  # noqa: BLE001  # database errors can contain private connection details
            return ArtifactSettingsError.UNAVAILABLE
        if enabled is not True:
            return ArtifactSettingsError.DISABLED
    return load_artifact_settings({**config, "artifacts_enabled": True}) or ArtifactSettingsError.INVALID


async def viewer_for(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer | None:
    if not key.user_id:
        return None
    user: Final = await UserRepository(prisma_client, use_writer=True).find_by_id(key.user_id)
    return Viewer(
        user_id=key.user_id,
        user_email=user.user_email if user is not None else None,
        is_admin=key.user_role == LitellmUserRoles.PROXY_ADMIN,
        team_ids=frozenset(user.teams) if user is not None else frozenset(),
        key_team_id=None if key.team_id in (None, UI_SESSION_TOKEN_TEAM_ID) else key.team_id,
        has_user_row=user is not None,
        organization_ids=(
            await limits.organization_ids_of(prisma_client, key.user_id) if user is not None else frozenset()
        ),
    )


async def sharing_for(prisma_client: "PrismaClient", settings: ArtifactSettings) -> Sharing:
    """``scope_user_search_to_org`` is how an admin says the gateway's organizations are kept apart. It decides
    who can open a page, so it is read from the primary and not from the ten-minute settings cache."""
    return _sharing_with_defaults(settings, await _saved_artifact_settings(prisma_client))


async def _saved_artifact_settings(prisma_client: "PrismaClient | _OpenTransaction") -> Mapping[str, JsonValue]:
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import ui_settings_from_primary

    return await ui_settings_from_primary(prisma_client)


def _sharing_with_defaults(settings: ArtifactSettings, stored: Mapping[str, JsonValue]) -> Sharing:
    return Sharing(
        public_links=settings.allow_public_links,
        everyone=stored.get("scope_user_search_to_org") is not True,
        viewer_policy=settings.viewer_domains.with_saved_defaults(stored),
    )


def _capacity_with_default(settings: ArtifactSettings, stored: Mapping[str, JsonValue]) -> ArtifactCapacity:
    saved: Final = stored.get(ARTIFACT_CAPACITY_SETTING)
    return ArtifactCapacity(
        max_artifacts_per_user=(
            saved
            if not settings.capacity_managed_by_config and type(saved) is int and saved > 0
            else settings.max_artifacts_per_user
        ),
        managed_by_config=settings.capacity_managed_by_config,
    )


async def sharing_and_capacity_for(
    prisma_client: "PrismaClient", settings: ArtifactSettings
) -> tuple[Sharing, ArtifactCapacity]:
    stored: Final = await _saved_artifact_settings(prisma_client)
    return _sharing_with_defaults(settings, stored), _capacity_with_default(settings, stored)


async def _within_limits(
    prisma_client: "PrismaClient | limits.ListingSnapshot",
    gateway: Sharing,
    pages: Sequence[tuple[str | None, str, str | None]],
) -> tuple[Sharing, ...]:
    """What may be shared for each page, given as its artifact id (None for one not published yet), its owner
    and its team: the gateway's settings with the limit that applies to that page."""
    if not pages:
        return ()
    organizations: Final = await limits.organizations_of(
        prisma_client, tuple({(user_id, team_id) for _, user_id, team_id in pages})
    )
    scopes: Final = tuple(
        Scope(user_id, team_id, organizations[(user_id, team_id)], artifact_id)
        for artifact_id, user_id, team_id in pages
    )
    stored: Final = await limits.stored_limits(prisma_client)
    return tuple(
        replace(gateway, limit=limits.limit_of(scope, stored), organization_id=scope.organization_id)
        for scope in scopes
    )


def _table(
    prisma_client: "PrismaClient | limits.ListingSnapshot",
) -> TableActions["prisma_models.LiteLLM_ArtifactTable"]:
    return ArtifactRepository(prisma_client, use_writer=True).table


async def _found(
    prisma_client: "PrismaClient", artifact_id: str, include: Mapping[str, object] = _WITH_SHARES
) -> "prisma_models.LiteLLM_ArtifactTable | None":
    """The artifact row, without its page unless ``include`` asks for it. An id the gateway could not have
    issued is not looked up, so a caller cannot send the database text it rejects."""
    if _ARTIFACT_ID.fullmatch(artifact_id) is None:
        return None
    return await _table(prisma_client).find_unique(where={"artifact_id": artifact_id}, include=include)


def can_edit(row: "prisma_models.LiteLLM_ArtifactTable", viewer: Viewer) -> bool:
    return viewer.is_admin or row.user_id == viewer.user_id


def _shared_via(row: "prisma_models.LiteLLM_ArtifactTable", viewer: Viewer, sharing: Sharing) -> SharedVia | None:
    if sharing.limit.allows("users") and any(share.user_id == viewer.user_id for share in row.shares or ()):
        return DirectShare(kind="direct")
    if row.team_id is None or row.visibility != ArtifactVisibility.TEAM:
        return None
    if row.team_id in viewer.team_ids and sharing.limit.allows("team"):
        return TeamShare(kind="team", team_id=row.team_id, team_alias=row.team.team_alias if row.team else None)
    return None


def _in_explore(visibility: str, sharing: Sharing) -> bool:
    return visibility == ArtifactVisibility.EVERYONE and sharing.opens_to_everyone


class _AudienceFields(TypedDict):
    in_explore: ReadOnly[bool]
    max_audience: ReadOnly[Audience | None]
    organization_id: ReadOnly[str | None]


def _audience_fields(visibility: str, sharing: Sharing | None, *, editable: bool) -> _AudienceFields:
    limited: Final = sharing if editable else None
    return {
        "in_explore": sharing is not None and _in_explore(visibility, sharing),
        "max_audience": limited.limit.max_audience if limited is not None and limited.limit.level is not None else None,
        "organization_id": limited.organization_id if limited is not None else None,
    }


def can_view(row: "prisma_models.LiteLLM_ArtifactTable", viewer: Viewer | None, sharing: Sharing) -> bool:
    if sharing.opens_public_links and row.visibility == ArtifactVisibility.PUBLIC:
        return True
    if viewer is None:
        return False
    if can_edit(row, viewer) or _shared_via(row, viewer, sharing) or _in_explore(row.visibility, sharing):
        return True
    return (
        row.visibility == ArtifactVisibility.ORG
        and sharing.limit.allows("org")
        and sharing.organization_id in viewer.organization_ids
    )


@dataclass(frozen=True, slots=True)
class _ListPolicy:
    where: Mapping[str, object]
    admits: Callable[["prisma_models.LiteLLM_ArtifactTable", Viewer, Sharing], bool] = can_view
    page_size: int = field(default_factory=lambda: MAX_LISTED_ARTIFACTS)
    sort_field: Literal["updated_at", "created_at"] = "updated_at"
    include_team: bool = True
    enabled: bool = True


def _in_library(row: "prisma_models.LiteLLM_ArtifactTable", viewer: Viewer, sharing: Sharing) -> bool:
    return row.user_id == viewer.user_id or _shared_via(row, viewer, sharing) is not None


def _listed_for(
    viewer: Viewer, sharing: Sharing, scope: ArtifactListScope, stored: Sequence[limits.StoredLimit] = ()
) -> _ListPolicy | Refused:
    own: Final = {"user_id": viewer.user_id}
    others: Final = {"user_id": {"not": viewer.user_id}}
    invited: Final = limits.list_grant({"shares": {"some": {"user_id": viewer.user_id}}}, "users", stored)
    team: Final = limits.list_grant(
        # bounded-ok: the teams on one user row
        {"visibility": ArtifactVisibility.TEAM.value, "team_id": {"in": sorted(viewer.team_ids)}},
        "team",
        stored,
    )
    everyone: Final = limits.list_grant({"visibility": ArtifactVisibility.EVERYONE.value}, "everyone", stored)
    discoverable: Final = [invited, team, *([everyone] if sharing.everyone else [])]
    match scope:
        case "library":
            return _ListPolicy({"OR": [own, invited, team]}, admits=_in_library)
        case "shared":
            return _ListPolicy({**others, "OR": [invited, team]}, admits=_in_library)
        case "explore":
            return _ListPolicy(
                everyone,
                admits=lambda row, _, sharing: _in_explore(row.visibility, sharing),
                page_size=12,
                sort_field="created_at",
                include_team=False,
                enabled=sharing.everyone,
            )
        case "manage":
            return _ListPolicy({}) if viewer.is_admin else MANAGE_REQUIRES_ADMIN
        case "others":
            return _ListPolicy(others if viewer.is_admin else {**others, "OR": discoverable})
        case "accessible":
            return _ListPolicy({} if viewer.is_admin else {"OR": [own, *discoverable]})
        case _:
            assert_never(scope)


def _as_artifact(
    row: "prisma_models.LiteLLM_ArtifactTable",
    viewer: Viewer | None,
    sharing: Sharing | None = None,
    *,
    shared_via: SharedVia | None = None,
) -> Artifact:
    editable: Final = viewer is not None and can_edit(row, viewer)
    return Artifact(
        artifact_id=row.artifact_id,
        title=row.title,
        visibility=ArtifactVisibility(row.visibility),
        owner_user_id=row.user_id,
        owner_user_email=row.owner.user_email if row.owner else None,
        team_id=row.team_id if editable else None,
        shared_with=tuple(
            ArtifactRecipient(user_id=share.user_id, user_email=share.user.user_email if share.user else None)
            for share in (row.shares or ())
            if editable
        ),
        updated_at=row.updated_at.isoformat() if row.updated_at else None,
        can_edit=editable,
        shared_via=shared_via,
        **_audience_fields(row.visibility, sharing, editable=editable),
    )


@lru_cache(maxsize=1)
def _azure_backend() -> BaseFileStorageBackend:
    from litellm.llms.base_llm.files.storage_backend_factory import get_storage_backend

    return get_storage_backend("azure_storage")


def _object_storage(settings: ArtifactSettings) -> BaseFileStorageBackend:
    if settings.storage_backend != "s3":
        return _azure_backend()
    assert settings.s3_bucket_name is not None and settings.s3_region_name is not None
    return S3StorageBackend(
        S3StorageSettings(
            bucket=settings.s3_bucket_name,
            region=settings.s3_region_name,
            endpoint_url=settings.s3_endpoint_url,
            prefix=settings.s3_path,
        )
    )


def _storage_holding(storage_url: str, settings: ArtifactSettings) -> BaseFileStorageBackend:
    held_in: Final = "s3" if storage_url.startswith(S3_STORAGE_URL_PREFIX) else "azure_storage"
    if held_in != settings.storage_backend:
        raise ValueError("The page is stored in a backend this gateway is no longer configured for")
    return _object_storage(settings)


async def _stored(
    settings: ArtifactSettings, artifact_id: str, source: ArtifactSource, *, replacing: bool
) -> Mapping[str, object] | Refused:
    """What to write so the artifact holds this source: its format on the row, and its content in the page row in
    Postgres or in object storage. ``replacing`` clears the page row an earlier version left."""
    cleared: Final[Mapping[str, object]] = {"deleteMany": {}} if replacing else {}
    if settings.storage_backend == LITELLM_DB_STORAGE_BACKEND_NAME:
        page: Final = {"content": source.content}
        return {"format": source.format, "storage_url": None, "pages": {**cleared, "create": [page]}}
    try:
        storage_url: Final = await _object_storage(settings).upload_file(
            source.content.encode(),
            f"{artifact_id}.{source.format}",
            _STORED_CONTENT_TYPE,
            path_prefix="artifacts" if settings.storage_backend == "azure_storage" else artifact_id,
            file_naming_strategy="uuid",
        )
    except Exception as error:  # noqa: BLE001  # whatever the storage raised may name buckets or accounts
        verbose_proxy_logger.exception("Could not store artifact %s: %s", artifact_id, error)
        return Refused("The page could not be stored. Ask the gateway admin to check artifact storage.")
    return {"format": source.format, "storage_url": storage_url, **({"pages": cleared} if replacing else {})}


async def _discard(storage_url: str | None, settings: ArtifactSettings) -> None:
    if storage_url is None:
        return
    try:
        await _storage_holding(storage_url, settings).delete_file(storage_url)
    except Exception as error:  # noqa: BLE001  # the row is already right, so this only leaves an object behind
        verbose_proxy_logger.warning("Could not delete artifact object %s: %s", storage_url, error)


_WITH_PAGE: Final = {**_WITH_SHARES, "pages": True}


_AUDIENCE_NEEDED: Final[Mapping[ArtifactVisibility, Audience]] = {
    ArtifactVisibility.PRIVATE: "none",
    ArtifactVisibility.TEAM: "team",
    ArtifactVisibility.ORG: "org",
    ArtifactVisibility.EVERYONE: "everyone",
    ArtifactVisibility.PUBLIC: "public",
}
_WIDEST: Final[Mapping[Audience, str]] = {
    "none": "An admin has turned sharing off for this page",
    "users": "An admin allows this page to be shared with invited people only",
    "team": "An admin allows this page to be shared with invited people and its team at most",
    "org": "An admin allows this page to be shared with its organization at most",
    "everyone": "An admin allows this page to be shared with signed-in users only",
    "public": "An admin allows this page to be shared with anyone",
}
_SET_FOR: Final[Mapping[limits.LimitLevel, str]] = {
    "gateway": "the whole gateway",
    "organization": "its organization",
    "team": "its team",
    "user": "its owner",
    "artifact": "this page",
}


def _over_limit(limit: Limit) -> Refused:
    where: Final = f" The limit is set for {_SET_FOR[limit.level]}." if limit.level is not None else ""
    return Refused(f"{_WIDEST[limit.max_audience]}.{where}")


def _visibility_refused(visibility: ArtifactVisibility, team_id: str | None, sharing: Sharing) -> Refused | None:
    if not sharing.limit.allows(_AUDIENCE_NEEDED[visibility]):
        return _over_limit(sharing.limit)
    if visibility == ArtifactVisibility.ORG and sharing.organization_id is None:
        return Refused(
            "Sharing with an organization needs an artifact published with a key of a team that is in one, or an "
            "owner who belongs to exactly one organization"
        )
    if visibility == ArtifactVisibility.PUBLIC and not sharing.public_links:
        return Refused("Public links are disabled on this gateway")
    if visibility == ArtifactVisibility.TEAM and team_id is None:
        return Refused("Team sharing needs an artifact published with a key that belongs to a team")
    if visibility == ArtifactVisibility.EVERYONE and not sharing.everyone:
        return Refused(
            "This gateway keeps its organizations separate, so a page cannot be shared with every signed-in user. "
            "Share it with your team or invite people instead."
        )
    return None


_INVITABLE_SQL: Final = """
SELECT invited.user_id, invited.user_email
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


_INVITABLE: Final = TypeAdapter(tuple[ArtifactRecipient, ...])
_INVALID_INVITES: Final = Refused(
    "One or more share_with entries are not gateway users you can invite. "
    "Pick people by name or email with Share on the dashboard's Artifacts tab."
)


async def _invited(
    prisma_client: "PrismaClient",
    user_ids: Sequence[str] | None,
    viewer: Viewer,
    sharing: Sharing,
    already: "prisma_models.LiteLLM_ArtifactTable | None" = None,
) -> tuple[ArtifactRecipient, ...] | Refused | None:
    """The users to invite, or None when the caller left the invites alone. Where organizations are kept apart an
    invited user has to share one with the inviter, and one who does not is refused in the same words as an id
    nobody holds, so an invite cannot be used to learn who has an account. A limit that allows no invites refuses
    a new one and lets a save send back the people ``already`` invited, as the Share dialog does on every save."""
    if user_ids is None:
        return None
    wanted: Final = tuple(user_id for user_id in dict.fromkeys(user_ids) if user_id != viewer.user_id)
    if not wanted:
        return ()
    held: Final = frozenset(share.user_id for share in (already.shares if already is not None else None) or ())
    if not sharing.limit.allows("users") and any(user_id not in held for user_id in wanted):
        return _over_limit(sharing.limit)
    within_own_orgs: Final = None if viewer.is_admin or sharing.everyone else viewer.user_id
    async with prisma_client.tx() as tx:
        found: Final = _INVITABLE.validate_python(await tx.query_raw(_INVITABLE_SQL, list(wanted), within_own_orgs))
    by_id: Final = {user.user_id: user for user in found}
    if any(user_id not in by_id for user_id in wanted):
        return _INVALID_INVITES
    return tuple(by_id[user_id] for user_id in wanted)


_NAMED_SQL: Final = """
SELECT invited.user_id, invited.user_email
FROM "LiteLLM_UserTable" AS invited
WHERE ({named})
  AND invited.user_id <> $3
  AND (
    $2::text IS NULL
    OR EXISTS (
      SELECT 1
      FROM "LiteLLM_OrganizationMembership" AS theirs
      JOIN "LiteLLM_OrganizationMembership" AS mine ON mine.organization_id = theirs.organization_id
      WHERE theirs.user_id = invited.user_id AND mine.user_id = $2
    )
  )
ORDER BY invited.user_id
LIMIT $4::int
"""
_EXACTLY_NAMED_SQL: Final = _NAMED_SQL.format(named="invited.user_id = $1 OR lower(invited.user_email) = lower($1)")
_PARTLY_NAMED_SQL: Final = _NAMED_SQL.format(named="invited.user_id ILIKE $1 OR invited.user_email ILIKE $1")


class _Match(ArtifactRecipient):
    exact: bool


def _matches(people: Sequence[ArtifactRecipient], *, exact: bool) -> tuple[_Match, ...]:
    return tuple(_Match(user_id=person.user_id, user_email=person.user_email, exact=exact) for person in people)


async def _in_directory(
    prisma_client: "PrismaClient", names: Sequence[str], viewer: Viewer, sharing: Sharing, *, suggest_recipients: bool
) -> tuple[tuple[_Match, ...], ...]:
    """For each name, the people whose exact email address or user id it is among those the viewer may invite,
    or else the people it is part of. The exact lookup runs on indexes, and the user table is only searched for a
    name that is nobody's. The rule for who may be invited matches ``_invited``, so a name never reveals a user an
    invite by id would refuse."""
    among: Final = (None if viewer.is_admin or sharing.everyone else viewer.user_id, viewer.user_id, _MATCHES_SHOWN + 1)

    async with prisma_client.tx() as tx:

        async def matching(name: str) -> tuple[_Match, ...]:
            exactly: Final = _INVITABLE.validate_python(await tx.query_raw(_EXACTLY_NAMED_SQL, name, *among))
            if not suggest_recipients:
                return _matches(exactly, exact=True) if len(exactly) == 1 else ()
            if exactly:
                return _matches(exactly, exact=True)
            pattern: Final = f"%{escape_like(name)}%"
            partly: Final = _INVITABLE.validate_python(await tx.query_raw(_PARTLY_NAMED_SQL, pattern, *among))
            return _matches(partly, exact=False)

        return tuple([await matching(name) for name in names])


def _among(name: str, people: Sequence[ArtifactRecipient]) -> tuple[_Match, ...]:
    """The invited people a name is or could be, by the rule ``_in_directory`` follows: ``lower`` and never
    ``casefold``, which would take strasse@ as the address straße@."""
    wanted: Final = name.lower()
    exactly: Final = tuple(
        person for person in people if name == person.user_id or wanted == (person.user_email or "").lower()
    )
    if exactly:
        return _matches(exactly, exact=True)
    return _matches(
        [
            person
            for person in people
            if wanted in person.user_id.lower() or wanted in (person.user_email or "").lower()
        ],
        exact=False,
    )


def _is_invited(name: str, people: Sequence[ArtifactRecipient]) -> bool:
    return any(match.exact for match in _among(name, people))


def _described(people: Sequence[ArtifactRecipient]) -> str:
    shown: Final = ", ".join(
        f"{person.user_email or 'no email'} (user ID {person.user_id})" for person in people[:_MATCHES_SHOWN]
    )
    return shown + (", and others" if len(people) > _MATCHES_SHOWN else "")


def _meant(name: str, matches: Sequence[_Match], when_nobody: str) -> ArtifactRecipient | Refused:
    """The person whose email address or user id the name is exactly. A name that is only part of one picks
    nobody, even when it could be just one person: the people it could be are named back, so a page is never
    shared with, or closed to, someone on a guess."""
    match tuple(match for match in matches if match.exact):
        case (only,):
            return ArtifactRecipient(user_id=only.user_id, user_email=only.user_email)
        case ():
            if not matches:
                return Refused(f"'{name}' {when_nobody}.")
            return Refused(
                f"'{name}' is not an exact email address or user ID. It could be {_described(matches)}. Ask the "
                "user which person they mean, then call again with that person's exact email address or user ID."
            )
        case several:
            return Refused(
                f"'{name}' is the email address or user ID of several people: {_described(several)}. Ask the "
                "user which person they mean, then call again with that person's user ID."
            )


def _named(
    names: Sequence[str], matched: Sequence[Sequence[_Match]], when_nobody: str
) -> tuple[ArtifactRecipient, ...] | Refused:
    people: Final = tuple(_meant(name, matches, when_nobody) for name, matches in zip(names, matched, strict=True))
    unclear: Final = tuple(person.reason for person in people if isinstance(person, Refused))
    if unclear:
        return Refused(" ".join(unclear))
    return tuple(dict.fromkeys(person for person in people if not isinstance(person, Refused)))


_TOO_MANY_RECIPIENTS: Final = Refused(f"An artifact can be shared with at most {MAX_SHARE_RECIPIENTS} people.")


@dataclass(frozen=True, slots=True)
class _InviteChange:
    """People to add to and remove from an artifact's invites, leaving the rest as they are."""

    add: tuple[ArtifactRecipient, ...]
    remove: frozenset[str]

    def applied_to(self, current: Sequence[ArtifactRecipient]) -> tuple[ArtifactRecipient, ...] | Refused:
        kept: Final = tuple(person for person in current if person.user_id not in self.remove)
        held: Final = frozenset(person.user_id for person in kept)
        after: Final = (*kept, *(person for person in self.add if person.user_id not in held))
        return after if len(after) <= MAX_SHARE_RECIPIENTS else _TOO_MANY_RECIPIENTS


def _share_rows(invited: Sequence[ArtifactRecipient]) -> Sequence[Mapping[str, str]]:
    return [{"user_id": user.user_id} for user in invited]


@dataclass(frozen=True, slots=True)
class _OpenTransaction:
    db: object

    @property
    def writer_db(self) -> object:
        return self.db


@dataclass(frozen=True, slots=True)
class _Updated:
    row: "prisma_models.LiteLLM_ArtifactTable"
    replaced_storage_url: str | None


class _LockedArtifact(BaseModel):
    model_config = ConfigDict(frozen=True)

    updated_at: datetime

    storage_url: str | None


_LOCKED_ARTIFACT: Final = TypeAdapter(tuple[_LockedArtifact, ...])
_OWNER_LOCK_SQL: Final = 'SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = $1 FOR NO KEY UPDATE'
_ARTIFACT_LOCK_SQL: Final = (
    'SELECT storage_url, updated_at FROM "LiteLLM_ArtifactTable" WHERE artifact_id = $1 FOR UPDATE'
)
STALE_ARTIFACT: Final = Refused("This artifact changed. Reopen it and try again.")
_GONE: Final = Refused("The owner, the team or an invited user no longer exists. Check them and try again.")


def _at_limit(limit: int) -> Refused:
    return Refused(
        f"You already have {limit} artifacts, the most this gateway allows. "
        "Delete one, or update an existing artifact by passing its artifact_id."
    )


async def _locked_capacity(tx: RepeatableReadTransaction, settings: ArtifactSettings) -> int:
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UI_SETTINGS_ID

    if settings.capacity_managed_by_config:
        return settings.max_artifacts_per_user
    await tx.query_raw(CONFIG_PARAM_SHARED_LOCK_SQL, UI_SETTINGS_ID)
    saved: Final = await _saved_artifact_settings(_OpenTransaction(tx))
    return _capacity_with_default(settings, saved).max_artifacts_per_user


async def _created(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    fields: Mapping[str, object],
    invited: Sequence[ArtifactRecipient] | None,
) -> "prisma_models.LiteLLM_ArtifactTable | Refused":
    """One write for a new artifact, its page and its invites. The owner's row is locked first, so one user's
    publishes land one at a time. A shared settings lock orders the capacity check against admin writes."""
    from prisma.errors import ForeignKeyViolationError

    invites: Final = {"shares": {"create": _share_rows(invited)}} if invited else {}
    writer: Final = require_attributes(prisma_client.writer_db, RepeatableReadConnection, "_copy")
    try:
        async with transaction_with_isolation(
            writer, max_wait=timedelta(seconds=2), timeout=timedelta(seconds=5), isolation_level="ReadCommitted"
        ) as tx:
            table: Final = ArtifactRepository(_OpenTransaction(tx)).table
            _ = await tx.query_raw(_OWNER_LOCK_SQL, fields["user_id"])
            limit: Final = await _locked_capacity(tx, settings)
            if await table.count(where={"user_id": fields["user_id"]}) >= limit:
                return _at_limit(limit)
            return await table.create(data={**fields, **invites}, include=_WITH_SHARES)
    except ForeignKeyViolationError:
        return _GONE


async def _invites_after(
    table: TableActions["prisma_models.LiteLLM_ArtifactTable"], artifact_id: str, change: _InviteChange
) -> tuple[ArtifactRecipient, ...] | Refused:
    row: Final = await table.find_unique(where={"artifact_id": artifact_id}, include=_WITH_SHARES)
    shares: Final = (row.shares if row is not None else None) or ()
    return change.applied_to(tuple(ArtifactRecipient(user_id=share.user_id, user_email=None) for share in shares))


async def _updated(
    prisma_client: "PrismaClient",
    artifact_id: str,
    fields: Mapping[str, object],
    invited: Sequence[ArtifactRecipient] | _InviteChange | None,
    *,
    expected_updated_at: datetime | None,
) -> _Updated | Refused:
    """One write for the row, its page and its invites, with the row locked first. Two updates of one artifact
    then land one after the other, and each learns which stored object it replaced. A foreign key refuses the
    write when an invited user was deleted meanwhile, which keeps a deleted user's id from keeping any access.

    A list of invites replaces the stored ones, so it is refused when ``expected_updated_at`` is no longer the
    row's revision. An ``_InviteChange`` is worked out from the invites read under the lock, so it needs none.

    The revision saved is the one in ``fields``, which the caller has already answered with, unless the row has
    since reached it. Then it is the next one after the row's, so a revision never repeats or goes back."""
    from prisma.errors import ForeignKeyViolationError

    try:
        async with prisma_client.tx() as tx:
            locked: Final = _LOCKED_ARTIFACT.validate_python(await tx.query_raw(_ARTIFACT_LOCK_SQL, artifact_id))
            if not locked:
                return NOT_FOUND
            revision: Final = locked[0].updated_at
            if expected_updated_at is not None and _utc_milliseconds(revision) != _utc_milliseconds(
                expected_updated_at
            ):
                return STALE_ARTIFACT
            table: Final = ArtifactRepository(_OpenTransaction(tx)).table
            invites: Final = (
                await _invites_after(table, artifact_id, invited) if isinstance(invited, _InviteChange) else invited
            )
            if isinstance(invites, Refused):
                return invites
            replaced: Final[Mapping[str, object]] = (
                {} if invites is None else {"shares": {"deleteMany": {}, "create": _share_rows(invites)}}
            )
            answered: Final = fields.get("updated_at")
            updated: Final = await table.update(
                where={"artifact_id": artifact_id},
                data={
                    **fields,
                    "updated_at": _next_revision(revision, answered if isinstance(answered, datetime) else None),
                    **replaced,
                },
                include=_WITH_SHARES,
            )
            return NOT_FOUND if updated is None else _Updated(updated, locked[0].storage_url)
    except ForeignKeyViolationError:
        return _GONE


async def _discard_unless_saved(
    prisma_client: "PrismaClient", settings: ArtifactSettings, artifact_id: str, storage_url: str | None
) -> None:
    """After a write that raised. The object it uploaded is deleted unless the row names it, which is what a
    commit whose answer was lost leaves, and it is kept when the row cannot be read."""
    if storage_url is None:
        return
    try:
        row: Final = await _found(prisma_client, artifact_id)
    except Exception as error:  # noqa: BLE001  # the database is what just failed, so the object is left in place
        verbose_proxy_logger.warning("Left artifact object %s in place after a failed write: %s", storage_url, error)
        return
    if row is None or row.storage_url != storage_url:
        await _discard(storage_url, settings)


def _utc_milliseconds(value: datetime) -> datetime:
    utc: Final = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return utc.replace(microsecond=(utc.microsecond // 1000) * 1000)


def _next_revision(previous: datetime | None, wanted: datetime | None = None) -> datetime:
    at: Final = _utc_milliseconds(wanted or datetime.now(timezone.utc))
    return at if previous is None else max(at, _utc_milliseconds(previous) + timedelta(milliseconds=1))


@dataclass(frozen=True, slots=True)
class PreparedPublish:
    artifact: Artifact
    save: Callable[[], Awaitable[Artifact | Refused]]


async def upload_revision(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str | None
) -> datetime | Refused | None:
    if artifact_id is None:
        stored: Final[Mapping[str, JsonValue]] = (
            {} if settings.capacity_managed_by_config else await _saved_artifact_settings(prisma_client)
        )
        limit: Final = _capacity_with_default(settings, stored).max_artifacts_per_user
        if await _table(prisma_client).count(where={"user_id": viewer.user_id}) >= limit:
            return _at_limit(limit)
        return None
    existing: Final = await _found(prisma_client, artifact_id)
    if existing is None or existing.user_id != viewer.user_id:
        return NOT_FOUND
    return existing.updated_at


async def prepare_publish(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    request: PublishRequest,
    *,
    expected_revision: datetime | None = None,
) -> PreparedPublish | Refused:
    if not viewer.has_user_row:
        return Refused(NO_USER)
    existing: Final = None if request.artifact_id is None else await _found(prisma_client, request.artifact_id)
    if request.artifact_id is not None and (existing is None or not can_edit(existing, viewer)):
        return NOT_FOUND
    if expected_revision is not None and (existing is None or existing.updated_at != expected_revision):
        return STALE_ARTIFACT
    change: Final = _visibility_change(request.visibility, existing)
    team_id: Final = existing.team_id if existing is not None else viewer.key_team_id
    owner_id: Final = existing.user_id if existing is not None else viewer.user_id
    gateway, capacity = await sharing_and_capacity_for(prisma_client, settings)
    (sharing,) = await _within_limits(prisma_client, gateway, ((request.artifact_id, owner_id, team_id),))
    refused: Final = None if change is None else _visibility_refused(change, team_id, sharing)
    if refused is not None:
        return refused
    invited: Final = await _invited(prisma_client, request.share_with, viewer, sharing, existing)
    if isinstance(invited, Refused):
        return invited
    limit: Final = capacity.max_artifacts_per_user
    if existing is None and await _table(prisma_client).count(where={"user_id": viewer.user_id}) >= limit:
        return _at_limit(limit)
    artifact_id: Final = existing.artifact_id if existing is not None else str(uuid.uuid4())
    previous: Final = _as_artifact(existing, viewer) if existing is not None else None
    revision: Final = _next_revision(existing.updated_at if existing is not None else None)
    visibility: Final = request.visibility or (
        previous.visibility if previous is not None else ArtifactVisibility.PRIVATE
    )
    candidate: Final = Artifact(
        artifact_id=artifact_id,
        title=request.title,
        visibility=visibility,
        owner_user_id=previous.owner_user_id if previous is not None else viewer.user_id,
        owner_user_email=previous.owner_user_email if previous is not None else viewer.user_email,
        team_id=team_id,
        shared_with=invited if invited is not None else (previous.shared_with if previous is not None else ()),
        updated_at=revision.isoformat(),
        can_edit=True,
        **_audience_fields(visibility, sharing, editable=True),
    )

    async def save() -> Artifact | Refused:
        stored: Final = await _stored(settings, artifact_id, request, replacing=existing is not None)
        if isinstance(stored, Refused):
            return stored
        fields: Final = {
            "title": candidate.title,
            "visibility": candidate.visibility.value,
            "updated_at": revision,
            **stored,
        }
        try:
            saved: Final = (
                await _created(
                    prisma_client,
                    settings,
                    {
                        **fields,
                        "artifact_id": artifact_id,
                        "user_id": viewer.user_id,
                        "team_id": team_id,
                    },
                    invited,
                )
                if existing is None
                else await _updated(
                    prisma_client, artifact_id, fields, invited, expected_updated_at=existing.updated_at
                )
            )
        except Exception:
            await _discard_unless_saved(prisma_client, settings, artifact_id, _url(stored))
            raise
        if isinstance(saved, Refused):
            await _discard(_url(stored), settings)
            return saved
        if isinstance(saved, _Updated):
            if saved.replaced_storage_url != _url(stored):
                await _discard(saved.replaced_storage_url, settings)
            return _as_artifact(saved.row, viewer, sharing)
        return _as_artifact(saved, viewer, sharing)

    return PreparedPublish(candidate, save)


async def publish(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, request: PublishRequest
) -> Artifact | Refused:
    prepared: Final = await prepare_publish(prisma_client, settings, viewer, request)
    return prepared if isinstance(prepared, Refused) else await prepared.save()


def _url(stored: Mapping[str, object]) -> str | None:
    storage_url: Final = stored.get("storage_url")
    return storage_url if isinstance(storage_url, str) else None


def _visibility_change(
    requested: ArtifactVisibility | None, existing: "prisma_models.LiteLLM_ArtifactTable | None"
) -> ArtifactVisibility | None:
    """The visibility this request sets, or None when it leaves it alone. The Share dialog and many agents send
    the current value back with every save, which must not be refused after the gateway's settings changed."""
    if requested is None:
        return None if existing is not None else ArtifactVisibility.PRIVATE
    return None if existing is not None and existing.visibility == requested.value else requested


async def _visible_rows(
    prisma_client: "PrismaClient | limits.ListingSnapshot",
    rows: "Sequence[prisma_models.LiteLLM_ArtifactTable]",
    policy: _ListPolicy,
    viewer: Viewer,
    gateway: Sharing | None,
) -> tuple[Artifact, ...]:
    if gateway is None:
        return tuple(_as_artifact(row, viewer) for row in rows)
    sharings: Final = await _within_limits(
        prisma_client, gateway, tuple((row.artifact_id, row.user_id, row.team_id) for row in rows)
    )

    def listed(row: "prisma_models.LiteLLM_ArtifactTable", sharing: Sharing) -> Artifact:
        via: Final = _shared_via(row, viewer, sharing) if row.user_id != viewer.user_id else None
        return _as_artifact(row, viewer, sharing, shared_via=via)

    return tuple(
        listed(row, sharing) for row, sharing in zip(rows, sharings, strict=True) if policy.admits(row, viewer, sharing)
    )


async def _page_of(
    prisma_client: "PrismaClient | limits.ListingSnapshot",
    policy: _ListPolicy,
    viewer: Viewer,
    offset: int,
    gateway: Sharing | None,
) -> tuple[ArtifactPage, bool]:
    """Return the visible page and whether its selection, including the lookahead, lost a grant."""
    if not policy.enabled:
        return ArtifactPage(artifacts=(), has_more=False), False
    size: Final = policy.page_size
    rows: Final = await _table(prisma_client).find_many(
        where=policy.where or None,
        include={**_WITH_SHARES, "team": True} if policy.include_team else _WITH_SHARES,
        order=[{policy.sort_field: "desc"}, {"artifact_id": "asc"}],
        skip=max(offset, 0),
        take=size + 1,
    )
    visible: Final = await _visible_rows(prisma_client, rows, policy, viewer, gateway)
    has_more: Final = len(visible) > size
    page: Final = ArtifactPage(
        artifacts=visible[:size], has_more=has_more, next_offset=max(offset, 0) + size if has_more else None
    )
    return page, len(visible) != len(rows)


async def list_own(
    prisma_client: "PrismaClient", viewer: Viewer, sharing: Sharing | None = None, *, offset: int = 0
) -> ArtifactPage:
    """The viewer's own pages. With ``sharing``, each carries the limit on it."""
    page, _ = await _page_of(
        prisma_client, _ListPolicy({"user_id": viewer.user_id}, include_team=False), viewer, offset, sharing
    )
    return page


def _containing(text: str) -> Mapping[str, str]:
    return {"contains": escape_like(text), "mode": "insensitive"}


async def list_visible(
    prisma_client: "PrismaClient",
    viewer: Viewer,
    sharing: Sharing,
    *,
    offset: int = 0,
    search: str = "",
    owner: str = "",
    scope: ArtifactListScope = "accessible",
) -> ArtifactPage | Refused:
    async def read(reader: "PrismaClient | limits.ListingSnapshot") -> tuple[ArtifactPage | Refused, bool]:
        stored: Final = await limits.stored_limits(reader)
        policy: Final = _listed_for(viewer, sharing, scope, stored)
        if isinstance(policy, Refused):
            return policy, False
        where: Final = {
            **policy.where,
            **({"title": _containing(search.strip())} if search.strip() else {}),
            **(
                {"owner": {"is": {"OR": [{"user_id": _containing(owner)}, {"user_email": _containing(owner)}]}}}
                if owner
                else {}
            ),
        }
        return await _page_of(reader, replace(policy, where=where), viewer, offset, sharing)

    page, changed = await read(prisma_client)
    if not changed:
        return page
    writer: Final = require_attributes(prisma_client.writer_db, RepeatableReadConnection, "_copy")
    async with repeatable_read_transaction(writer, max_wait=timedelta(seconds=2), timeout=timedelta(seconds=5)) as tx:
        snapshot: Final = await limits.ListingSnapshot.start(tx)
        refreshed, _ = await read(snapshot)
        return refreshed


async def visible_artifact(
    prisma_client: "PrismaClient", artifact_id: str, viewer: Viewer | None, gateway: Sharing
) -> "tuple[prisma_models.LiteLLM_ArtifactTable, Sharing] | None":
    """Check the current audience without fetching the document or its stored files."""
    row: Final = await _found(prisma_client, artifact_id)
    if row is None:
        return None
    (sharing,) = await _within_limits(prisma_client, gateway, ((row.artifact_id, row.user_id, row.team_id),))
    if not can_view(row, viewer, sharing):
        return None
    return row, sharing


_COMMENT_LIMIT: Final = 500
_LOCK_THREADS: Final = """
SELECT comment_id FROM "LiteLLM_ArtifactCommentTable"
WHERE artifact_id = $1 AND comment_id = ANY($2::text[]) AND parent_id IS NULL
ORDER BY comment_id FOR UPDATE
"""


class CommentAnchor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    start: int = Field(ge=0, lt=2**31, strict=True)
    end: int = Field(gt=0, lt=2**31, strict=True)
    quote: str = Field(min_length=1, max_length=2000, pattern=r"^[^\x00]+$")

    @model_validator(mode="after")
    def _selection(self) -> "CommentAnchor":
        if self.start >= self.end or not self.quote.strip():
            raise ValueError("Select a non-empty passage")
        return self


class ArtifactMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    message_id: str
    author: str | None
    body: str | None
    created_at: datetime
    can_delete: bool


class ArtifactThread(BaseModel):
    model_config = ConfigDict(frozen=True)

    thread_id: str
    anchor: CommentAnchor | None
    resolved: bool
    messages: tuple[ArtifactMessage, ...]


class ArtifactThreads(BaseModel):
    model_config = ConfigDict(frozen=True)

    threads: tuple[ArtifactThread, ...]


@dataclass(frozen=True, slots=True)
class Discussion:
    """Signed-in readers may post and resolve. Only authors and artifact editors may delete."""

    client: "PrismaClient"
    viewer: Viewer
    artifact_id: str
    editor: bool

    @property
    def table(self) -> "TableActions[prisma_models.LiteLLM_ArtifactCommentTable]":
        return ArtifactCommentRepository(self.client, use_writer=True).table

    def _can_delete(self, row: "prisma_models.LiteLLM_ArtifactCommentTable") -> bool:
        return row.body is not None and (self.editor or row.user_id == self.viewer.user_id)

    def _message(self, row: "prisma_models.LiteLLM_ArtifactCommentTable") -> ArtifactMessage:
        return ArtifactMessage(
            message_id=row.comment_id,
            author=(row.author.user_alias or row.user_id) if row.author else None,
            body=row.body,
            created_at=row.created_at,
            can_delete=self._can_delete(row),
        )

    @staticmethod
    def _anchor(root: "prisma_models.LiteLLM_ArtifactCommentTable") -> CommentAnchor | None:
        if root.content_hash is None:
            return None
        return CommentAnchor.model_validate(
            {"content_hash": root.content_hash, "start": root.quote_start, "end": root.quote_end, "quote": root.quote}
        )

    async def comments(self, *, include_resolved: bool = True) -> ArtifactThreads:
        rows: Final = await self.table.find_many(
            where={"artifact_id": self.artifact_id},
            include={"author": True},
            order=({"created_at": "asc"}, {"comment_id": "asc"}),
            take=_COMMENT_LIMIT,
        )
        by_parent: Final = sorted((row for row in rows if row.parent_id), key=lambda row: row.parent_id or "")
        replies: Final = {
            parent: tuple(self._message(row) for row in group)
            for parent, group in groupby(by_parent, key=lambda row: row.parent_id)
        }
        return ArtifactThreads(
            threads=tuple(
                ArtifactThread(
                    thread_id=root.comment_id,
                    anchor=self._anchor(root),
                    resolved=root.resolved,
                    messages=(self._message(root), *replies.get(root.comment_id, ())),
                )
                for root in rows
                if root.parent_id is None and (include_resolved or not root.resolved)
            )
        )

    async def add(self, body: str, parent_id: str | None, anchor: CommentAnchor | None) -> str | Refused:
        from prisma.errors import ForeignKeyViolationError

        try:
            async with self.client.tx() as tx:
                if not await tx.query_raw(_ARTIFACT_LOCK_SQL, self.artifact_id):
                    return NOT_FOUND
                table: Final = ArtifactCommentRepository(_OpenTransaction(tx)).table
                if parent_id and not await table.find_first(
                    where={"artifact_id": self.artifact_id, "comment_id": parent_id, "parent_id": None}
                ):
                    return NOT_FOUND
                if await table.count(where={"artifact_id": self.artifact_id}) >= _COMMENT_LIMIT:
                    return Refused(f"Each artifact can have up to {_COMMENT_LIMIT} comments and replies.")
                row: Final = await table.create(
                    data={
                        "artifact_id": self.artifact_id,
                        "user_id": self.viewer.user_id,
                        "parent_id": parent_id,
                        "body": body,
                        "content_hash": anchor.content_hash if anchor else None,
                        "quote_start": anchor.start if anchor else None,
                        "quote_end": anchor.end if anchor else None,
                        "quote": anchor.quote if anchor else None,
                    }
                )
                return row.comment_id
        except ForeignKeyViolationError:
            return NOT_FOUND

    async def resolve(self, ids: tuple[str, ...], resolved: bool) -> bool:
        if not 1 <= len(ids) <= 50:
            return False
        async with self.client.tx() as tx:
            locked: Final = await tx.query_raw(_LOCK_THREADS, self.artifact_id, list(ids))
            if len(locked) != len(ids):
                return False
            changed: Final = await ArtifactCommentRepository(_OpenTransaction(tx)).table.update_many(
                # bounded-ok: the guard above limits each batch to 50 thread IDs
                where={"artifact_id": self.artifact_id, "comment_id": {"in": ids}, "parent_id": None},
                data={"resolved": resolved},
            )
            return changed == len(ids)

    async def remove(self, comment_id: str) -> bool:
        async with self.client.tx() as tx:
            # Serialize with new replies so deleting the last message cannot orphan a thread.
            if not await tx.query_raw(_ARTIFACT_LOCK_SQL, self.artifact_id):
                return False
            table: Final = ArtifactCommentRepository(_OpenTransaction(tx)).table
            key: Final = {"artifact_id": self.artifact_id, "comment_id": comment_id}
            row: Final = await table.find_first(where=key)
            if row is None or not self._can_delete(row):
                return False
            target: Final = {**key, "user_id": row.user_id}
            children: Final = {"artifact_id": self.artifact_id, "parent_id": row.parent_id or comment_id}
            if row.parent_id is None and await table.find_first(where=children):
                return bool(await table.update_many(where=target, data={"user_id": None, "body": None}))
            if not await table.delete_many(where=target):
                return False
            if row.parent_id and not await table.find_first(where=children):
                await table.delete_many(
                    where={"artifact_id": self.artifact_id, "comment_id": row.parent_id, "body": None}
                )
            return True


async def discussion_for(
    client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> Discussion | None:
    if not viewer.has_user_row:
        return None
    visible: Final = await visible_artifact(client, artifact_id, viewer, await sharing_for(client, settings))
    if visible is None:
        return None
    return Discussion(client, viewer, artifact_id, can_edit(visible[0], viewer))


async def _visible_page(
    prisma_client: "PrismaClient", artifact_id: str, viewer: Viewer | None, gateway: Sharing
) -> "tuple[prisma_models.LiteLLM_ArtifactTable, Sharing] | None":
    visible: Final = await visible_artifact(prisma_client, artifact_id, viewer, gateway)
    if visible is None:
        return None
    _, sharing = visible
    current: Final = await _found(prisma_client, artifact_id, _WITH_PAGE)
    return (current, sharing) if current is not None and can_view(current, viewer, sharing) else None


async def _source(row: "prisma_models.LiteLLM_ArtifactTable", settings: ArtifactSettings) -> ArtifactSource:
    content: Final = (
        "".join(page.content for page in row.pages or ())
        if row.storage_url is None
        else (await _storage_holding(row.storage_url, settings).download_file(row.storage_url)).decode()
    )
    return ArtifactSource.model_validate({"format": row.format, "content": content})


async def _open_revision(
    row: "prisma_models.LiteLLM_ArtifactTable", settings: ArtifactSettings, viewer: Viewer | None, sharing: Sharing
) -> OpenedArtifact:
    source: Final = await _source(row, settings)
    artifact: Final = _as_artifact(row, viewer, sharing)
    return OpenedArtifact.model_validate(
        {
            **artifact.model_dump(),
            "source": source,
            "viewer_policy": sharing.viewer_policy
            if viewer and artifact.visibility != ArtifactVisibility.PUBLIC
            else None,
            "content_hash": sha256(source.content.encode()).hexdigest(),
            "allow_public_links": sharing.opens_public_links if artifact.can_edit else False,
            "allow_sharing_with_everyone": sharing.opens_to_everyone if artifact.can_edit else False,
        }
    )


async def opened(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer | None, artifact_id: str
) -> OpenedArtifact | None:
    gateway: Final = await sharing_for(prisma_client, settings)
    visible: Final = await _visible_page(prisma_client, artifact_id, viewer, gateway)
    if visible is None:
        return None
    row, sharing = visible
    try:
        return await _open_revision(row, settings, viewer, sharing)
    except Exception:
        if row.storage_url is None:
            raise
        latest: Final = await _visible_page(prisma_client, artifact_id, viewer, gateway)
        if latest is None:
            return None
        if latest[0].storage_url == row.storage_url:
            raise
        return await _open_revision(latest[0], settings, viewer, latest[1])


async def update_sharing(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    artifact_id: str,
    request: ArtifactSharingUpdate,
) -> Artifact | Refused:
    existing: Final = await _found(prisma_client, artifact_id)
    if existing is None or not can_edit(existing, viewer):
        return NOT_FOUND
    (sharing,) = await _within_limits(
        prisma_client,
        await sharing_for(prisma_client, settings),
        ((existing.artifact_id, existing.user_id, existing.team_id),),
    )
    change: Final = _visibility_change(request.visibility, existing)
    refused: Final = None if change is None else _visibility_refused(change, existing.team_id, sharing)
    if refused is not None:
        return refused
    invited: Final = await _invited(prisma_client, request.share_with, viewer, sharing, existing)
    if isinstance(invited, Refused):
        return invited
    saved: Final = await _updated(
        prisma_client,
        artifact_id,
        {"visibility": request.visibility.value} if request.visibility is not None else {},
        invited,
        expected_updated_at=request.expected_updated_at or existing.updated_at,
    )
    return saved if isinstance(saved, Refused) else _as_artifact(saved.row, viewer, sharing)


class EffectiveLimit(BaseModel):
    """The widest audience a page may be shared with and the level whose limit decided it, None where no admin
    set one. ``limits`` are the ones set for the page, most specific first, of which the first applies."""

    model_config = ConfigDict(frozen=True)

    max_audience: Audience
    level: limits.LimitLevel | None
    target_id: str | None
    organization_id: str | None
    limits: tuple[limits.StoredLimit, ...]


async def effective_limit(
    prisma_client: "PrismaClient", *, artifact_id: str | None, user_id: str | None, team_id: str | None
) -> EffectiveLimit | Refused:
    """The limit on one artifact, or on a page ``user_id`` would publish with a key of ``team_id``."""
    existing: Final = None if artifact_id is None else await _found(prisma_client, artifact_id)
    if artifact_id is not None and existing is None:
        return NOT_FOUND
    owner_id: Final = existing.user_id if existing is not None else user_id
    if owner_id is None:
        return Refused("Pass artifact_id, or the user_id of the person who would publish")
    of_team: Final = existing.team_id if existing is not None else team_id
    organization_id: Final = (await limits.organizations_of(prisma_client, ((owner_id, of_team),)))[(owner_id, of_team)]
    scope: Final = Scope(owner_id, of_team, organization_id, artifact_id)
    stored: Final = await limits.stored_limits(prisma_client)
    limit: Final = limits.limit_of(scope, stored)
    return EffectiveLimit(
        max_audience=limit.max_audience,
        level=limit.level,
        target_id=limit.target_id,
        organization_id=organization_id,
        limits=tuple(limits.limits_applying(scope, stored)),
    )


@dataclass(frozen=True, slots=True)
class PreparedSharing:
    artifact: Artifact
    save: Callable[[], Awaitable[Artifact | Refused]]


async def prepare_sharing(
    prisma_client: "PrismaClient",
    settings: ArtifactSettings,
    viewer: Viewer,
    artifact_id: str,
    *,
    visibility: ArtifactVisibility | None = None,
    suggest_recipients: bool = False,
    add: Sequence[str] = (),
    remove: Sequence[str] = (),
) -> PreparedSharing | Refused:
    """A change to who can open an artifact, checked and ready to save. ``add`` and ``remove`` name people by
    exact email address or user id. They change the invites one person at a time, so two changes made at the
    same moment both land. A name that is not exactly one person's refuses the whole change and says who it
    could be. Under a limit that allows no invites, ``add`` is looked up among the people already invited and
    nowhere else, so it can never bring in someone new."""
    existing: Final = await _found(prisma_client, artifact_id)
    if existing is None or not can_edit(existing, viewer):
        return NOT_FOUND
    (sharing,) = await _within_limits(
        prisma_client,
        await sharing_for(prisma_client, settings),
        ((existing.artifact_id, existing.user_id, existing.team_id),),
    )
    change: Final = _visibility_change(visibility, existing)
    refused: Final = None if change is None else _visibility_refused(change, existing.team_id, sharing)
    if refused is not None:
        return refused
    before: Final = _as_artifact(existing, viewer, sharing)
    invites_open: Final = sharing.limit.allows("users")
    if not invites_open and not all(_is_invited(name, before.shared_with) for name in add):
        return _over_limit(sharing.limit)
    joining: Final = _named(
        add,
        await _in_directory(prisma_client, add, viewer, sharing, suggest_recipients=suggest_recipients)
        if add and invites_open
        else tuple(_among(name, before.shared_with) for name in add),
        "requires an exact email address or user ID. If the email does not identify one person, use the user ID"
        if invites_open and not suggest_recipients
        else "matches nobody you can share with",
    )
    leaving: Final = _named(
        remove,
        tuple(_among(name, before.shared_with) for name in remove),
        "is not someone this page is shared with",
    )
    if isinstance(joining, Refused) or isinstance(leaving, Refused):
        unclear: Final = " ".join(side.reason for side in (joining, leaving) if isinstance(side, Refused))
        return Refused(f"Nothing was changed. {unclear}")
    invites: Final = _InviteChange(add=joining, remove=frozenset(person.user_id for person in leaving))
    if any(person.user_id in invites.remove for person in invites.add):
        return Refused("Nothing was changed. The same person is being added and removed.")
    after: Final = invites.applied_to(before.shared_with)
    if isinstance(after, Refused):
        return after
    revision: Final = _next_revision(existing.updated_at)

    async def save() -> Artifact | Refused:
        saved: Final = await _updated(
            prisma_client,
            artifact_id,
            {"updated_at": revision, **({"visibility": change.value} if change is not None else {})},
            invites,
            expected_updated_at=None,
        )
        return saved if isinstance(saved, Refused) else _as_artifact(saved.row, viewer, sharing)

    updated_visibility: Final = visibility or before.visibility
    return PreparedSharing(
        before.model_copy(
            update={
                "visibility": updated_visibility,
                **_audience_fields(updated_visibility, sharing, editable=True),
                "shared_with": after,
                "updated_at": revision.isoformat(),
            }
        ),
        save,
    )


async def delete(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer, artifact_id: str
) -> Refused | None:
    existing: Final = await _found(prisma_client, artifact_id)
    if existing is None or not can_edit(existing, viewer):
        return NOT_FOUND
    from prisma.errors import RecordNotFoundError

    try:
        deleted: Final = await _table(prisma_client).delete(where={"artifact_id": artifact_id})
    except RecordNotFoundError:
        return NOT_FOUND
    if deleted is None:
        return NOT_FOUND
    await _discard(deleted.storage_url, settings)
    return None
