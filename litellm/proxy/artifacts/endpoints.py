"""Artifact JSON routes and the write-only file transfer for an MCP publish."""

import asyncio
from collections.abc import AsyncGenerator, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Final, Literal, NoReturn, TypeAlias
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from litellm._logging import verbose_proxy_logger
from litellm.llms.base_llm.files.litellm_db_storage_backend import LITELLM_DB_STORAGE_BACKEND_NAME
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import files, limits, service, uploads
from litellm.proxy.artifacts.domains import ArtifactDomains
from litellm.proxy.artifacts.files import MAX_FILES
from litellm.proxy.artifacts.limits import Audience, StoredLimit
from litellm.proxy.artifacts.service import (
    ARTIFACT_NOT_FOUND,
    Artifact,
    ArtifactSettings,
    ArtifactSharingUpdate,
    EffectiveLimit,
    OpenedArtifact,
    Refused,
    Viewer,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.repositories.table_repositories import ArtifactCommentRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()


class ArtifactListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[Artifact, ...]
    has_more: bool
    next_offset: int | None = None
    allow_public_links: bool
    allow_sharing_with_everyone: bool
    recommend_object_storage: bool = False
    viewer_policy: ArtifactDomains | None = None
    managed_viewer_fields: tuple[str, ...] = ()


async def _enabled(*, library: bool = False) -> "tuple[PrismaClient, ArtifactSettings]":
    from litellm.proxy import proxy_server

    prisma_client: Final = proxy_server.prisma_client
    if prisma_client is None:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    settings: Final = await service.resolve_artifact_settings(prisma_client, proxy_server.current_general_settings())
    if isinstance(settings, service.ArtifactSettingsError):
        if settings is service.ArtifactSettingsError.UNAVAILABLE:
            raise HTTPException(status_code=503, detail=settings.message)
        detail: Final = (
            settings.value if library and settings is not service.ArtifactSettingsError.INVALID else ARTIFACT_NOT_FOUND
        )
        raise HTTPException(status_code=404, detail=detail)
    return prisma_client, settings


async def _viewer(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer:
    viewer: Final = await service.viewer_for(prisma_client, key)
    if viewer is None:
        raise HTTPException(status_code=403, detail=service.NO_USER)
    return viewer


def _uncached(response: Response) -> None:
    """Who may open a page changes at any time, so no browser or CDN may keep a copy of an answer."""
    response.headers["Cache-Control"] = "private, no-store"  # rebind-ok: how FastAPI takes a header from a dependency


_UNCACHED: Final = [Depends(_uncached)]


def _raise_public(refused: Refused) -> NoReturn:
    if refused == service.MANAGE_REQUIRES_ADMIN:
        raise HTTPException(status_code=403, detail=refused.reason)
    if refused == service.STALE_ARTIFACT:
        raise HTTPException(status_code=409, detail=refused.reason)
    raise HTTPException(status_code=404 if refused.not_found else 400, detail=refused.reason)


async def _opened(
    prisma_client: "PrismaClient", settings: ArtifactSettings, viewer: Viewer | None, artifact_id: str
) -> OpenedArtifact:
    try:
        artifact: Final = await service.opened(prisma_client, settings, viewer, artifact_id)
    except Exception as error:  # noqa: BLE001  # whatever the storage raised may name buckets or accounts
        verbose_proxy_logger.exception("Could not read the stored page of artifact %r: %s", artifact_id, error)
        raise HTTPException(status_code=502, detail="The stored page could not be read") from error
    if artifact is None:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    return artifact


@router.get("/artifact/list", tags=["artifacts"], dependencies=_UNCACHED)
async def list_artifacts(
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
    offset: Annotated[int, Query(ge=0)] = 0,
    search: str = "",
    scope: service.ArtifactBrowseScope = "accessible",
) -> ArtifactListResponse:
    """A page of the artifacts the caller can open, newest first. ``has_more`` says another page follows, and
    ``next_offset`` is the ``offset`` to ask for it with."""
    prisma_client, settings = await _enabled(library=True)
    viewer: Final = await _viewer(prisma_client, user_api_key_dict)
    sharing: Final = await service.sharing_for(prisma_client, settings)
    page: Final = await service.list_visible(prisma_client, viewer, sharing, offset=offset, search=search, scope=scope)
    if isinstance(page, Refused):
        _raise_public(page)
    can_configure: Final = viewer.is_admin and offset == 0 and scope in ("library", "shared")
    return ArtifactListResponse(
        viewer_policy=sharing.viewer_policy if can_configure else None,
        managed_viewer_fields=tuple(sorted(settings.viewer_domains.model_fields_set)) if can_configure else (),
        artifacts=page.artifacts,
        has_more=page.has_more,
        next_offset=page.next_offset,
        allow_public_links=sharing.public_links,
        allow_sharing_with_everyone=sharing.everyone,
        recommend_object_storage=viewer.is_admin and settings.storage_backend == LITELLM_DB_STORAGE_BACKEND_NAME,
    )


@router.get(
    "/public/artifact",
    openapi_extra=route_category(RouteCategory.PUBLIC),
    tags=["artifacts"],
    dependencies=_UNCACHED,
)
async def open_public_artifact(artifact_id: str) -> OpenedArtifact:
    """An artifact its owner made public, for a visitor who is not signed in. Answers 404 for every other
    artifact, and for all of them unless the admin set ``allow_public_links``."""
    prisma_client, settings = await _enabled()
    if not settings.allow_public_links:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    return await _opened(prisma_client, settings, None, artifact_id)


async def _bounded_body(request: Request, limit: int) -> AsyncGenerator[bytes, None]:
    received = 0  # rebind-ok: enforce the total while streaming, even without Content-Length
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            raise MultiPartException("Upload too large")
        yield chunk


def _upload_error(error: Refused) -> NoReturn:
    if error == uploads.UNAVAILABLE:
        raise HTTPException(status_code=503, detail=error.reason)
    raise HTTPException(status_code=404, detail=error.reason)


class _UploadBody(BaseModel, frozen=True):
    files: tuple[bytes, ...] = Field(min_length=1, max_length=MAX_FILES)


@router.post(
    "/public/artifact/upload",
    tags=["artifacts"],
    openapi_extra={
        **route_category(RouteCategory.PUBLIC),
        "requestBody": {
            "required": True,
            "content": {"multipart/form-data": {"schema": _UploadBody.model_json_schema()}},
        },
    },
)
async def upload_artifact_files(
    request: Request, upload_id: Annotated[str, Query(pattern=uploads.UPLOAD_ID)]
) -> uploads.Completion:
    """Upload the exact files reserved by litellm_publish_files within five minutes.

    Send one files field per file in the declared order. Do not send gateway credentials.
    To publish, pass the returned upload_id back to the same MCP tool as the original caller.
    """
    await _enabled()
    reservation: Final = await uploads.pending(upload_id)
    if isinstance(reservation, Refused):
        _upload_error(reservation)
    manifest: Final = reservation.manifest
    limit: Final = sum(file.size for file in manifest.files) + 64 * 1024
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Send multipart/form-data.")
    try:
        form: Final = await MultiPartParser(
            request.headers, _bounded_body(request, limit), max_files=len(manifest.files), max_fields=0
        ).parse()
    except (MultiPartException, ValueError) as error:
        raise HTTPException(status_code=400, detail="Invalid or oversized multipart upload.") from error
    try:
        items: Final = form.multi_items()
        parts: Final = tuple(part for name, part in items if name == "files" and isinstance(part, UploadFile))
        if len(parts) != len(items) or len(parts) != len(manifest.files):
            raise HTTPException(status_code=400, detail="Send the declared files in order using the files field.")
        contents: Final = await asyncio.gather(*(part.read() for part in parts))
    finally:
        await form.close()
    page: Final = await asyncio.to_thread(files.pack, manifest, contents)
    if isinstance(page, Refused):
        raise HTTPException(status_code=400, detail=page.reason)
    refused: Final = await uploads.stage(upload_id, reservation, page)
    if refused is not None:
        _upload_error(refused)
    return uploads.Completion(upload_id=upload_id)


@router.get("/artifact/{artifact_id}", tags=["artifacts"], dependencies=_UNCACHED)
async def open_artifact(
    artifact_id: str,
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> OpenedArtifact:
    """An artifact with its page. One that does not exist and one the caller may not open answer the same 404."""
    prisma_client, settings = await _enabled()
    return await _opened(prisma_client, settings, await _viewer(prisma_client, user_api_key_dict), artifact_id)


@router.patch("/artifact/{artifact_id}", tags=["artifacts"])
async def share_artifact(
    artifact_id: str,
    data: ArtifactSharingUpdate,
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> Artifact:
    """Change who can open an artifact. Only its owner or a proxy admin may."""
    prisma_client, settings = await _enabled()
    viewer: Final = await _viewer(prisma_client, user_api_key_dict)
    updated: Final = await service.update_sharing(prisma_client, settings, viewer, artifact_id, data)
    if isinstance(updated, Refused):
        _raise_public(updated)
    return updated


@router.delete("/artifact/{artifact_id}", tags=["artifacts"])
async def delete_artifact(
    artifact_id: str,
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> Mapping[str, str]:
    """Delete an artifact and its page. Only its owner or a proxy admin may."""
    prisma_client, settings = await _enabled()
    viewer: Final = await _viewer(prisma_client, user_api_key_dict)
    refused: Final = await service.delete(prisma_client, settings, viewer, artifact_id)
    if refused is not None:
        _raise_public(refused)
    return {"artifact_id": artifact_id}


class SharingLimitUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_audience: Audience


class SharingLimitList(BaseModel):
    model_config = ConfigDict(frozen=True)

    limits: tuple[StoredLimit, ...]
    has_more: bool


_ONLY_ADMINS: Final = "Only a proxy admin can read or change artifact sharing limits"
_UNSAVED_STATUS: Final = {limits.NOT_SET: 404, limits.TOO_MANY_LIMITS: 400}
_STORABLE_ID: Final = r"^[^\x00]+$"
_TargetId: TypeAlias = Annotated[str, Path(max_length=256, pattern=_STORABLE_ID)]
_OptionalId: TypeAlias = Annotated[str | None, Query(max_length=256, pattern=_STORABLE_ID)]
_Caller: TypeAlias = Annotated[
    UserAPIKeyAuth,
    Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
]


class ArtifactCommentInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    body: str = Field(min_length=1, max_length=4000, pattern=r"^[^\x00]+$")
    parent_id: UUID | None = None
    passage: str | None = Field(default=None, pattern=r"^#passage-[a-f0-9]{64}-[0-9]{1,9}-[0-9]{1,9}$")


class ArtifactComment(BaseModel):
    model_config = ConfigDict(frozen=True)

    comment_id: str
    parent_id: str | None
    author: str | None
    body: str
    created_at: datetime
    passage: str | None
    resolved: bool
    can_resolve: bool


class ArtifactResolution(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    resolved: bool


async def _discussion(
    artifact_id: str, key: UserAPIKeyAuth, passage: str | None = None
) -> tuple[ArtifactCommentRepository, Viewer, bool]:
    client, settings = await _enabled()
    viewer: Final = await _viewer(client, key)
    if not viewer.has_user_row:
        _raise_public(service.NOT_FOUND)
    comments: Final = ArtifactCommentRepository(client, use_writer=True)
    if passage:
        page: Final = await _opened(client, settings, viewer, artifact_id)
        _, fingerprint, start, end = passage.split("-")
        if page.source.format != "markdown" or page.content_hash != fingerprint or int(start) >= int(end):
            raise HTTPException(409, "Select a passage in the current document")
        return comments, viewer, page.can_edit
    artifact: Final = await service.visible_artifact(
        client, artifact_id, viewer, await service.sharing_for(client, settings)
    )
    if artifact is None:
        _raise_public(service.NOT_FOUND)
    return comments, viewer, service.can_edit(artifact[0], viewer)


@router.get("/artifact/{artifact_id}/comments", tags=["artifacts"], dependencies=_UNCACHED)
async def list_artifact_comments(
    artifact_id: str, user_api_key_dict: _Caller, offset: Annotated[int, Query(ge=0)] = 0
) -> tuple[ArtifactComment, ...]:
    """Return up to 100 comments in posting order for a signed-in reader."""
    comments, viewer, editor = await _discussion(artifact_id, user_api_key_dict)
    rows: Final = await comments.table.find_many(
        where={"artifact_id": artifact_id},
        include={"author": True},
        order=({"created_at": "asc"}, {"comment_id": "asc"}),
        skip=offset,
        take=100,
    )
    return tuple(
        ArtifactComment(
            comment_id=row.comment_id,
            parent_id=row.parent_id,
            author=(row.author.user_alias or row.user_id) if row.author else None,
            body=row.body,
            created_at=row.created_at,
            passage=row.passage,
            resolved=row.resolved,
            can_resolve=row.parent_id is None and (editor or row.user_id == viewer.user_id),
        )
        for row in rows
    )


@router.post("/artifact/{artifact_id}/comments", tags=["artifacts"], status_code=201)
async def add_artifact_comment(
    artifact_id: str, data: ArtifactCommentInput, user_api_key_dict: _Caller
) -> Mapping[str, str]:
    """Comment on the document, a Markdown passage, or an open thread."""
    comments, viewer, _ = await _discussion(artifact_id, user_api_key_dict, data.passage)
    parent_id: Final = str(data.parent_id) if data.parent_id else None
    if parent_id:
        if data.passage:
            raise HTTPException(400, "A reply inherits its thread's passage")
        parent: Final = await comments.table.find_first(
            where={"artifact_id": artifact_id, "comment_id": parent_id, "parent_id": None}
        )
        if parent is None:
            raise HTTPException(404, "Thread not found")
        if parent.resolved:
            raise HTTPException(409, "Reopen the thread before replying")
    row: Final = await comments.table.create(
        data={
            "artifact_id": artifact_id,
            "user_id": viewer.user_id,
            "parent_id": parent_id,
            "body": data.body,
            "passage": data.passage,
        }
    )
    return {"comment_id": row.comment_id}


@router.patch("/artifact/{artifact_id}/comments/{comment_id}", tags=["artifacts"])
async def resolve_artifact_comment(
    artifact_id: str, comment_id: UUID, data: ArtifactResolution, user_api_key_dict: _Caller
) -> Mapping[str, bool]:
    """Allow the thread starter, artifact owner, or administrator to resolve or reopen a discussion."""
    comments, viewer, editor = await _discussion(artifact_id, user_api_key_dict)
    changed: Final = await comments.table.update_many(
        where={
            "artifact_id": artifact_id,
            "comment_id": str(comment_id),
            "parent_id": None,
            **({} if editor else {"user_id": viewer.user_id}),
        },
        data={"resolved": data.resolved},
    )
    if not changed:
        raise HTTPException(404, "Thread not found")
    return {"resolved": data.resolved}


async def _for_admin(key: UserAPIKeyAuth) -> "PrismaClient":
    prisma_client, _ = await _enabled()
    if key.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail=_ONLY_ADMINS)
    return prisma_client


async def _set(
    level: limits.LimitLevel, target_id: str | None, data: SharingLimitUpdate, key: UserAPIKeyAuth
) -> StoredLimit:
    stored: Final = await limits.set_limit(await _for_admin(key), level, target_id, data.max_audience, key.user_id)
    if isinstance(stored, limits.NoSuchTarget):
        raise HTTPException(status_code=404, detail=f"No {stored.level} with the id {stored.target_id!r}")
    if isinstance(stored, limits.Unsaved):
        raise HTTPException(status_code=_UNSAVED_STATUS[stored], detail=stored.reason)
    return stored


async def _cleared(level: limits.LimitLevel, target_id: str | None, key: UserAPIKeyAuth) -> Mapping[str, str]:
    unsaved: Final = await limits.clear_limit(await _for_admin(key), level, target_id)
    if unsaved is not None:
        raise HTTPException(status_code=_UNSAVED_STATUS[unsaved], detail=unsaved.reason)
    return {"level": level, "target_id": target_id or limits.GATEWAY_LIMIT_ID}


@router.get("/artifact/sharing_limit/list", tags=["artifacts"], dependencies=_UNCACHED)
async def list_sharing_limits(user_api_key_dict: _Caller, offset: Annotated[int, Query(ge=0)] = 0) -> SharingLimitList:
    """A page of the sharing limits admins set, the most recently changed first. Proxy admins only."""
    page, has_more = await limits.list_limits(await _for_admin(user_api_key_dict), offset=offset)
    return SharingLimitList(limits=page, has_more=has_more)


@router.get("/artifact/sharing_limit/effective", tags=["artifacts"], dependencies=_UNCACHED)
async def effective_sharing_limit(
    user_api_key_dict: _Caller,
    artifact_id: _OptionalId = None,
    user_id: _OptionalId = None,
    team_id: _OptionalId = None,
) -> EffectiveLimit:
    """The limit that applies to one artifact, or to a page ``user_id`` would publish with a key of ``team_id``,
    and the level it comes from. Proxy admins only."""
    effective: Final = await service.effective_limit(
        await _for_admin(user_api_key_dict), artifact_id=artifact_id, user_id=user_id, team_id=team_id
    )
    if isinstance(effective, Refused):
        _raise_public(effective)
    return effective


@router.put("/artifact/sharing_limit/gateway", tags=["artifacts"])
async def set_gateway_sharing_limit(data: SharingLimitUpdate, user_api_key_dict: _Caller) -> StoredLimit:
    """Set the widest audience artifact pages may be shared with on this gateway. Proxy admins only."""
    return await _set("gateway", None, data, user_api_key_dict)


@router.delete("/artifact/sharing_limit/gateway", tags=["artifacts"])
async def clear_gateway_sharing_limit(user_api_key_dict: _Caller) -> Mapping[str, str]:
    """Remove the gateway's sharing limit. Proxy admins only."""
    return await _cleared("gateway", None, user_api_key_dict)


@router.put("/artifact/sharing_limit/{level}/{target_id:path}", tags=["artifacts"])
async def set_sharing_limit(
    level: Literal["organization", "team", "user", "artifact"],
    target_id: _TargetId,
    data: SharingLimitUpdate,
    user_api_key_dict: _Caller,
) -> StoredLimit:
    """Set an exception to the inherited sharing limit for one organization, team, user, or artifact. It can
    widen or narrow what that scope would inherit. Proxy admins only."""
    return await _set(level, target_id, data, user_api_key_dict)


@router.delete("/artifact/sharing_limit/{level}/{target_id:path}", tags=["artifacts"])
async def clear_sharing_limit(
    level: Literal["organization", "team", "user", "artifact"], target_id: _TargetId, user_api_key_dict: _Caller
) -> Mapping[str, str]:
    """Remove an exception, so the organization, team, user, or artifact inherits its limit again. Proxy admins
    only."""
    return await _cleared(level, target_id, user_api_key_dict)
