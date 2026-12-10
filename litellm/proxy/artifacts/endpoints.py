"""JSON routes for artifacts. The dashboard's Artifacts tab and its viewer page are the only clients: a browser
never loads an artifact's HTML from the gateway as a document."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Final, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.service import (
    ARTIFACT_NOT_FOUND,
    Artifact,
    ArtifactSettings,
    ArtifactSharingUpdate,
    OpenedArtifact,
    Refused,
    Viewer,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.control_plane.proxy.access import ControlPlaneAccess, control_plane

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()


class ArtifactListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[Artifact, ...]
    has_more: bool
    allow_public_links: bool
    allow_sharing_with_everyone: bool


def _enabled() -> "tuple[PrismaClient, ArtifactSettings]":
    from litellm.proxy import proxy_server

    settings: Final = service.load_artifact_settings(proxy_server.general_settings_view())
    if settings is None or proxy_server.prisma_client is None:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    return proxy_server.prisma_client, settings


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
) -> ArtifactListResponse:
    """A page of the artifacts the caller can open, newest first. ``has_more`` says another page follows."""
    prisma_client, settings = _enabled()
    viewer: Final = await _viewer(prisma_client, user_api_key_dict)
    sharing: Final = await service.sharing_for(prisma_client, settings)
    page: Final = await service.list_visible(prisma_client, viewer, sharing, offset=offset, search=search)
    return ArtifactListResponse(
        artifacts=page.artifacts,
        has_more=page.has_more,
        allow_public_links=sharing.public_links,
        allow_sharing_with_everyone=sharing.everyone,
    )


@router.get(
    "/public/artifact",
    openapi_extra=control_plane(ControlPlaneAccess.PUBLIC),
    tags=["artifacts"],
    dependencies=_UNCACHED,
)
async def open_public_artifact(artifact_id: str) -> OpenedArtifact:
    """An artifact its owner made public, for a visitor who is not signed in. Answers 404 for every other
    artifact, and for all of them unless the admin set ``allow_public_links``."""
    prisma_client, settings = _enabled()
    if not settings.allow_public_links:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    return await _opened(prisma_client, settings, None, artifact_id)


@router.get("/artifact/{artifact_id}", tags=["artifacts"], dependencies=_UNCACHED)
async def open_artifact(
    artifact_id: str,
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> OpenedArtifact:
    """An artifact with its page. One that does not exist and one the caller may not open answer the same 404."""
    prisma_client, settings = _enabled()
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
    prisma_client, settings = _enabled()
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
    prisma_client, settings = _enabled()
    viewer: Final = await _viewer(prisma_client, user_api_key_dict)
    refused: Final = await service.delete(prisma_client, settings, viewer, artifact_id)
    if refused is not None:
        _raise_public(refused)
    return {"artifact_id": artifact_id}
