"""Routes for artifacts: the page a browser opens, and the JSON API behind the dashboard's Artifacts tab.

The page route authenticates the dashboard session cookie itself, since a browser opening a link sends no API key.
Artifact HTML is model-written, so it is served sandboxed with every outside resource denied: the page runs in an
opaque origin, cannot read the viewer's gateway cookies or call gateway APIs as the viewer, and can be framed only
by the dashboard.
"""

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Final
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, ConfigDict

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import ANONYMOUS, ArtifactVisibility, Viewer
from litellm.proxy.artifacts.service import (
    ARTIFACT_NOT_FOUND,
    ArtifactError,
    ArtifactSettings,
    ArtifactSharingUpdate,
    ArtifactSummary,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()

ARTIFACT_PAGE_HEADERS: Final = {
    "Content-Security-Policy": (
        "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data: blob:; font-src data:; media-src data: blob:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "private, no-store",
}
DASHBOARD_PATH: Final = "/ui/"
DASHBOARD_ARTIFACTS_PATH: Final = f"{DASHBOARD_PATH}?page=artifacts"


def _enabled() -> "tuple[PrismaClient, ArtifactSettings]":
    from litellm.proxy import proxy_server

    settings: Final = service.load_artifact_settings(proxy_server.general_settings_view())
    if settings is None or proxy_server.prisma_client is None:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    return proxy_server.prisma_client, settings


async def _viewer(request: Request, prisma_client: "PrismaClient") -> tuple[Viewer, bool]:
    """The viewer a browser session stands for, and whether that session must change its password first. Such a
    session is held to the password routes everywhere else, so here it sees only what an anonymous visitor does."""
    from litellm.proxy.mcp_server.byok_oauth_endpoints import live_browser_session_key

    session: Final = await live_browser_session_key(request)
    if session is None:
        return ANONYMOUS, False
    if RouteChecks.password_reset_required(session[1]):
        return ANONYMOUS, True
    return await service.viewer_for_user(prisma_client, session[0]), False


class _IpLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    allowed_ips: list[str] | None = None
    use_x_forwarded_for: bool | None = False


def _refuse_disallowed_ip(request: Request) -> None:
    """The page route reads the session cookie itself, so it applies the gateway's ``allowed_ips`` list that
    ``user_api_key_auth`` applies to every other route."""
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_utils import (
        _check_valid_ip,  # pyright: ignore[reportPrivateUsage]  # the check the shared auth path runs
    )

    limits: Final = _IpLimits.model_validate(proxy_server.general_settings_view())
    allowed, client_ip = _check_valid_ip(limits.allowed_ips, request, limits.use_x_forwarded_for)
    if not allowed:
        raise HTTPException(status_code=403, detail=f"Access forbidden: IP address {client_ip} not allowed.")


def _root_path() -> str:
    from litellm.proxy.middleware.per_request_root_path_middleware import get_request_root_path

    return get_request_root_path().rstrip("/")


def _sign_in_redirect(path: str) -> RedirectResponse:
    root: Final = _root_path()
    return RedirectResponse(url=f"{root}/sso/key/generate?{urlencode({'return_to': f'{root}{path}'})}", status_code=303)


@router.get("/artifacts", include_in_schema=False)
async def list_artifact_pages() -> Response:
    """The list of artifacts is the dashboard's Artifacts tab, which signs the viewer in itself."""
    _ = _enabled()
    return RedirectResponse(url=f"{_root_path()}{DASHBOARD_ARTIFACTS_PATH}", status_code=303)


VIEW_ONLY_KEY_ROLES: Final = frozenset(
    {LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY}
)


async def _api_viewer(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer:
    """A dashboard session key stands for its signed-in user, as the session cookie does on the page route. Any
    other key keeps the reach it has through the MCP tools."""
    if key.team_id == UI_SESSION_TOKEN_TEAM_ID and await service.key_speaks_for_its_user(prisma_client, key):
        return await service.viewer_for_user(prisma_client, key.user_id)
    viewer: Final = await service.viewer_for_key(prisma_client, key)
    return replace(viewer, read_only=key.user_role in VIEW_ONLY_KEY_ROLES)


class ArtifactListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[ArtifactSummary, ...]
    has_more: bool
    allow_public_links: bool


def _refused(error: ArtifactError) -> HTTPException:
    message: Final = str(error)
    return HTTPException(status_code=404 if message == ARTIFACT_NOT_FOUND else 400, detail=message)


@router.get("/artifact/list", tags=["artifacts"])
async def list_artifacts(
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
    search: str = "",
    tag: str = "",
    visibility: ArtifactVisibility | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ArtifactListResponse:
    """A page of the artifacts the caller can open, newest first, filtered by title or description text, tag and
    visibility. ``has_more`` says another page follows at the next ``offset``."""
    prisma_client, settings = _enabled()
    viewer: Final = await _api_viewer(prisma_client, user_api_key_dict)
    page: Final = await service.list_artifacts(
        prisma_client, settings, viewer, search=search, tag=tag, visibility=visibility, offset=offset
    )
    return ArtifactListResponse(
        artifacts=page.artifacts,
        has_more=page.has_more,
        allow_public_links=settings.allow_public_links,
    )


@router.patch("/artifact/{artifact_id}", tags=["artifacts"])
async def update_artifact(
    artifact_id: str,
    data: ArtifactSharingUpdate,
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> ArtifactSummary:
    """Change who can open an artifact. Only its owner or a proxy admin may."""
    prisma_client, settings = _enabled()
    viewer: Final = await _api_viewer(prisma_client, user_api_key_dict)
    try:
        return await service.update_artifact(prisma_client, settings, viewer, artifact_id, data)
    except ArtifactError as error:
        raise _refused(error) from error


@router.delete("/artifact/{artifact_id}", tags=["artifacts"])
async def delete_artifact(
    artifact_id: str,
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> dict[str, str]:
    """Delete an artifact and its stored page. Only its owner or a proxy admin may."""
    prisma_client, settings = _enabled()
    viewer: Final = await _api_viewer(prisma_client, user_api_key_dict)
    try:
        await service.delete_artifact(prisma_client, settings, viewer, artifact_id)
    except ArtifactError as error:
        raise _refused(error) from error
    return {"artifact_id": artifact_id}


@router.get("/artifacts/{artifact_id}", include_in_schema=False)
async def view_artifact(artifact_id: str, request: Request) -> Response:
    """An artifact that does not exist and one the viewer may not open both answer 404. A browser with no
    session is sent to sign in for every id, so the redirect says nothing about whether the id exists."""
    prisma_client, settings = _enabled()
    _refuse_disallowed_ip(request)
    viewer, must_change_password = await _viewer(request, prisma_client)
    html: Final = await service.read_artifact_html(prisma_client, settings, viewer, artifact_id)
    if html is not None:
        return Response(content=html, media_type="text/html; charset=utf-8", headers=ARTIFACT_PAGE_HEADERS)
    if must_change_password:
        # Signing in again would resume the same held session and loop; the dashboard asks for the new password.
        return RedirectResponse(url=f"{_root_path()}{DASHBOARD_PATH}", status_code=303)
    if viewer.user_id is None:
        return _sign_in_redirect(f"/artifacts/{artifact_id}")
    raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
