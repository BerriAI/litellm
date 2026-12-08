"""Routes for artifacts: the page a browser opens, and the JSON API behind the dashboard's Artifacts tab.

Artifact HTML is model-written, so a link never serves it as the top-level document. The link opens a small page
the gateway writes itself, which says who published the artifact and frames the artifact from the content route.
That frame is sandboxed twice, by its own attribute and by the content route's policy: it runs in an opaque origin,
cannot read the viewer's gateway cookies or call gateway APIs as the viewer, and can load nothing from anywhere
else. The wrapper's ``frame-src 'self'`` then keeps the frame from navigating to another site, which is the one way
a sandboxed page could otherwise send out what it shows or what a viewer types into it.

Both routes authenticate the dashboard session cookie themselves, since a browser opening a link sends no API key.
"""

from collections.abc import Mapping
from html import escape
from typing import TYPE_CHECKING, Annotated, Final, Literal, NoReturn, TypeAlias
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import ANONYMOUS, ArtifactVisibility, Viewer
from litellm.proxy.artifacts.service import (
    ARTIFACT_NOT_FOUND,
    MAX_SEARCH_LENGTH,
    MAX_TAG_LENGTH,
    ArtifactSettings,
    ArtifactSharingUpdate,
    ArtifactSummary,
    Refused,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()

_SHARED_PAGE_HEADERS: Final = {
    "X-Frame-Options": "SAMEORIGIN",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "private, no-store",
}
ARTIFACT_WRAPPER_HEADERS: Final = {
    **_SHARED_PAGE_HEADERS,
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; frame-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'"
    ),
}
ARTIFACT_PAGE_HEADERS: Final = {
    **_SHARED_PAGE_HEADERS,
    "Content-Security-Policy": (
        "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data: blob:; font-src data:; media-src data: blob:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'; webrtc 'block'"
    ),
}
_HTML: Final = "text/html; charset=utf-8"
_PAGE_ROUTE: Final = "/artifacts/{artifact_id}"
DASHBOARD_PATH: Final = "/ui/"
DASHBOARD_ARTIFACTS_PATH: Final = f"{DASHBOARD_PATH}?page=artifacts"
_WRAPPER: Final = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{title}</title>
<style>
html, body {{ height: 100%; margin: 0; }}
body {{ display: flex; flex-direction: column; font: 13px/1.4 system-ui, sans-serif; color: #1f2937; background: #fff; }}
.notice {{ flex: none; padding: 6px 12px; background: #f3f4f6; border-bottom: 1px solid #e5e7eb; }}
.notice b {{ font-weight: 600; }}
iframe {{ flex: 1; width: 100%; border: 0; }}
</style>
</head>
<body>
<div class="notice" role="note">Published through this gateway by user <b>{owner}</b>, not by the gateway itself. \
Never enter a password or an API key on this page.</div>
<iframe title="{title}" src="{content_url}" sandbox="allow-scripts" referrerpolicy="no-referrer"></iframe>
</body>
</html>
"""


_SIGN_IN_FIRST: Final = (
    '<!doctype html><meta charset="utf-8"><body style="font: 14px system-ui, sans-serif; padding: 16px">'
    "Sign in to the gateway again, then reopen this artifact.</body>"
)


def _enabled() -> "tuple[PrismaClient, ArtifactSettings]":
    from litellm.proxy import proxy_server

    settings: Final = service.load_artifact_settings(proxy_server.general_settings_view())
    if settings is None or proxy_server.prisma_client is None:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    return proxy_server.prisma_client, settings


_Session: TypeAlias = Literal["none", "must_change_password", "signed_in"]
_ALLOWED_IPS: Final[TypeAdapter[tuple[str, ...] | None]] = TypeAdapter(tuple[str, ...] | None)


async def _viewer(request: Request, prisma_client: "PrismaClient") -> tuple[Viewer, _Session]:
    """The viewer a browser session stands for, taken from the user of the session key as the dashboard API does.
    A session that must change its password first is held to the password routes everywhere else, so here it
    sees only what an anonymous visitor does. A live session whose user is deleted or deactivated is anonymous
    too, and still counts as signed in so it is not sent round the sign-in pages again."""
    from litellm.proxy.mcp_server.byok_oauth_endpoints import live_browser_session_key

    session: Final = await live_browser_session_key(request)
    if session is None:
        return ANONYMOUS, "none"
    if RouteChecks.password_reset_required(session[1]):
        return ANONYMOUS, "must_change_password"
    return await service.viewer_for_user(prisma_client, session[1].user_id), "signed_in"


def _refuse_what_the_shared_auth_path_refuses(request: Request) -> None:
    """The page routes read the session cookie themselves, so they apply the gateway-wide limits that
    ``user_api_key_auth`` applies to every other route: the ``allowed_ips`` list, with the forwarded address
    trusted on exactly the same condition, the ``allowed_routes`` list, and routes an enterprise setting turned
    off."""
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_utils import (
        _check_valid_ip,  # pyright: ignore[reportPrivateUsage]  # the check the shared auth path runs
    )

    limits: Final = proxy_server.general_settings_view()
    allowed_ips: Final = _ALLOWED_IPS.validate_python(limits.get("allowed_ips"))
    allowed, client_ip = _check_valid_ip(
        None if allowed_ips is None else list(allowed_ips), request, limits.get("use_x_forwarded_for") is True
    )
    if not allowed:
        raise HTTPException(status_code=403, detail=f"Access forbidden: IP address {client_ip} not allowed.")
    if not RouteChecks.is_allowed_on_proxy(_PAGE_ROUTE):
        raise HTTPException(status_code=403, detail=f"Access forbidden: Route {_PAGE_ROUTE} not allowed")
    RouteChecks.check_route_enabled(_PAGE_ROUTE)


def _root_path() -> str:
    from litellm.proxy.middleware.per_request_root_path_middleware import get_request_root_path

    return get_request_root_path().rstrip("/")


def _page_path(artifact_id: str) -> str:
    return f"/artifacts/{quote(artifact_id, safe='')}"


def _sign_in_redirect(path: str) -> RedirectResponse:
    root: Final = _root_path()
    return RedirectResponse(url=f"{root}/sso/key/generate?{urlencode({'return_to': f'{root}{path}'})}", status_code=303)


async def _opened(
    request: Request, artifact_id: str
) -> "tuple[PrismaClient, ArtifactSettings, prisma_models.LiteLLM_ArtifactTable] | Response":
    """The artifact when this browser may open it, else the response that turns it away. One that does not exist
    and one the viewer may not open both answer 404, and a browser with no session is sent to sign in for every
    id, so neither answer says whether the id exists. With public links off, a browser with no session is turned
    away before the database is read. A frame is told to sign in instead of being sent there: the sign-in pages
    refuse to render in a frame, and visiting them drops a dashboard session this route could not see. A route
    listed in ``admin_only_routes`` opens for proxy admins alone, as it does on the shared auth path."""
    prisma_client, settings = _enabled()
    _refuse_what_the_shared_auth_path_refuses(request)
    viewer, session = await _viewer(request, prisma_client)
    if not viewer.is_admin:
        RouteChecks.custom_admin_only_route_check(route=_PAGE_ROUTE)
    artifact: Final = (
        await service.viewable_artifact(prisma_client, settings, viewer, artifact_id)
        if viewer.user_id is not None or settings.allow_public_links
        else None
    )
    if artifact is not None:
        return prisma_client, settings, artifact
    if session == "must_change_password":
        # Signing in again would resume the same held session and loop; the dashboard asks for the new password.
        return RedirectResponse(url=f"{_root_path()}{DASHBOARD_PATH}", status_code=303)
    if session == "none" and request.headers.get("sec-fetch-dest") == "iframe":
        return Response(content=_SIGN_IN_FIRST, status_code=401, media_type=_HTML, headers=ARTIFACT_WRAPPER_HEADERS)
    if session == "none":
        return _sign_in_redirect(_page_path(artifact_id))
    raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)


@router.get("/artifacts", include_in_schema=False)
async def list_artifact_pages() -> Response:
    """The list of artifacts is the dashboard's Artifacts tab, which signs the viewer in itself."""
    _ = _enabled()
    return RedirectResponse(url=f"{_root_path()}{DASHBOARD_ARTIFACTS_PATH}", status_code=303)


async def _api_viewer(prisma_client: "PrismaClient", key: UserAPIKeyAuth) -> Viewer:
    """A dashboard session key stands for its signed-in user, as the session cookie does on the page routes. Any
    other key keeps the reach it has through the MCP tools, including none at all for a key that opted out of
    them."""
    from litellm.proxy.mcp_server.artifact_tools import caller_may_use_artifacts

    if key.team_id == UI_SESSION_TOKEN_TEAM_ID and await service.key_speaks_for_its_user(prisma_client, key):
        return await service.viewer_for_user(prisma_client, key.user_id)
    if not await caller_may_use_artifacts(key):
        return ANONYMOUS
    return await service.viewer_for_key(prisma_client, key)


class ArtifactListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifacts: tuple[ArtifactSummary, ...]
    has_more: bool
    allow_public_links: bool
    allow_sharing_with_everyone: bool


def _raise_public(refused: Refused) -> NoReturn:
    raise HTTPException(status_code=404 if refused.not_found else 400, detail=refused.reason)


@router.get("/artifact/list", tags=["artifacts"])
async def list_artifacts(
    user_api_key_dict: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
    search: Annotated[str, Query(max_length=MAX_SEARCH_LENGTH)] = "",
    tag: Annotated[str, Query(max_length=MAX_TAG_LENGTH)] = "",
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
    audience: Final = await service.audience_for(prisma_client, settings)
    return ArtifactListResponse(
        artifacts=page.artifacts,
        has_more=page.has_more,
        allow_public_links=audience.public_links,
        allow_sharing_with_everyone=audience.everyone or viewer.is_admin,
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
    updated: Final = await service.update_artifact(prisma_client, settings, viewer, artifact_id, data)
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
    """Delete an artifact and its stored page. Only its owner or a proxy admin may."""
    prisma_client, settings = _enabled()
    viewer: Final = await _api_viewer(prisma_client, user_api_key_dict)
    refused: Final = await service.delete_artifact(prisma_client, settings, viewer, artifact_id)
    if refused is not None:
        _raise_public(refused)
    return {"artifact_id": artifact_id}


@router.get(_PAGE_ROUTE, include_in_schema=False)
async def view_artifact(artifact_id: str, request: Request) -> Response:
    """The page a link opens: the gateway's own wrapper around the artifact, which carries no script and frames
    the artifact from the content route."""
    opened: Final = await _opened(request, artifact_id)
    if isinstance(opened, Response):
        return opened
    artifact: Final = opened[2]
    return Response(
        content=_WRAPPER.format(
            title=escape(artifact.title),
            owner=escape(artifact.user_id),
            content_url=escape(f"{_root_path()}{_page_path(artifact_id)}/content"),
        ),
        media_type=_HTML,
        headers=ARTIFACT_WRAPPER_HEADERS,
    )


@router.get(f"{_PAGE_ROUTE}/content", include_in_schema=False)
async def view_artifact_content(artifact_id: str, request: Request) -> Response:
    """The artifact itself, served only into a frame. A browser says what a request is for in ``Sec-Fetch-Dest``,
    which a page cannot forge, so a link straight to this route lands on the wrapper and the model-written page
    is never the top-level document, where nothing could stop it navigating away."""
    if request.headers.get("sec-fetch-dest") != "iframe":
        _ = _enabled()
        return RedirectResponse(url=f"{_root_path()}{_page_path(artifact_id)}", status_code=303)
    opened: Final = await _opened(request, artifact_id)
    if isinstance(opened, Response):
        return opened
    prisma_client, settings, artifact = opened
    try:
        html: Final = await service.stored_page(prisma_client, settings, artifact)
    except Exception as error:  # noqa: BLE001  # whatever the storage raised may name buckets or accounts
        verbose_proxy_logger.exception("Could not read the stored page of artifact %s: %s", artifact_id, error)
        raise HTTPException(status_code=502, detail="The stored page could not be read") from error
    return Response(content=html, media_type=_HTML, headers=ARTIFACT_PAGE_HEADERS)
