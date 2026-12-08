"""Browser routes for artifacts: the page itself and the list of pages the signed-in viewer can open.

These routes authenticate the dashboard session cookie themselves, since a browser opening a link sends no API
key. Artifact HTML is model-written, so it is served sandboxed: the page runs in an opaque origin and cannot read
the viewer's gateway cookies or call gateway APIs as the viewer.
"""

from collections.abc import Sequence
from html import escape
from typing import TYPE_CHECKING, Final
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import ANONYMOUS, Viewer
from litellm.proxy.artifacts.service import ARTIFACT_NOT_FOUND, ArtifactSettings, ArtifactSummary

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()

ARTIFACT_PAGE_HEADERS: Final = {
    "Content-Security-Policy": "sandbox allow-scripts",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "private, no-store",
}
_LIST_PAGE_HEADERS: Final = {
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "private, no-store",
}
_LIST_PAGE_STYLE: Final = (
    "body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1f2937}"
    "form{display:flex;gap:.5rem;margin:1rem 0}input{padding:.4rem;flex:1}"
    "li{margin:.9rem 0;list-style:none}ul{padding:0}small{color:#6b7280}"
    ".tag{background:#eef2ff;border-radius:.6rem;padding:0 .5rem;margin-right:.3rem;font-size:.8rem}"
)


def _enabled() -> "tuple[PrismaClient, ArtifactSettings]":
    from litellm.proxy import proxy_server

    settings: Final = service.load_artifact_settings(proxy_server.general_settings_view())
    if settings is None or proxy_server.prisma_client is None:
        raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
    return proxy_server.prisma_client, settings


async def _viewer(request: Request, prisma_client: "PrismaClient") -> Viewer:
    from litellm.proxy.mcp_server.byok_oauth_endpoints import live_browser_session_key

    session: Final = await live_browser_session_key(request)
    if session is None:
        return ANONYMOUS
    return await service.viewer_for_user(prisma_client, session[0])


def _root_path() -> str:
    from litellm.proxy.middleware.per_request_root_path_middleware import get_request_root_path

    return get_request_root_path().rstrip("/")


def _sign_in_redirect(path: str) -> RedirectResponse:
    root: Final = _root_path()
    return RedirectResponse(url=f"{root}/sso/key/generate?{urlencode({'return_to': f'{root}{path}'})}", status_code=303)


def _list_item(artifact: ArtifactSummary) -> str:
    tags: Final = "".join(f'<span class="tag">{escape(tag)}</span>' for tag in artifact.tags)
    owner: Final = "you" if artifact.is_owner else escape(artifact.owner_user_id)
    return (
        f'<li><a href="{_root_path()}/artifacts/{escape(artifact.artifact_id, quote=True)}">'
        f"{escape(artifact.title)}</a> {tags}<br>"
        f"<small>{escape(artifact.description or '')}</small><br>"
        f"<small>{escape(artifact.visibility)} · owner: {owner} · updated {escape(artifact.updated_at or '')}"
        "</small></li>"
    )


def _list_page(artifacts: Sequence[ArtifactSummary], search: str, tag: str) -> str:
    items: Final = "".join(_list_item(artifact) for artifact in artifacts) or "<li>No artifacts found.</li>"
    return (
        '<!doctype html><html><head><meta charset="utf-8"><title>Artifacts</title>'
        f"<style>{_LIST_PAGE_STYLE}</style></head><body><h1>Artifacts</h1>"
        '<form method="get">'
        f'<input name="search" placeholder="Search title or description" value="{escape(search, quote=True)}">'
        f'<input name="tag" placeholder="Tag" value="{escape(tag, quote=True)}">'
        f"<button>Filter</button></form><ul>{items}</ul></body></html>"
    )


@router.get("/artifacts", include_in_schema=False)
async def list_artifact_pages(request: Request, search: str = "", tag: str = "") -> Response:
    prisma_client, settings = _enabled()
    viewer: Final = await _viewer(request, prisma_client)
    if viewer.user_id is None:
        return _sign_in_redirect("/artifacts")
    artifacts: Final = await service.list_artifacts(prisma_client, settings, viewer, search=search, tag=tag)
    return HTMLResponse(_list_page(artifacts, search, tag), headers=_LIST_PAGE_HEADERS)


@router.get("/artifacts/{artifact_id}", include_in_schema=False)
async def view_artifact(artifact_id: str, request: Request) -> Response:
    """An artifact that does not exist and one the viewer may not open both answer 404. A browser with no
    session is sent to sign in for every id, so the redirect says nothing about whether the id exists."""
    prisma_client, settings = _enabled()
    viewer: Final = await _viewer(request, prisma_client)
    html: Final = await service.read_artifact_html(prisma_client, settings, viewer, artifact_id)
    if html is not None:
        return Response(content=html, media_type="text/html; charset=utf-8", headers=ARTIFACT_PAGE_HEADERS)
    if viewer.user_id is None:
        return _sign_in_redirect(f"/artifacts/{artifact_id}")
    raise HTTPException(status_code=404, detail=ARTIFACT_NOT_FOUND)
