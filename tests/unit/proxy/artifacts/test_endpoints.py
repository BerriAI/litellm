import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import Viewer
from litellm.proxy.artifacts.endpoints import ARTIFACT_PAGE_HEADERS, router
from litellm.proxy.artifacts.service import PublishRequest
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.mcp_server import byok_oauth_endpoints
from tests.unit.proxy.artifacts.fakes import db_settings, fake_prisma

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), publish_team_id="team-a")
PAGE = "<script>document.title = document.cookie</script><p>report</p>"


@pytest.fixture
def gateway(monkeypatch):
    """A gateway with artifacts on and database storage. ``sign_in(user_id)`` sets who the browser session is."""
    prisma = fake_prisma()
    session: dict[str, object] = {"user_id": None, "metadata": {}}

    async def live_browser_session_key(request):
        user_id = session["user_id"]
        return None if user_id is None else (user_id, UserAPIKeyAuth(user_id=user_id, metadata=session["metadata"]))

    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}})
    monkeypatch.setattr(byok_oauth_endpoints, "live_browser_session_key", live_browser_session_key)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id=session["user_id"], team_id=UI_SESSION_TOKEN_TEAM_ID
    )
    client = TestClient(app, follow_redirects=False)
    client.prisma = prisma
    client.sign_in = lambda user_id, **metadata: session.update(user_id=user_id, metadata=metadata)
    return client


async def _publish(prisma, config=None, **fields):
    request = PublishRequest.model_validate({"html": PAGE, "title": "Report", **fields})
    return await service.publish_artifact(prisma, config or db_settings(), OWNER, request)


@pytest.mark.asyncio
async def test_owner_gets_the_page_sandboxed_so_it_cannot_use_the_gateway_session(gateway):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")

    response = gateway.get(f"/artifacts/{published.artifact_id}")

    assert (response.status_code, response.text) == (200, PAGE)
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.headers["content-security-policy"] == (
        "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data: blob:; font-src data:; media-src data: blob:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'"
    )
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "private, no-store"


@pytest.mark.asyncio
async def test_signed_in_viewer_without_access_gets_the_same_404_as_for_a_missing_id(gateway):
    published = await _publish(gateway.prisma)
    gateway.sign_in("out")

    denied = gateway.get(f"/artifacts/{published.artifact_id}")
    missing = gateway.get("/artifacts/does-not-exist")

    assert (denied.status_code, denied.json()) == (404, {"detail": "Artifact not found"})
    assert (missing.status_code, missing.json()) == (denied.status_code, denied.json())


@pytest.mark.asyncio
async def test_browser_without_a_session_is_sent_to_sign_in_for_existing_and_missing_ids_alike(gateway):
    published = await _publish(gateway.prisma)

    existing = gateway.get(f"/artifacts/{published.artifact_id}")
    missing = gateway.get("/artifacts/does-not-exist")

    assert existing.status_code == missing.status_code == 303
    assert existing.headers["location"] == f"/sso/key/generate?return_to=%2Fartifacts%2F{published.artifact_id}"
    assert missing.headers["location"] == "/sso/key/generate?return_to=%2Fartifacts%2Fdoes-not-exist"


@pytest.mark.asyncio
async def test_session_that_must_change_its_password_is_sent_to_the_dashboard_for_its_own_artifact(gateway):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner", password_reset_required=True)

    held = gateway.get(f"/artifacts/{published.artifact_id}")
    gateway.sign_in("owner")
    opened = gateway.get(f"/artifacts/{published.artifact_id}")

    assert (held.status_code, held.headers["location"], opened.status_code) == (303, "/ui/", 200)
    assert PAGE not in held.text


@pytest.mark.asyncio
async def test_public_artifact_opens_without_a_session_only_while_public_links_are_allowed(gateway, monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {"allow_public_links": True}})
    published = await _publish(
        gateway.prisma, config=service.ArtifactSettings(allow_public_links=True), visibility="public"
    )

    allowed = gateway.get(f"/artifacts/{published.artifact_id}")
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}})
    blocked = gateway.get(f"/artifacts/{published.artifact_id}")

    assert (allowed.status_code, allowed.text) == (200, PAGE)
    assert allowed.headers["content-security-policy"] == ARTIFACT_PAGE_HEADERS["Content-Security-Policy"]
    assert blocked.status_code == 303


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/artifacts", "/artifacts/{id}", "/artifact/list"])
async def test_routes_answer_404_while_artifacts_are_not_configured(gateway, monkeypatch, path):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")
    monkeypatch.setattr(proxy_server, "general_settings", {})

    assert gateway.get(path.format(id=published.artifact_id)).status_code == 404


def test_list_url_sends_the_browser_to_the_dashboard_tab(gateway):
    response = gateway.get("/artifacts")

    assert (response.status_code, response.headers["location"]) == (303, "/ui/?page=artifacts")


@pytest.mark.asyncio
async def test_list_api_returns_only_what_the_session_user_can_open_and_who_may_edit(gateway):
    private = await _publish(gateway.prisma, title="Private plan", share_with=["guest@example.com"])
    shared = await _publish(gateway.prisma, title="Shared", visibility="org")

    gateway.sign_in("out")
    for_other = gateway.get("/artifact/list").json()
    gateway.sign_in("owner")
    for_owner = gateway.get("/artifact/list").json()

    assert for_other["allow_public_links"] is False
    assert [(a["artifact_id"], a["can_edit"], a["shared_with"]) for a in for_other["artifacts"]] == [
        (shared.artifact_id, False, [])
    ]
    assert {(a["artifact_id"], a["can_edit"], tuple(a["shared_with"])) for a in for_owner["artifacts"]} == {
        (private.artifact_id, True, ("guest@example.com",)),
        (shared.artifact_id, True, ()),
    }


@pytest.mark.asyncio
async def test_list_api_applies_search_tag_and_visibility(gateway):
    wanted = await _publish(gateway.prisma, title="Churn", visibility="org", tags=["finance"])
    await _publish(gateway.prisma, title="Churn", tags=["finance"])
    await _publish(gateway.prisma, title="Revenue", visibility="org", tags=["finance"])
    gateway.sign_in("owner")

    response = gateway.get("/artifact/list", params={"search": "churn", "tag": "Finance", "visibility": "org"})

    assert response.status_code == 200, response.text
    assert ([a["artifact_id"] for a in response.json()["artifacts"]], response.json()["has_more"]) == (
        [wanted.artifact_id],
        False,
    )


@pytest.mark.asyncio
async def test_admin_lists_every_artifact_with_no_filter(gateway):
    published = await _publish(gateway.prisma)
    gateway.sign_in("root")

    response = gateway.get("/artifact/list")

    assert [a["artifact_id"] for a in response.json()["artifacts"]] == [published.artifact_id]


@pytest.mark.asyncio
async def test_key_on_the_dashboard_team_minted_by_someone_else_is_not_a_session(gateway):
    published = await _publish(gateway.prisma)
    gateway.app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="owner", team_id=UI_SESSION_TOKEN_TEAM_ID, created_by="mate"
    )

    listed = gateway.get("/artifact/list")
    deleted = gateway.delete(f"/artifact/{published.artifact_id}")

    assert (listed.json()["artifacts"], deleted.status_code) == ([], 404)
    assert published.artifact_id in gateway.prisma.db.litellm_artifacttable.rows


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["internal_user_viewer", "proxy_admin_viewer"])
async def test_view_only_owner_opens_its_artifact_but_cannot_share_or_delete_it(gateway, role):
    published = await _publish(gateway.prisma)
    gateway.prisma.db.litellm_usertable.users["owner"]["user_role"] = role
    gateway.sign_in("owner")
    path = f"/artifact/{published.artifact_id}"

    listed = gateway.get("/artifact/list").json()["artifacts"]
    changes = [gateway.patch(path, json={"visibility": "org"}), gateway.delete(path)]

    assert [(a["artifact_id"], a["can_edit"]) for a in listed] == [(published.artifact_id, False)]
    assert [r.status_code for r in changes] == [404, 404]
    assert gateway.prisma.db.litellm_artifacttable.rows[published.artifact_id].visibility == "private"


@pytest.mark.asyncio
async def test_view_only_api_key_cannot_share_or_delete_its_users_artifact(gateway):
    published = await _publish(gateway.prisma)
    gateway.app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="owner", team_id="team-a", user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
    )
    path = f"/artifact/{published.artifact_id}"

    changes = [gateway.patch(path, json={"visibility": "org"}), gateway.delete(path)]

    assert [r.status_code for r in changes] == [404, 404]
    assert gateway.prisma.db.litellm_artifacttable.rows[published.artifact_id].visibility == "private"


@pytest.mark.asyncio
async def test_owner_changes_sharing_and_deletes_through_the_api_and_others_get_404(gateway):
    published = await _publish(gateway.prisma)
    path = f"/artifact/{published.artifact_id}"

    gateway.sign_in("out")
    denied = [gateway.patch(path, json={"visibility": "org"}), gateway.delete(path)]
    gateway.sign_in("owner")
    public = gateway.patch(path, json={"visibility": "public"})
    updated = gateway.patch(path, json={"visibility": "org", "share_with": ["guest@example.com"]})
    row = gateway.prisma.db.litellm_artifacttable.rows[published.artifact_id]
    deleted = gateway.delete(path)

    assert [(r.status_code, r.json()) for r in denied] == [(404, {"detail": "Artifact not found"})] * 2
    assert (public.status_code, public.json()) == (400, {"detail": "Public links are disabled on this gateway"})
    assert (updated.status_code, updated.json()["visibility"], updated.json()["shared_with"]) == (
        200,
        "org",
        ["guest@example.com"],
    )
    assert (row.visibility, row.shared_with_user_ids) == ("org", ["guest"])
    assert (deleted.status_code, deleted.json()) == (200, {"artifact_id": published.artifact_id})
    assert gateway.prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_owner_outside_the_gateway_ip_allowlist_is_refused_their_own_artifact(gateway, monkeypatch):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}, "allowed_ips": ["10.0.0.9"]})

    refused = gateway.get(f"/artifacts/{published.artifact_id}")
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}, "allowed_ips": ["testclient"]})
    opened = gateway.get(f"/artifacts/{published.artifact_id}")

    assert (refused.status_code, opened.status_code) == (403, 200)
    assert PAGE not in refused.text
