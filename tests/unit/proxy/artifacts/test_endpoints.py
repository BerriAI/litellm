from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import Viewer
from litellm.proxy.artifacts.endpoints import ARTIFACT_PAGE_HEADERS, router
from litellm.proxy.artifacts.service import ArtifactSettings, ArtifactSummary, PublishRequest, Refused
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.state_cache import StateCache
from litellm.proxy.mcp_server import byok_oauth_endpoints
from tests.unit.proxy.artifacts.fakes import db_settings, fake_prisma

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), publish_team_id="team-a")
PAGE = "<script>document.title = document.cookie</script><p>report</p>"
INTO_A_FRAME = {"sec-fetch-dest": "iframe"}


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> TestClient:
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


def _keep_organizations_apart(gateway: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """What an admin saving ``scope_user_search_to_org`` does: the stored setting changes and its cache with it."""
    gateway.prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}
    monkeypatch.setattr(proxy_server, "ui_settings_cache", StateCache())


async def _publish(
    prisma: SimpleNamespace, config: ArtifactSettings | None = None, **fields: object
) -> ArtifactSummary:
    request = PublishRequest.model_validate({"html": PAGE, "title": "Report", **fields})
    published = await service.publish_artifact(prisma, config or db_settings(), OWNER, request)
    assert not isinstance(published, Refused), published.reason
    return published


@pytest.mark.asyncio
async def test_the_link_opens_a_gateway_written_wrapper_that_frames_the_page_and_cannot_be_led_off_the_gateway(
    gateway,
):
    published = await _publish(gateway.prisma, title='Q4 <script>alert(1)</script> "report"')
    gateway.sign_in("owner")

    wrapper = gateway.get(f"/artifacts/{published.artifact_id}")

    assert wrapper.status_code == 200
    assert PAGE not in wrapper.text and "<script" not in wrapper.text
    assert "Q4 &lt;script&gt;alert(1)&lt;/script&gt; &quot;report&quot;" in wrapper.text
    assert "by user <b>owner</b>" in wrapper.text
    assert f'src="/artifacts/{published.artifact_id}/content" sandbox="allow-scripts"' in wrapper.text
    assert wrapper.headers["content-security-policy"] == (
        "default-src 'none'; style-src 'unsafe-inline'; frame-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'"
    )
    assert wrapper.headers["x-frame-options"] == "SAMEORIGIN"
    assert wrapper.headers["cache-control"] == "private, no-store"


@pytest.mark.asyncio
async def test_the_page_is_served_into_the_frame_sandboxed_so_it_cannot_use_the_gateway_session(gateway):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")

    response = gateway.get(f"/artifacts/{published.artifact_id}/content", headers=INTO_A_FRAME)

    assert (response.status_code, response.text) == (200, PAGE)
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.headers["content-security-policy"] == (
        "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data: blob:; font-src data:; media-src data: blob:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'; webrtc 'block'"
    )
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "private, no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize("destination", [None, "document", "empty", "frame", "embed"])
async def test_the_page_is_never_served_as_the_top_level_document(gateway, destination):
    """Opened directly, nothing could stop the page navigating away with what it shows, so anything that is not
    a frame load is sent to the wrapper."""
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")

    response = gateway.get(
        f"/artifacts/{published.artifact_id}/content",
        headers={"sec-fetch-dest": destination} if destination else {},
    )

    assert (response.status_code, response.headers["location"]) == (303, f"/artifacts/{published.artifact_id}")
    assert PAGE not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/artifacts/{id}", "/artifacts/{id}/content"])
async def test_signed_in_viewer_without_access_gets_the_same_404_as_for_a_missing_id(gateway, path):
    published = await _publish(gateway.prisma)
    gateway.sign_in("out")

    denied = gateway.get(path.format(id=published.artifact_id), headers=INTO_A_FRAME)
    missing = gateway.get(path.format(id="does-not-exist"), headers=INTO_A_FRAME)

    assert (denied.status_code, denied.json()) == (404, {"detail": "Artifact not found"})
    assert (missing.status_code, missing.json()) == (denied.status_code, denied.json())


@pytest.mark.asyncio
async def test_browser_without_a_session_is_sent_to_sign_in_for_existing_and_missing_ids_alike(gateway):
    published = await _publish(gateway.prisma)
    lookups = []
    find_unique = gateway.prisma.db.litellm_artifacttable.find_unique

    async def recording_find_unique(where):
        lookups.append(where)
        return await find_unique(where)

    gateway.prisma.db.litellm_artifacttable.find_unique = recording_find_unique

    existing = gateway.get(f"/artifacts/{published.artifact_id}")
    missing = gateway.get("/artifacts/does-not-exist")

    assert existing.status_code == missing.status_code == 303
    assert existing.headers["location"] == f"/sso/key/generate?return_to=%2Fartifacts%2F{published.artifact_id}"
    assert missing.headers["location"] == "/sso/key/generate?return_to=%2Fartifacts%2Fdoes-not-exist"
    assert lookups == [], "with public links off, a browser with no session costs no database read"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/artifacts/{id}", "/artifacts/{id}/content"])
async def test_a_frame_without_a_session_is_told_to_sign_in_and_is_not_sent_to_the_sign_in_pages(gateway, path):
    """The sign-in pages refuse to render in a frame, and visiting them clears a dashboard session cookie that
    this route could not see, which would log the viewer out of the dashboard that framed the artifact."""
    published = await _publish(gateway.prisma)

    existing = gateway.get(path.format(id=published.artifact_id), headers=INTO_A_FRAME)
    missing = gateway.get(path.format(id="does-not-exist"), headers=INTO_A_FRAME)

    assert (existing.status_code, "location" in existing.headers) == (401, False)
    assert (missing.status_code, missing.text) == (existing.status_code, existing.text)
    assert "Sign in to the gateway again" in existing.text and PAGE not in existing.text


@pytest.mark.asyncio
async def test_session_that_must_change_its_password_is_sent_to_the_dashboard_for_its_own_artifact(gateway):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner", password_reset_required=True)

    held = gateway.get(f"/artifacts/{published.artifact_id}/content", headers=INTO_A_FRAME)
    gateway.sign_in("owner")
    opened = gateway.get(f"/artifacts/{published.artifact_id}/content", headers=INTO_A_FRAME)

    assert (held.status_code, held.headers["location"], opened.status_code) == (303, "/ui/", 200)
    assert PAGE not in held.text


@pytest.mark.asyncio
@pytest.mark.parametrize("gone", ["deactivated", "deleted"])
async def test_a_live_session_of_a_user_who_is_gone_gets_404_and_is_not_sent_round_the_sign_in_pages(gateway, gone):
    """Signing in again would resume the same session, so a redirect here would loop."""
    published = await _publish(gateway.prisma)
    users = gateway.prisma.db.litellm_usertable.users
    if gone == "deleted":
        del users["owner"]
    else:
        users["owner"]["metadata"] = {"scim_active": False}
    gateway.sign_in("owner")

    responses = [
        gateway.get(f"/artifacts/{published.artifact_id}"),
        gateway.get(f"/artifacts/{published.artifact_id}/content", headers=INTO_A_FRAME),
    ]

    assert [(r.status_code, r.json()) for r in responses] == [(404, {"detail": "Artifact not found"})] * 2


@pytest.mark.asyncio
async def test_public_artifact_opens_without_a_session_only_while_public_links_are_allowed(gateway, monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {"allow_public_links": True}})
    published = await _publish(
        gateway.prisma, config=service.ArtifactSettings(allow_public_links=True), visibility="public"
    )
    content = f"/artifacts/{published.artifact_id}/content"

    allowed = [gateway.get(f"/artifacts/{published.artifact_id}"), gateway.get(content, headers=INTO_A_FRAME)]
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}})
    blocked = [gateway.get(f"/artifacts/{published.artifact_id}"), gateway.get(content, headers=INTO_A_FRAME)]

    assert [r.status_code for r in allowed] == [200, 200]
    assert allowed[1].text == PAGE
    assert allowed[1].headers["content-security-policy"] == ARTIFACT_PAGE_HEADERS["Content-Security-Policy"]
    assert [r.status_code for r in blocked] == [303, 401]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/artifacts", "/artifacts/{id}", "/artifacts/{id}/content", "/artifact/list"])
async def test_routes_answer_404_while_artifacts_are_not_configured(gateway, monkeypatch, path):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")
    monkeypatch.setattr(proxy_server, "general_settings", {})

    assert gateway.get(path.format(id=published.artifact_id)).status_code == 404
    assert gateway.get(path.format(id=published.artifact_id), headers=INTO_A_FRAME).status_code == 404


def test_list_url_sends_the_browser_to_the_dashboard_tab(gateway):
    response = gateway.get("/artifacts")

    assert (response.status_code, response.headers["location"]) == (303, "/ui/?page=artifacts")


@pytest.mark.asyncio
async def test_a_page_whose_storage_cannot_be_read_answers_502_without_saying_why(gateway):
    published = await _publish(gateway.prisma)
    gateway.prisma.db.litellm_managedfilecontenttable.rows.clear()
    gateway.sign_in("owner")

    response = gateway.get(f"/artifacts/{published.artifact_id}/content", headers=INTO_A_FRAME)

    assert (response.status_code, response.json()) == (502, {"detail": "The stored page could not be read"})


@pytest.mark.asyncio
async def test_list_api_returns_only_what_the_session_user_can_open_and_who_may_edit(gateway):
    private = await _publish(gateway.prisma, title="Private plan", share_with=["guest"])
    shared = await _publish(gateway.prisma, title="Shared", visibility="org")

    gateway.sign_in("out")
    for_other = gateway.get("/artifact/list").json()
    gateway.sign_in("owner")
    for_owner = gateway.get("/artifact/list").json()

    assert (for_other["allow_public_links"], for_other["allow_sharing_with_everyone"]) == (False, True)
    assert [(a["artifact_id"], a["can_edit"], a["shared_with"]) for a in for_other["artifacts"]] == [
        (shared.artifact_id, False, [])
    ]
    assert sorted(((a["artifact_id"], a["can_edit"], a["shared_with"]) for a in for_owner["artifacts"]), key=str) == (
        sorted(
            [
                (private.artifact_id, True, [{"user_id": "guest", "user_email": "Guest@Example.com"}]),
                (shared.artifact_id, True, []),
            ],
            key=str,
        )
    )


@pytest.mark.asyncio
async def test_list_api_applies_search_tag_and_visibility(gateway):
    wanted = await _publish(gateway.prisma, title="Churn", visibility="org", tags=["finance"])
    await _publish(gateway.prisma, title="Churn", tags=["finance"])
    await _publish(gateway.prisma, title="Revenue", visibility="org", tags=["finance"])
    gateway.sign_in("owner")

    response = gateway.get("/artifact/list", params={"search": "churn", "tag": "Finance", "visibility": "org"})
    too_long = gateway.get("/artifact/list", params={"search": "x" * 201})

    assert response.status_code == 200, response.text
    assert ([a["artifact_id"] for a in response.json()["artifacts"]], response.json()["has_more"]) == (
        [wanted.artifact_id],
        False,
    )
    assert too_long.status_code == 422


@pytest.mark.asyncio
async def test_admin_lists_every_artifact_with_no_filter(gateway):
    published = await _publish(gateway.prisma)
    gateway.sign_in("root")

    response = gateway.get("/artifact/list")

    assert [a["artifact_id"] for a in response.json()["artifacts"]] == [published.artifact_id]


@pytest.mark.asyncio
async def test_organizations_kept_apart_turn_sharing_with_everyone_off_for_everyone_but_a_proxy_admin(
    gateway, monkeypatch
):
    """On such a gateway a page shared with every signed-in user would cross the organizations."""
    shared = await _publish(gateway.prisma, title="Shared before", visibility="org")
    path = f"/artifact/{shared.artifact_id}"
    _keep_organizations_apart(gateway, monkeypatch)

    gateway.sign_in("out")
    for_other = gateway.get("/artifact/list").json()
    opened_by_other = gateway.get(f"/artifacts/{shared.artifact_id}/content", headers=INTO_A_FRAME)
    gateway.sign_in("owner")
    for_owner = gateway.get("/artifact/list").json()
    made_private = gateway.patch(path, json={"visibility": "private"})
    shared_again = gateway.patch(path, json={"visibility": "org"})
    gateway.sign_in("root")
    for_admin = gateway.get("/artifact/list").json()
    by_admin = gateway.patch(path, json={"visibility": "org"})
    gateway.sign_in("out")
    opened_once_an_admin_shared_it = gateway.get(f"/artifacts/{shared.artifact_id}/content", headers=INTO_A_FRAME)

    assert (for_other["artifacts"], for_other["allow_sharing_with_everyone"]) == ([], False)
    assert opened_by_other.status_code == 404
    assert for_owner["allow_sharing_with_everyone"] is False
    assert (made_private.status_code, shared_again.status_code) == (200, 400)
    assert "only a proxy admin can share a page with every signed-in user" in shared_again.json()["detail"]
    assert (for_admin["allow_sharing_with_everyone"], by_admin.status_code) == (True, 200)
    assert (opened_once_an_admin_shared_it.status_code, opened_once_an_admin_shared_it.text) == (200, PAGE)


@pytest.mark.asyncio
async def test_a_page_a_proxy_admin_shares_with_everyone_opens_and_is_listed_on_a_gateway_that_keeps_organizations_apart(
    gateway, monkeypatch
):
    admin = Viewer(user_id="root", is_admin=True)
    request = PublishRequest.model_validate({"html": PAGE, "title": "Notice"})
    _keep_organizations_apart(gateway, monkeypatch)
    notice = await service.publish_artifact(gateway.prisma, db_settings(), admin, request)

    gateway.sign_in("root")
    shared = gateway.patch(f"/artifact/{notice.artifact_id}", json={"visibility": "org"})
    gateway.sign_in("out")
    opened = gateway.get(f"/artifacts/{notice.artifact_id}/content", headers=INTO_A_FRAME)
    listed = [listed["artifact_id"] for listed in gateway.get("/artifact/list").json()["artifacts"]]
    gateway.sign_in(None)
    anonymous = gateway.get(f"/artifacts/{notice.artifact_id}")

    assert shared.status_code == 200, shared.text
    assert (opened.status_code, opened.text, listed) == (200, PAGE, [notice.artifact_id])
    assert anonymous.status_code == 303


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
async def test_an_api_key_that_opted_out_of_mcp_servers_gets_nothing_from_the_json_api_either(gateway):
    published = await _publish(gateway.prisma)
    gateway.app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="owner",
        team_id="team-a",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="p1", mcp_servers=["no-mcp-servers"]),
    )
    path = f"/artifact/{published.artifact_id}"

    listed = gateway.get("/artifact/list")
    changes = [gateway.patch(path, json={"visibility": "org"}), gateway.delete(path)]

    assert (listed.json()["artifacts"], [r.status_code for r in changes]) == ([], [404, 404])
    assert gateway.prisma.db.litellm_artifacttable.rows[published.artifact_id].visibility == "private"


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
    by_email = gateway.patch(path, json={"share_with": ["guest@example.com"]})
    updated = gateway.patch(path, json={"visibility": "org", "share_with": ["guest"]})
    row = gateway.prisma.db.litellm_artifacttable.rows[published.artifact_id]
    deleted = gateway.delete(path)

    assert [(r.status_code, r.json()) for r in denied] == [(404, {"detail": "Artifact not found"})] * 2
    assert (public.status_code, public.json()) == (400, {"detail": "Public links are disabled on this gateway"})
    assert (by_email.status_code, "guest@example.com" in by_email.json()["detail"]) == (400, True)
    assert (updated.status_code, updated.json()["visibility"], updated.json()["shared_with"]) == (
        200,
        "org",
        [{"user_id": "guest", "user_email": "Guest@Example.com"}],
    )
    assert (row.visibility, row.shared_with_user_ids) == ("org", ["guest"])
    assert (deleted.status_code, deleted.json()) == (200, {"artifact_id": published.artifact_id})
    assert gateway.prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/artifacts/{id}", "/artifacts/{id}/content"])
async def test_owner_outside_the_gateway_ip_allowlist_is_refused_their_own_artifact(gateway, monkeypatch, path):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")
    url = path.format(id=published.artifact_id)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}, "allowed_ips": ["10.0.0.9"]})

    refused = gateway.get(url, headers=INTO_A_FRAME)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}, "allowed_ips": ["testclient"]})
    opened = gateway.get(url, headers=INTO_A_FRAME)

    assert (refused.status_code, opened.status_code) == (403, 200)
    assert PAGE not in refused.text


@pytest.mark.asyncio
@pytest.mark.parametrize(("use_x_forwarded_for", "status"), [(True, 200), ("true", 403), (1, 403), (False, 403)])
async def test_a_forwarded_address_passes_the_ip_allowlist_only_when_the_shared_auth_path_would_trust_it(
    gateway, monkeypatch, use_x_forwarded_for, status
):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"artifact_settings": {}, "allowed_ips": ["10.0.0.9"], "use_x_forwarded_for": use_x_forwarded_for},
    )

    response = gateway.get(f"/artifacts/{published.artifact_id}", headers={"x-forwarded-for": "10.0.0.9"})

    assert response.status_code == status


@pytest.mark.asyncio
async def test_a_gateway_limited_to_allowed_routes_serves_artifact_pages_only_when_their_route_is_listed(
    gateway, monkeypatch
):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")
    monkeypatch.setattr(
        proxy_server, "general_settings", {"artifact_settings": {}, "allowed_routes": ["/chat/completions"]}
    )

    refused = gateway.get(f"/artifacts/{published.artifact_id}")
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"artifact_settings": {}, "allowed_routes": ["/chat/completions", "/artifacts/{artifact_id}"]},
    )
    opened = gateway.get(f"/artifacts/{published.artifact_id}")

    assert (refused.status_code, opened.status_code) == (403, 200)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/artifacts/{id}", "/artifacts/{id}/content"])
async def test_an_artifact_route_marked_admin_only_opens_for_a_proxy_admin_alone(gateway, monkeypatch, path):
    published = await _publish(gateway.prisma, visibility="org")
    url = path.format(id=published.artifact_id)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(
        proxy_server, "general_settings", {"artifact_settings": {}, "admin_only_routes": ["/artifacts/{artifact_id}"]}
    )

    gateway.sign_in("mate")
    by_user = gateway.get(url, headers=INTO_A_FRAME)
    gateway.sign_in("root")
    by_admin = gateway.get(url, headers=INTO_A_FRAME)

    assert (by_user.status_code, by_admin.status_code) == (403, 200)
    assert PAGE not in by_user.text
