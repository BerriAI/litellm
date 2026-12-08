import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import Viewer
from litellm.proxy.artifacts.endpoints import router
from litellm.proxy.artifacts.service import PublishRequest
from litellm.proxy.mcp_server import byok_oauth_endpoints
from tests.unit.proxy.artifacts.fakes import db_settings, fake_prisma

OWNER = Viewer(user_id="owner", email="owner@example.com", team_ids=frozenset({"team-a"}))
PAGE = "<script>document.title = document.cookie</script><p>report</p>"


@pytest.fixture
def gateway(monkeypatch):
    """A gateway with artifacts on and database storage. ``sign_in(user_id)`` sets who the browser session is."""
    prisma = fake_prisma({"owner": {"user_email": "owner@example.com", "teams": ["team-a"]}, "out": {}})
    session: dict[str, str | None] = {"user_id": None}

    async def live_browser_session_key(request):
        user_id = session["user_id"]
        return None if user_id is None else (user_id, UserAPIKeyAuth(user_id=user_id))

    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}})
    monkeypatch.setattr(byok_oauth_endpoints, "live_browser_session_key", live_browser_session_key)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app, follow_redirects=False)
    client.prisma = prisma
    client.sign_in = lambda user_id: session.update(user_id=user_id)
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
    assert response.headers["content-security-policy"] == "sandbox allow-scripts"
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
async def test_public_artifact_opens_without_a_session_only_while_public_links_are_allowed(gateway, monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {"allow_public_links": True}})
    published = await _publish(
        gateway.prisma, config=service.ArtifactSettings(allow_public_links=True), visibility="public"
    )

    allowed = gateway.get(f"/artifacts/{published.artifact_id}")
    monkeypatch.setattr(proxy_server, "general_settings", {"artifact_settings": {}})
    blocked = gateway.get(f"/artifacts/{published.artifact_id}")

    assert (allowed.status_code, allowed.text) == (200, PAGE)
    assert allowed.headers["content-security-policy"] == "sandbox allow-scripts"
    assert blocked.status_code == 303


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/artifacts", "/artifacts/{id}"])
async def test_routes_answer_404_while_artifacts_are_not_configured(gateway, monkeypatch, path):
    published = await _publish(gateway.prisma)
    gateway.sign_in("owner")
    monkeypatch.setattr(proxy_server, "general_settings", {})

    assert gateway.get(path.format(id=published.artifact_id)).status_code == 404


def test_list_page_sends_a_browser_without_a_session_to_sign_in(gateway):
    response = gateway.get("/artifacts")

    assert (response.status_code, response.headers["location"]) == (303, "/sso/key/generate?return_to=%2Fartifacts")


@pytest.mark.asyncio
async def test_list_page_shows_only_what_the_viewer_can_open_and_escapes_what_the_model_wrote(gateway):
    private = await _publish(gateway.prisma, title="Private plan")
    shared = await _publish(
        gateway.prisma,
        title="<img src=x onerror=alert(1)>",
        description='"><script>alert(2)</script>',
        tags=["<b>q4</b>"],
        visibility="org",
    )
    gateway.sign_in("out")

    response = gateway.get("/artifacts")

    assert response.status_code == 200
    assert response.headers["content-security-policy"].startswith("default-src 'none'")
    assert f'href="/artifacts/{shared.artifact_id}"' in response.text
    assert private.artifact_id not in response.text and "Private plan" not in response.text
    assert "&lt;img src=x onerror=alert(1)&gt;" in response.text
    assert "&quot;&gt;&lt;script&gt;alert(2)&lt;/script&gt;" in response.text
    assert "&lt;b&gt;q4&lt;/b&gt;" in response.text
    assert "<script>" not in response.text and "<img" not in response.text


@pytest.mark.asyncio
async def test_list_page_passes_search_and_tag_to_the_listing_and_keeps_them_in_the_form(gateway):
    await _publish(gateway.prisma)
    gateway.sign_in("owner")

    response = gateway.get("/artifacts", params={"search": 'churn"', "tag": "Finance"})

    where = gateway.prisma.db.litellm_artifacttable.last_where
    assert where["AND"][1:] == [
        {
            "OR": [
                {"title": {"contains": 'churn"', "mode": "insensitive"}},
                {"description": {"contains": 'churn"', "mode": "insensitive"}},
            ]
        },
        {"tags": {"has": "finance"}},
    ]
    assert 'value="churn&quot;"' in response.text and 'value="Finance"' in response.text
