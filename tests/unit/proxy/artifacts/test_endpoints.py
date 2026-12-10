from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.endpoints import router
from litellm.proxy.artifacts.service import Artifact, PublishRequest, Refused, Viewer
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from tests.unit.proxy.artifacts.fakes import db_settings, fake_prisma

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), key_team_id="team-a")
PAGE = "<script>document.title = document.cookie</script><p>report</p>"
KEYS = {
    "owner": UserAPIKeyAuth(user_id="owner"),
    "mate": UserAPIKeyAuth(user_id="mate"),
    "out": UserAPIKeyAuth(user_id="out"),
    "root": UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN),
    "no user": UserAPIKeyAuth(team_id="team-a"),
}


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A gateway with artifacts on. ``sign_in(name)`` sets whose key the next requests carry."""
    prisma = fake_prisma()
    caller = {"key": KEYS["owner"]}
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": True})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller["key"]
    client = TestClient(app)
    client.prisma = prisma
    client.sign_in = lambda name: caller.update(key=KEYS[name])
    return client


async def _publish(prisma: SimpleNamespace, **fields: object) -> Artifact:
    request = PublishRequest.model_validate({"html": PAGE, "title": "Report", **fields})
    published = await service.publish(prisma, db_settings(), OWNER, request)
    assert not isinstance(published, Refused), published.reason
    return published


@pytest.mark.asyncio
async def test_opening_returns_the_page_to_whoever_may_see_it_and_one_404_to_everyone_else(gateway):
    published = await _publish(gateway.prisma, visibility="team")

    as_owner = gateway.get(f"/artifact/{published.artifact_id}")
    gateway.sign_in("mate")
    as_teammate = gateway.get(f"/artifact/{published.artifact_id}")
    gateway.sign_in("out")
    denied, missing = gateway.get(f"/artifact/{published.artifact_id}"), gateway.get("/artifact/no-such-artifact")

    assert (as_owner.status_code, as_owner.json()["html"], as_owner.json()["can_edit"]) == (200, PAGE, True)
    assert (
        as_owner.json()["owner_user_email"],
        as_owner.json()["allow_public_links"],
        as_owner.json()["allow_sharing_with_everyone"],
    ) == ("owner@example.com", False, True)
    assert as_owner.headers["cache-control"] == "private, no-store"
    assert (as_teammate.status_code, as_teammate.json()["html"], as_teammate.json()["can_edit"]) == (200, PAGE, False)
    assert (
        as_teammate.json()["owner_user_email"],
        as_teammate.json()["allow_public_links"],
        as_teammate.json()["allow_sharing_with_everyone"],
    ) == ("owner@example.com", False, False)
    assert (
        (denied.status_code, denied.json())
        == (missing.status_code, missing.json())
        == (404, {"detail": "Artifact not found"})
    )


@pytest.mark.asyncio
async def test_the_list_holds_what_the_caller_can_open_and_says_which_sharing_the_gateway_allows(gateway):
    await _publish(gateway.prisma, title="private")
    await _publish(gateway.prisma, title="for everyone", visibility="everyone")

    listing = gateway.get("/artifact/list")
    as_owner = listing.json()
    gateway.sign_in("out")
    as_outsider = gateway.get("/artifact/list").json()
    gateway.prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}
    kept_apart = gateway.get("/artifact/list").json()

    assert sorted(a["title"] for a in as_owner["artifacts"]) == ["for everyone", "private"]
    assert ([a["title"] for a in as_outsider["artifacts"]], as_outsider["has_more"]) == (["for everyone"], False)
    assert (as_outsider["allow_public_links"], as_outsider["allow_sharing_with_everyone"]) == (False, True)
    assert (kept_apart["artifacts"], kept_apart["allow_sharing_with_everyone"]) == ([], False)
    assert listing.headers["cache-control"] == "private, no-store"


@pytest.mark.asyncio
async def test_title_search_filters_visible_artifacts_before_paginating(gateway, monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 1)
    await _publish(gateway.prisma, title="Other", visibility="everyone")
    await _publish(gateway.prisma, title="Plan for owner")
    first = await _publish(gateway.prisma, title="First plan", visibility="everyone")
    second = await _publish(gateway.prisma, title="Second plan", visibility="everyone")
    gateway.sign_in("out")

    pages = [gateway.get("/artifact/list", params={"search": "PLAN", "offset": offset}).json() for offset in (0, 1)]

    assert [page["has_more"] for page in pages] == [True, False]
    assert {page["artifacts"][0]["artifact_id"] for page in pages} == {first.artifact_id, second.artifact_id}


@pytest.mark.asyncio
async def test_the_owner_changes_sharing_and_a_refusal_says_why(gateway):
    published = await _publish(gateway.prisma)
    path = f"/artifact/{published.artifact_id}"

    shared = gateway.patch(path, json={"visibility": "everyone", "share_with": ["mate"]})
    public = gateway.patch(path, json={"visibility": "public"})
    unknown_field = gateway.patch(path, json={"title": "renamed"})
    gateway.sign_in("out")
    by_someone_else = gateway.patch(path, json={"visibility": "private"})

    assert (shared.status_code, shared.json()["visibility"], shared.json()["shared_with"]) == (
        200,
        "everyone",
        [{"user_id": "mate", "user_email": "mate@example.com"}],
    )
    assert (public.status_code, public.json()) == (400, {"detail": "Public links are disabled on this gateway"})
    assert (unknown_field.status_code, by_someone_else.status_code) == (422, 404)


@pytest.mark.asyncio
async def test_only_the_owner_or_a_proxy_admin_deletes(gateway):
    first, second = await _publish(gateway.prisma), await _publish(gateway.prisma)

    gateway.sign_in("mate")
    by_teammate = gateway.delete(f"/artifact/{first.artifact_id}")
    gateway.sign_in("owner")
    by_owner = gateway.delete(f"/artifact/{first.artifact_id}")
    gateway.sign_in("root")
    by_admin = gateway.delete(f"/artifact/{second.artifact_id}")

    assert (by_teammate.status_code, by_owner.status_code, by_admin.status_code) == (404, 200, 200)
    assert gateway.prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_the_public_route_serves_only_public_artifacts_and_only_while_the_admin_allows_public_links(
    gateway, monkeypatch
):
    monkeypatch.setattr(
        proxy_server, "general_settings", {"artifacts_enabled": True, "artifact_settings": {"allow_public_links": True}}
    )
    private = await _publish(gateway.prisma)
    public = await _publish(gateway.prisma)
    gateway.patch(f"/artifact/{public.artifact_id}", json={"visibility": "public"}).raise_for_status()
    gateway.sign_in("no user")

    opened = gateway.get("/public/artifact", params={"artifact_id": public.artifact_id})
    refused = gateway.get("/public/artifact", params={"artifact_id": private.artifact_id})
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": True})
    lookups_before = gateway.prisma.db.litellm_artifacttable.lookups
    once_links_are_off = gateway.get("/public/artifact", params={"artifact_id": public.artifact_id})
    lookups_while_links_are_off = gateway.prisma.db.litellm_artifacttable.lookups - lookups_before

    malformed = gateway.get("/public/artifact", params={"artifact_id": "a\x00b\nforged log line"})

    assert (
        opened.status_code,
        opened.json()["html"],
        opened.json()["shared_with"],
        opened.json()["can_edit"],
        opened.json()["owner_user_email"],
        opened.json()["allow_public_links"],
        opened.json()["allow_sharing_with_everyone"],
    ) == (
        200,
        PAGE,
        [],
        False,
        "owner@example.com",
        False,
        False,
    )
    assert opened.json()["team_id"] is None
    assert opened.headers["cache-control"] == "private, no-store"
    assert (refused.status_code, once_links_are_off.status_code, malformed.status_code) == (404, 404, 404)
    assert lookups_while_links_are_off == 0


@pytest.mark.asyncio
async def test_a_key_with_no_user_is_turned_away(gateway):
    published = await _publish(gateway.prisma, visibility="everyone")
    gateway.sign_in("no user")

    responses = [
        gateway.get("/artifact/list"),
        gateway.get(f"/artifact/{published.artifact_id}"),
        gateway.patch(f"/artifact/{published.artifact_id}", json={"visibility": "private"}),
        gateway.delete(f"/artifact/{published.artifact_id}"),
    ]

    assert [response.status_code for response in responses] == [403] * 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "off",
    [
        {"artifacts_enabled": False, "artifact_settings": {"allow_public_links": True}},
        {"artifact_settings": {"storage_backend": "s3"}},
        {"artifacts_enabled": True, "artifact_settings": {"storage_backend": "s3"}},
    ],
)
async def test_every_route_answers_404_while_artifacts_are_off_or_misconfigured(gateway, monkeypatch, off):
    published = await _publish(gateway.prisma, visibility="everyone")
    monkeypatch.setattr(proxy_server, "general_settings", off)

    responses = [
        gateway.get("/artifact/list"),
        gateway.get(f"/artifact/{published.artifact_id}"),
        gateway.get("/public/artifact", params={"artifact_id": published.artifact_id}),
        gateway.patch(f"/artifact/{published.artifact_id}", json={"visibility": "private"}),
        gateway.delete(f"/artifact/{published.artifact_id}"),
    ]

    assert [response.status_code for response in responses] == [404] * 5


@pytest.mark.asyncio
async def test_a_page_that_cannot_be_read_from_storage_answers_502_without_the_storage_error(gateway, monkeypatch):
    published = await _publish(gateway.prisma)
    row = gateway.prisma.db.litellm_artifacttable.rows[published.artifact_id]
    row.pages, row.storage_url = [], "s3://secret-bucket/artifacts/page.html"

    response = gateway.get(f"/artifact/{published.artifact_id}")

    assert (response.status_code, response.json()) == (502, {"detail": "The stored page could not be read"})
