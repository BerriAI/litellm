from collections.abc import Callable
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import limits, service
from litellm.proxy.artifacts.endpoints import router
from litellm.proxy.artifacts.service import Artifact, PublishRequest, Refused, Viewer
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from tests.unit.proxy.artifacts.fakes import db_settings, fake_prisma, published_minutes_apart

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), key_team_id="team-a")
PAGE = "<script>document.title = document.cookie</script><p>report</p>"
KEYS = {
    "owner": UserAPIKeyAuth(user_id="owner"),
    "mate": UserAPIKeyAuth(user_id="mate"),
    "out": UserAPIKeyAuth(user_id="out"),
    "root": UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN),
    "no user": UserAPIKeyAuth(team_id="team-a"),
}


class _Gateway(TestClient):
    prisma: SimpleNamespace
    sign_in: Callable[[str], None]


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> _Gateway:
    """A gateway with artifacts on. ``sign_in(name)`` sets whose key the next requests carry."""
    prisma = fake_prisma()
    caller = {"key": KEYS["owner"]}
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": True})
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller["key"]
    client = _Gateway(app)
    client.prisma = prisma
    client.sign_in = lambda name: caller.update(key=KEYS[name])
    return client


async def _publish(prisma: SimpleNamespace, **fields: object) -> Artifact:
    request = PublishRequest.model_validate({"format": "html", "content": PAGE, "title": "Report", **fields})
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

    assert (as_owner.status_code, as_owner.json()["source"]["content"], as_owner.json()["can_edit"]) == (
        200,
        PAGE,
        True,
    )
    assert (
        as_owner.json()["owner_user_email"],
        as_owner.json()["allow_public_links"],
        as_owner.json()["allow_sharing_with_everyone"],
    ) == ("owner@example.com", False, True)
    assert as_owner.headers["cache-control"] == "private, no-store"
    assert (as_teammate.status_code, as_teammate.json()["source"]["content"], as_teammate.json()["can_edit"]) == (
        200,
        PAGE,
        False,
    )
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
async def test_tags_are_editable_and_filterable_without_exposing_them_on_public_links(
    gateway: _Gateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"artifacts_enabled": True, "artifact_settings": {"allow_public_links": True}},
    )
    published: Final = await _publish(gateway.prisma, tags=["Staff"])
    artifact_path: Final = f"/artifact/{published.artifact_id}"
    shared: Final = gateway.patch(artifact_path, json={"visibility": "public"})
    assert shared.status_code == 200, shared.text
    bad_update: Final = gateway.patch(artifact_path, json={"tags": [" \t"]})
    assert bad_update.status_code == 422, bad_update.text
    too_long_when_folded: Final = gateway.patch(artifact_path, json={"tags": ["İ" * 64]})
    assert too_long_when_folded.status_code == 422, too_long_when_folded.text
    signed_in: Final = gateway.get(artifact_path)
    assert signed_in.status_code == 200 and signed_in.json()["tags"] == ["staff"], signed_in.text
    anonymous: Final = gateway.get("/public/artifact", params={"artifact_id": published.artifact_id})
    assert anonymous.status_code == 200 and anonymous.json()["source"]["content"] == PAGE, anonymous.text
    assert "tags" not in anonymous.json()

    gateway.sign_in("root")
    replaced: Final = gateway.patch(artifact_path, json={"tags": ["  Straße ", "STRASSE", "weekly"]})
    assert replaced.status_code == 200 and replaced.json()["tags"] == ["strasse", "weekly"], replaced.text
    selected: Final = gateway.get("/artifact/list?scope=manage&tags=Straße&tags=weekly")
    assert selected.status_code == 200, selected.text
    assert [(row["artifact_id"], row["tags"]) for row in selected.json()["artifacts"]] == [
        (published.artifact_id, ["strasse", "weekly"])
    ]
    partial: Final = gateway.get("/artifact/list?scope=manage&tags=stras")
    assert partial.status_code == 200 and partial.json()["artifacts"] == [], partial.text


@pytest.mark.asyncio
async def test_manage_requires_an_admin_and_private_artifacts_stay_out_of_the_admins_personal_views(gateway):
    private = await _publish(gateway.prisma, title="Private draft")
    public = await _publish(gateway.prisma, title="Gateway exhibit", visibility="everyone")
    gateway.sign_in("out")
    assert gateway.get("/artifact/list", params={"scope": "manage"}).status_code == 403

    gateway.sign_in("root")

    def ids(scope: str) -> set[str]:
        response = gateway.get("/artifact/list", params={"scope": scope})
        assert response.status_code == 200
        return {entry["artifact_id"] for entry in response.json()["artifacts"]}

    assert ids("library") == set()
    assert ids("explore") == {public.artifact_id}
    assert ids("manage") == {private.artifact_id, public.artifact_id}


@pytest.mark.parametrize(
    ("caller", "storage_settings", "expected"),
    [
        ("root", {}, True),
        ("owner", {}, False),
        (
            "root",
            {"storage_backend": "s3", "s3_bucket_name": "example-artifacts", "s3_region_name": "us-east-1"},
            False,
        ),
        ("root", {"storage_backend": "azure_storage"}, False),
    ],
)
def test_empty_library_recommends_object_storage_only_to_postgres_gateway_admins(
    gateway, monkeypatch, caller, storage_settings, expected
):
    monkeypatch.setattr(
        proxy_server, "general_settings", {"artifacts_enabled": True, "artifact_settings": storage_settings}
    )
    gateway.sign_in(caller)
    response = gateway.get("/artifact/list", params={"scope": "library"})
    assert response.status_code == 200
    assert response.json()["recommend_object_storage"] is expected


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
    gateway.prisma.db.litellm_uisettings.ui_settings = {
        "artifact_allowed_link_domains": ["*"],
        "artifact_allowed_data_origins": ["https://data.example.org"],
    }
    assert gateway.get(f"/artifact/{public.artifact_id}").json()["viewer_policy"] is None
    gateway.sign_in("no user")

    opened = gateway.get("/public/artifact", params={"artifact_id": public.artifact_id})
    assert opened.json()["viewer_policy"] is None
    refused = gateway.get("/public/artifact", params={"artifact_id": private.artifact_id})
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": True})
    lookups_before = gateway.prisma.db.litellm_artifacttable.lookups
    once_links_are_off = gateway.get("/public/artifact", params={"artifact_id": public.artifact_id})
    lookups_while_links_are_off = gateway.prisma.db.litellm_artifacttable.lookups - lookups_before

    malformed = gateway.get("/public/artifact", params={"artifact_id": "a\x00b\nforged log line"})

    assert (
        opened.status_code,
        opened.json()["source"]["content"],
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
@pytest.mark.parametrize("enabled", [True, False])
async def test_artifact_routes_follow_the_saved_switch_before_a_worker_reloads(gateway, monkeypatch, enabled):
    from litellm.proxy.config_resolvers import SettingsStore

    artifact = await _publish(gateway.prisma)
    settings = SettingsStore("general_settings")
    settings.load_yaml({"artifact_settings": {"allow_public_links": True}})
    settings.apply_db_row("ui_settings", {"artifacts_enabled": not enabled})
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    saved = gateway.prisma.writer_db.litellm_uisettings.ui_settings
    saved["artifacts_enabled"] = True
    gateway.sign_in("root")
    path = f"/artifact/{artifact.artifact_id}"
    gateway.patch(path, json={"visibility": "public"}).raise_for_status()

    saved["artifacts_enabled"] = enabled
    responses = [
        gateway.get(path),
        gateway.get("/public/artifact", params={"artifact_id": artifact.artifact_id}),
        gateway.get("/artifact/sharing_limit/list"),
        gateway.get("/artifact/list"),
        gateway.patch(path, json={"visibility": "private"}),
        gateway.delete(path),
    ]

    assert [r.status_code for r in responses] == [200 if enabled else 404] * len(responses)
    if not enabled:
        assert responses[3].json() == {"detail": "artifacts_disabled"}
        assert artifact.artifact_id in gateway.prisma.db.litellm_artifacttable.rows


@pytest.mark.asyncio
async def test_a_page_that_cannot_be_read_from_storage_answers_502_without_the_storage_error(gateway, monkeypatch):
    published = await _publish(gateway.prisma)
    row = gateway.prisma.db.litellm_artifacttable.rows[published.artifact_id]
    row.pages, row.storage_url = [], "s3://secret-bucket/artifacts/page.html"

    response = gateway.get(f"/artifact/{published.artifact_id}")

    assert (response.status_code, response.json()) == (502, {"detail": "The stored page could not be read"})


LIMIT_ROUTES = (
    ("get", "/artifact/sharing_limit/list"),
    ("get", "/artifact/sharing_limit/effective?user_id=owner"),
    ("put", "/artifact/sharing_limit/gateway"),
    ("delete", "/artifact/sharing_limit/gateway"),
    ("put", "/artifact/sharing_limit/team/team-a"),
    ("delete", "/artifact/sharing_limit/team/team-a"),
)


def _call(gateway: TestClient, method: str, path: str):
    return gateway.request(method, path, json={"max_audience": "none"} if method == "put" else None)


def test_a_limit_over_the_cap_is_refused_and_the_limits_already_set_are_kept(gateway, monkeypatch):
    monkeypatch.setattr(limits, "MAX_SHARING_LIMITS", 1)
    gateway.sign_in("root")
    gateway.put("/artifact/sharing_limit/gateway", json={"max_audience": "users"})

    one_too_many = gateway.put("/artifact/sharing_limit/team/team-a", json={"max_audience": "org"})

    assert (one_too_many.status_code, one_too_many.json()["detail"]) == (
        400,
        "At most 500 sharing limits can be set. Remove one that is no longer needed.",
    )
    assert [limit["level"] for limit in gateway.get("/artifact/sharing_limit/list").json()["limits"]] == ["gateway"]


def test_a_proxy_admin_sets_reads_and_clears_sharing_limits(gateway):
    gateway.sign_in("root")

    set_for_gateway = gateway.put("/artifact/sharing_limit/gateway", json={"max_audience": "users"})
    set_for_team = gateway.put("/artifact/sharing_limit/team/team-a", json={"max_audience": "org"})
    changed = gateway.put("/artifact/sharing_limit/team/team-a", json={"max_audience": "everyone"})
    listed = gateway.get("/artifact/sharing_limit/list")
    excepted = gateway.get("/artifact/sharing_limit/effective", params={"user_id": "owner", "team_id": "team-a"})
    cleared = gateway.delete("/artifact/sharing_limit/team/team-a")
    cleared_again = gateway.delete("/artifact/sharing_limit/team/team-a")
    inherited = gateway.get("/artifact/sharing_limit/effective", params={"user_id": "owner", "team_id": "team-a"})

    assert (set_for_gateway.status_code, set_for_gateway.json()) == (
        200,
        {
            "level": "gateway",
            "target_id": None,
            "max_audience": "users",
            "updated_by": "root",
            "updated_at": set_for_gateway.json()["updated_at"],
        },
    )
    assert [
        (r.status_code, r.json()["level"], r.json()["target_id"], r.json()["max_audience"])
        for r in (set_for_team, changed)
    ] == [
        (200, "team", "team-a", "org"),
        (200, "team", "team-a", "everyone"),
    ]
    assert listed.headers["cache-control"] == "private, no-store"
    assert (
        sorted((limit["level"], limit["target_id"], limit["max_audience"]) for limit in listed.json()["limits"]),
        listed.json()["has_more"],
    ) == ([("gateway", None, "users"), ("team", "team-a", "everyone")], False)
    assert (excepted.json()["max_audience"], excepted.json()["level"], excepted.json()["target_id"]) == (
        "everyone",
        "team",
        "team-a",
    )
    assert [limit["level"] for limit in excepted.json()["limits"]] == ["team", "gateway"]
    assert (cleared.status_code, cleared.json()) == (200, {"level": "team", "target_id": "team-a"})
    assert (cleared_again.status_code, cleared_again.json()) == (404, {"detail": "No sharing limit is set there"})
    assert (inherited.json()["max_audience"], inherited.json()["level"], inherited.json()["target_id"]) == (
        "users",
        "gateway",
        None,
    )


@pytest.mark.parametrize("who", ["owner", "mate", "no user"])
@pytest.mark.parametrize(("method", "path"), LIMIT_ROUTES)
def test_only_a_proxy_admin_reaches_the_sharing_limit_routes(gateway, who, method, path):
    gateway.sign_in("root")
    gateway.put("/artifact/sharing_limit/team/team-a", json={"max_audience": "org"})
    gateway.sign_in(who)

    refused = _call(gateway, method, path)

    gateway.sign_in("root")
    assert (refused.status_code, refused.json()) == (
        403,
        {"detail": "Only a proxy admin can read or change artifact sharing limits"},
    )
    assert [
        (limit["level"], limit["max_audience"])
        for limit in gateway.get("/artifact/sharing_limit/list").json()["limits"]
    ] == [("team", "org")]


@pytest.mark.parametrize(("method", "path"), LIMIT_ROUTES)
def test_the_sharing_limit_routes_are_not_there_while_artifacts_are_off(gateway, monkeypatch, method, path):
    gateway.sign_in("root")
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": False})

    assert _call(gateway, method, path).status_code == 404


@pytest.mark.parametrize(
    ("path", "body", "status", "says"),
    [
        (
            "/artifact/sharing_limit/team/no-such-team",
            {"max_audience": "org"},
            404,
            "No team with the id 'no-such-team'",
        ),
        ("/artifact/sharing_limit/user/some/one", {"max_audience": "org"}, 404, "No user with the id 'some/one'"),
        ("/artifact/sharing_limit/artifact/not-an-artifact", {"max_audience": "org"}, 404, "No artifact with the id"),
        ("/artifact/sharing_limit/team/team-a", {"max_audience": "galaxy"}, 422, None),
        ("/artifact/sharing_limit/team/team-a", {"max_audience": "org", "team_id": "team-b"}, 422, None),
        ("/artifact/sharing_limit/team/team-a", {}, 422, None),
        ("/artifact/sharing_limit/key/some-key", {"max_audience": "org"}, 422, None),
        ("/artifact/sharing_limit/gateway/extra", {"max_audience": "org"}, 422, None),
    ],
)
def test_a_limit_that_names_nothing_real_or_no_real_audience_is_refused_and_not_stored(
    gateway, path, body, status, says
):
    gateway.sign_in("root")

    refused = gateway.put(path, json=body)

    assert refused.status_code == status
    assert says is None or refused.json()["detail"].startswith(says)
    assert gateway.get("/artifact/sharing_limit/list").json() == {"limits": [], "has_more": False}


@pytest.mark.asyncio
async def test_a_limit_set_over_the_api_decides_what_the_owner_may_choose_and_who_can_open_the_page(gateway):
    published = await _publish(gateway.prisma, visibility="everyone")
    gateway.sign_in("root")
    limited = gateway.put(f"/artifact/sharing_limit/artifact/{published.artifact_id}", json={"max_audience": "users"})
    for_the_page = gateway.get("/artifact/sharing_limit/effective", params={"artifact_id": published.artifact_id})
    unknown = gateway.get("/artifact/sharing_limit/effective", params={"artifact_id": "no-such-artifact"})
    neither = gateway.get("/artifact/sharing_limit/effective")

    gateway.sign_in("out")
    paused, listed = gateway.get(f"/artifact/{published.artifact_id}"), gateway.get("/artifact/list")
    gateway.sign_in("owner")
    as_owner = gateway.get(f"/artifact/{published.artifact_id}")
    wider = gateway.patch(f"/artifact/{published.artifact_id}", json={"visibility": "team"})

    assert (limited.status_code, for_the_page.json()["max_audience"], for_the_page.json()["level"]) == (
        200,
        "users",
        "artifact",
    )
    assert (unknown.status_code, neither.status_code) == (404, 400)
    assert (paused.status_code, listed.json()["artifacts"], listed.json()["next_offset"]) == (404, [], None)
    assert (as_owner.status_code, as_owner.json()["max_audience"], as_owner.json()["allow_sharing_with_everyone"]) == (
        200,
        "users",
        False,
    )
    assert (wider.status_code, wider.json()) == (
        400,
        {"detail": "An admin allows this page to be shared with invited people only. The limit is set for this page."},
    )


@pytest.mark.asyncio
async def test_the_list_route_hands_back_the_offset_of_the_next_page(gateway, monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 1)
    older = await _publish(gateway.prisma, title="older")
    newer = await _publish(gateway.prisma, title="newer")
    published_minutes_apart(gateway.prisma, older.artifact_id, newer.artifact_id)

    first = gateway.get("/artifact/list").json()
    second = gateway.get("/artifact/list", params={"offset": first["next_offset"]}).json()

    assert [
        ([a["title"] for a in page["artifacts"]], page["has_more"], page["next_offset"]) for page in (first, second)
    ] == [
        (["newer"], True, 1),
        (["older"], False, None),
    ]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("put", "/artifact/sharing_limit/team/team%00a"),
        ("delete", "/artifact/sharing_limit/user/" + "u" * 257),
        ("get", "/artifact/sharing_limit/effective?user_id=own%00er"),
        ("get", "/artifact/sharing_limit/effective?user_id=owner&team_id=" + "t" * 257),
    ],
)
def test_an_id_the_database_could_not_hold_is_refused_before_it_is_looked_up(gateway, method, path):
    gateway.sign_in("root")

    assert _call(gateway, method, path).status_code == 422


@pytest.mark.asyncio
async def test_only_admins_see_settings_in_library_and_readers_get_current_policy_on_open(
    gateway: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {
            "artifacts_enabled": True,
            "artifact_settings": {"allowed_link_domains": []},
        },
    )
    saved: Final = await _publish(gateway.prisma, visibility="team")
    path: Final = f"/artifact/{saved.artifact_id}"
    table: Final = gateway.prisma.db.litellm_uisettings
    table.ui_settings = {
        "artifact_allowed_link_domains": ["*"],
        "artifact_allowed_image_domains": ["*.example.org"],
        "artifact_allowed_data_origins": ["https://data.example.org"],
    }
    expected: Final = {
        "allowed_link_domains": [],
        "allowed_image_domains": ["*.example.org"],
        "allowed_data_origins": ["https://data.example.org"],
    }
    gateway.sign_in("mate")
    assert gateway.get("/artifact/list?scope=library").json()["viewer_policy"] is None
    assert gateway.get(path).json()["viewer_policy"] == expected
    gateway.sign_in("root")
    library: Final = gateway.get("/artifact/list?scope=library").json()
    assert library["viewer_policy"] == expected
    assert library["managed_viewer_fields"] == ["allowed_link_domains"]
    assert gateway.get("/artifact/list?scope=explore").json()["viewer_policy"] is None
    table.ui_settings = {}
    gateway.sign_in("mate")
    assert gateway.get(path).json()["viewer_policy"] == {
        "allowed_link_domains": [],
        "allowed_image_domains": [],
        "allowed_data_origins": [],
    }


@pytest.mark.asyncio
async def test_artifact_readers_can_resolve_but_only_authors_and_editors_can_delete(gateway: _Gateway) -> None:
    artifact: Final = await _publish(gateway.prisma, visibility="team", format="markdown", content="Review")
    path: Final = f"/artifact/{artifact.artifact_id}"
    comments: Final = f"{path}/comments"
    anchor: Final = {"content_hash": gateway.get(path).json()["content_hash"], "start": 0, "end": 6, "quote": "Review"}
    assert gateway.post(comments, json={"body": "  "}).status_code == 422
    for invalid in ({"end": 0}, {"start": -1}, {"quote": " "}, {"quote": None}, {"end": 2**31}):
        assert gateway.post(comments, json={"body": "Check", "anchor": {**anchor, **invalid}}).status_code == 422
    stale: Final = {**anchor, "content_hash": "0" * 64}
    assert gateway.post(comments, json={"body": "Stale", "anchor": stale}).status_code == 409
    request: Final = {"body": "Check", "anchor": anchor}
    thread: Final = gateway.post(comments, json=request).json()["comment_id"]
    gateway.sign_in("mate")
    listed: Final = gateway.get(comments)
    assert listed.headers["cache-control"] == "private, no-store"
    (root,) = listed.json()["threads"]
    assert root["thread_id"] == thread and root["anchor"] == anchor
    assert not root["messages"][0]["can_delete"]
    assert gateway.post(comments, json={**request, "parent_id": thread}).status_code == 400
    resolve: Final = f"{comments}/{thread}"
    assert gateway.delete(resolve).status_code == 404
    assert gateway.patch(resolve, json={"resolved": True}).status_code == 200
    reply: Final = gateway.post(comments, json={"body": "Done", "parent_id": thread}).json()["comment_id"]
    assert gateway.post(comments, json={"body": "Nested", "parent_id": reply}).status_code == 404
    gateway.sign_in("owner")
    assert gateway.patch(resolve, json={"resolved": False}).status_code == 200
    assert gateway.patch(path, json={"visibility": "private"}).status_code == 200
    gateway.sign_in("mate")
    assert gateway.get(comments).status_code == 404
    assert gateway.post(comments, json={"body": "Denied"}).status_code == 404
    assert gateway.patch(resolve, json={"resolved": False}).status_code == 404
    assert gateway.delete(resolve).status_code == 404
    gateway.sign_in("owner")
    assert gateway.delete(resolve).status_code == 200
    assert gateway.delete(resolve).status_code == 404
    (remaining,) = gateway.get(comments).json()["threads"]
    assert remaining["thread_id"] == thread and remaining["anchor"] == anchor
    deleted, response = remaining["messages"]
    assert deleted["body"] is None and deleted["author"] is None and not deleted["can_delete"]
    assert response["body"] == "Done" and response["can_delete"]
    assert gateway.delete(f"{comments}/{reply}").status_code == 200
    assert gateway.get(comments).json() == {"threads": []}
