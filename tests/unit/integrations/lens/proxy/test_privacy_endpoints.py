import json
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final

import httpx
import pytest
import time_machine
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.integrations.lens.collection import CollectionMode
from litellm.integrations.lens.policy import LensLoggingPolicy, lens_export_allowed
from litellm.integrations.lens.proxy import collection_endpoints, pages, privacy_endpoints
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_UserTable, hash_token
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from tests.unit.integrations.lens.collection_database import CollectionDatabase
from tests.unit.proxy._prisma import prisma_with_empty_config
from tests.unit.proxy.rust_auth_stores import FakeKeyStore, RustAuthStores, install_rust_auth_stores


class _ExclusionsDB:
    def __init__(self, owner_id: str = "owner") -> None:
        self.owner_id = owner_id
        self.opted_out = True
        self.excluded = False
        self.excluded_users = ("alder", "birch", "cedar")
        self.allow_opt_out = False
        self.writer_db = SimpleNamespace(litellm_uisettings=self, query_raw=self.query_raw)

    async def find_unique(self, *, where: Mapping[str, str]) -> object:
        return SimpleNamespace(ui_settings={"allow_lens_self_opt_out": self.allow_opt_out})

    async def query_raw(self, _sql: str, *args: object) -> tuple[Mapping[str, object], ...]:
        match args:
            case (cursor, int(limit)):
                return tuple(
                    {"user_id": user} for user in self.excluded_users if not isinstance(cursor, str) or user > cursor
                )[:limit]
            case (user_id, opted_out, excluded) if user_id == self.owner_id:
                if isinstance(opted_out, bool):
                    self.opted_out = opted_out
                if isinstance(excluded, bool):
                    self.excluded = excluded
            case (owners,) if owners == json.dumps([self.owner_id]):
                return ({"user_id": self.owner_id},) if self.excluded or self.opted_out else ()
            case (user_id,) if user_id == self.owner_id:
                pass
            case _:
                return ()
        return ({"opted_out": self.opted_out, "excluded": self.excluded},)


def _client(role: LitellmUserRoles, *, dashboard: bool = False) -> TestClient:
    app: Final = FastAPI()
    app.include_router(privacy_endpoints.router)
    app.include_router(collection_endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=role, user_id="key-owner", team_id=UI_SESSION_TOKEN_TEAM_ID if dashboard else None
    )
    return TestClient(app)


def test_gateway_admin_cannot_enable_capture_when_the_deployment_redacts_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "NO_CONTENT")
    response: Final = _client(LitellmUserRoles.PROXY_ADMIN).put("/lens/collection/content", json={"enabled": True})
    assert response.status_code == 409


def test_view_only_admin_has_the_same_personal_rule_scope_as_a_member() -> None:
    client: Final = _client(LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, dashboard=True)
    response: Final = client.get("/lens/collection/rules", params={"kind": "user", "rules_only": False})
    assert response.status_code == 403


@pytest.mark.parametrize(
    ("path", "body"),
    (
        ("/lens/collection", {"mode": "paused"}),
        ("/lens/collection/content", {"enabled": False}),
        ("/lens/collection/rules/team/team-id", {"enabled": False}),
    ),
)
def test_collection_cannot_be_changed_on_a_gateway_that_does_not_enforce_it(path: str, body: dict[str, object]) -> None:
    response: Final = _client(LitellmUserRoles.PROXY_ADMIN).put(path, json=body)
    assert (response.status_code, response.json()["detail"]) == (
        409,
        "Connect this gateway to Lens to manage collection.",
    )


@pytest.mark.parametrize(
    ("mode", "status", "answer", "saved"),
    (
        (None, 409, {"detail": "Choose a gateway default before changing message capture."}, None),
        ("everyone", 200, {"mode": "everyone", "message_content": False, "content_locked": False}, False),
    ),
    ids=("no-default-saved", "default-saved"),
)
def test_message_capture_can_only_be_turned_off_where_it_is_enforced(
    mode: CollectionMode | None,
    status: int,
    answer: dict[str, object],
    saved: bool | None,
    collection_database: Callable[..., CollectionDatabase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database: Final = collection_database(mode)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=database))
    response: Final = _client(LitellmUserRoles.PROXY_ADMIN).put("/lens/collection/content", json={"enabled": False})
    assert (response.status_code, response.json(), database.message_content) == (status, answer, saved)


@pytest.mark.parametrize("path", ("/lens/collection/me", "/lens/collection/rules?kind=key"))
def test_personal_collection_details_require_a_dashboard_session(path: str) -> None:
    response: Final = _client(LitellmUserRoles.INTERNAL_USER).get(path)
    assert response.status_code == 401


@pytest.mark.parametrize("verb", ("get", "patch"))
def test_a_virtual_key_is_not_a_dashboard_privacy_session(verb: str) -> None:
    client: Final = _client(LitellmUserRoles.INTERNAL_USER)
    response: Final = client.request(verb, "/lens/privacy/me", json={"opted_out": True})
    assert (response.status_code, response.json()) == (401, {"detail": "A dashboard session is required."})


@pytest.mark.parametrize(("verb", "suffix"), (("get", ""), ("put", "/owner"), ("delete", "/owner")))
def test_read_only_admin_cannot_access_lens_exclusions(verb: str, suffix: str) -> None:
    client: Final = _client(LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    response: Final = client.request(verb, f"/lens/admin/privacy/exclusions{suffix}")
    assert (response.status_code, response.json()) == (
        403,
        {"detail": "Only proxy admins can manage Lens exclusions."},
    )


def test_removing_exclusion_preserves_personal_preference(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _client(LitellmUserRoles.PROXY_ADMIN)
    db: Final = _ExclusionsDB()

    monkeypatch.setattr(proxy_server, "prisma_client", db)
    excluded: Final = client.put("/lens/admin/privacy/exclusions/owner")
    cleared: Final = client.delete("/lens/admin/privacy/exclusions/owner")
    assert (excluded.status_code, excluded.json(), cleared.status_code, cleared.json()) == (
        200,
        {"user_id": "owner", "excluded": True},
        200,
        {"user_id": "owner", "excluded": False},
    )
    assert db.opted_out and not db.excluded


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ("org/owner", "org%2Fowner"))
async def test_admin_can_exclude_and_clear_a_user_whose_id_contains_a_slash(
    suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner_id: Final = "org/owner"
    db: Final = _ExclusionsDB(owner_id)
    db.opted_out = False
    monkeypatch.delenv("LITELLM_LENS_URL", raising=False)
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    app: Final = FastAPI()
    app.include_router(privacy_endpoints.router)
    app.include_router(pages.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    owner: Final = LensLoggingPolicy(enabled=True, owner_id=owner_id)
    path: Final = f"/lens/admin/privacy/exclusions/{suffix}"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        assert await lens_export_allowed(owner)
        excluded: Final = await client.put(path)
        assert (excluded.status_code, excluded.json()) == (200, {"user_id": owner_id, "excluded": True})
        assert not await lens_export_allowed(owner)
        cleared: Final = await client.delete(path)
        assert (cleared.status_code, cleared.json()) == (200, {"user_id": owner_id, "excluded": False})
        assert await lens_export_allowed(owner)


def test_exclusion_cursor_does_not_skip_the_first_user_on_the_next_page(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _client(LitellmUserRoles.PROXY_ADMIN)
    monkeypatch.setattr(proxy_server, "prisma_client", _ExclusionsDB())
    path: Final = "/lens/admin/privacy/exclusions"
    first: Final = client.get(path, params={"limit": 2})
    assert (first.status_code, first.json()) == (200, {"user_ids": ["alder", "birch"], "next_cursor": "birch"})
    second: Final = client.get(path, params={"limit": 2, "cursor": first.json()["next_cursor"]})
    assert (second.status_code, second.json()) == (200, {"user_ids": ["cedar"], "next_cursor": None})


def test_self_service_only_changes_the_dashboard_users_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: Final = _client(LitellmUserRoles.INTERNAL_USER)
    db: Final = _ExclusionsDB()

    async def dashboard_session(_request: Request) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_id="owner")

    monkeypatch.setattr(privacy_endpoints, "dashboard_session", dashboard_session)
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    path: Final = "/lens/privacy/me"
    same_origin: Final = {"origin": "http://testserver"}
    preference: Final = {"opted_out": False}
    denied: Final = client.patch(path, json=preference, headers=same_origin)
    assert (denied.status_code, denied.json()) == (403, {"detail": "Lens self-service opt-out is disabled."})
    db.allow_opt_out = True
    cross_origin: Final = client.patch(path, json=preference, headers={"origin": "http://other.test"})
    assert (cross_origin.status_code, cross_origin.json()) == (
        403,
        {"detail": "A same-origin dashboard request is required."},
    )
    cross_user: Final = client.patch(path, json={**preference, "user_id": "key-owner"}, headers=same_origin)
    assert cross_user.status_code == 422
    assert db.opted_out
    saved: Final = client.patch(path, json=preference, headers=same_origin)
    enabled_status: Final = {"opted_out": False, "excluded": False, "allow_lens_self_opt_out": True}
    assert (saved.status_code, saved.json()) == (200, enabled_status)
    status: Final = client.get(path)
    assert (status.status_code, status.json()) == (200, enabled_status)
    assert not db.opted_out


@pytest.mark.parametrize("header", ("authorization", "x-dashboard-key"))
@pytest.mark.parametrize(("team_id", "expected"), ((UI_SESSION_TOKEN_TEAM_ID, 200), (None, 401)))
def test_cross_origin_privacy_accepts_only_dashboard_session_keys(
    monkeypatch: pytest.MonkeyPatch, header: str, team_id: str | None, expected: int
) -> None:
    client: Final = _client(LitellmUserRoles.INTERNAL_USER)
    db: Final = _ExclusionsDB()
    db.allow_opt_out = True
    now: Final = datetime(2026, 11, 25, 12, tzinfo=timezone.utc)
    key: Final = "-".join(("sk", "privacy", "session", "fixture"))
    hashed: Final = hash_token(key)
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            key=FakeKeyStore(
                rows={
                    hashed: {
                        "token": hashed,
                        "user_id": "owner",
                        "team_id": team_id,
                        "expires": now + timedelta(hours=1),
                    }
                }
            )
        ),
    )
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        AuthObject.user("owner"),
        LiteLLM_UserTable(user_id="owner", user_role=LitellmUserRoles.INTERNAL_USER.value),
        model_type=LiteLLM_UserTable,
    )
    prisma: Final = prisma_with_empty_config()
    db.writer_db.litellm_config = prisma.db.litellm_config
    prisma.writer_db = db.writer_db
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", "dashboard privacy fixture")
    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": "X-Dashboard-Key"})
    headers: Final = {header: f"Bearer {key}", "origin": "http://dashboard.test", "sec-fetch-site": "cross-site"}
    path: Final = "/lens/privacy/me"
    with time_machine.travel(now, tick=False):
        status: Final = client.get(path, headers=headers)
        saved: Final = client.patch(path, headers=headers, json={"opted_out": False})
    assert (status.status_code, saved.status_code, db.opted_out) == (
        expected,
        expected,
        expected != 200,
    )


@pytest.mark.asyncio
async def test_exports_follow_both_privacy_settings_after_each_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    db: Final = _ExclusionsDB()
    db.allow_opt_out = True
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    owner: Final = LensLoggingPolicy(enabled=True, owner_id="owner")
    assert not await lens_export_allowed(owner)
    await privacy_endpoints.update_lens_privacy(privacy_endpoints.LensPrivacyPreference(opted_out=False), "owner")
    assert await lens_export_allowed(owner)
    await privacy_endpoints.add_lens_exclusion("owner")
    assert not await lens_export_allowed(owner)
    await privacy_endpoints.update_lens_privacy(privacy_endpoints.LensPrivacyPreference(opted_out=True), "owner")
    await privacy_endpoints.remove_lens_exclusion("owner")
    assert not await lens_export_allowed(owner)
    await privacy_endpoints.update_lens_privacy(privacy_endpoints.LensPrivacyPreference(opted_out=False), "owner")
    assert await lens_export_allowed(owner)
    await privacy_endpoints.update_lens_privacy(privacy_endpoints.LensPrivacyPreference(opted_out=True), "owner")
    assert not await lens_export_allowed(owner)
