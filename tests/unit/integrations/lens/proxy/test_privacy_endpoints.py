from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final

import pytest
import time_machine
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.integrations.lens.proxy import privacy_endpoints
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_UserTable, hash_token
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from tests.unit.proxy._prisma import prisma_with_empty_config
from tests.unit.proxy.rust_auth_stores import FakeKeyStore, RustAuthStores, install_rust_auth_stores


class _ExclusionsDB:
    def __init__(self) -> None:
        self.metadata: dict[str, object] = {"lens_self_opted_out": True, "other": "preserved"}
        self.excluded_users = ("alder", "birch", "cedar")
        self.allow_opt_out = False
        self.writer_db = SimpleNamespace(litellm_uisettings=self, litellm_usertable=self)

    async def find_unique(self, *, where: Mapping[str, str]) -> object:
        if where == {"id": "ui_settings"}:
            return SimpleNamespace(ui_settings={"allow_lens_self_opt_out": self.allow_opt_out})
        if where == {"user_id": "owner"}:
            return LiteLLM_UserTable(user_id="owner", metadata=self.metadata)
        return None

    async def find_many(
        self, *, take: int, where: Mapping[str, Mapping[str, object]], order: Mapping[str, str]
    ) -> tuple[SimpleNamespace, ...]:
        assert order == {"user_id": "asc"}
        assert where["metadata"]["path"] == ["lens_admin_excluded"]
        cursor: Final = where.get("user_id", {}).get("gt")
        return tuple(
            SimpleNamespace(user_id=user)
            for user in self.excluded_users
            if not isinstance(cursor, str) or user > cursor
        )[:take]

    @asynccontextmanager
    async def tx(self) -> AsyncIterator["_ExclusionsDB"]:
        yield self

    async def query_raw(self, _sql: str, flag: str, user_id: str, enabled: bool) -> tuple[Mapping[str, object], ...]:
        if user_id != "owner":
            return ()
        self.metadata[flag] = enabled
        return ({"metadata": self.metadata},)


def _client(role: LitellmUserRoles) -> TestClient:
    app: Final = FastAPI()
    app.include_router(privacy_endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role, user_id="key-owner")
    return TestClient(app)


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


def test_removing_exclusion_preserves_personal_preference_and_evicts_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _client(LitellmUserRoles.PROXY_ADMIN)
    db: Final = _ExclusionsDB()
    calls: Final[list[str]] = []

    async def delete_cache(key: str) -> None:
        calls.append(key)

    monkeypatch.setattr(proxy_server, "prisma_client", db)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", SimpleNamespace(async_delete_cache=delete_cache))
    excluded: Final = client.put("/lens/admin/privacy/exclusions/owner")
    cleared: Final = client.delete("/lens/admin/privacy/exclusions/owner")
    assert (excluded.status_code, excluded.json(), cleared.status_code, cleared.json()) == (
        200,
        {"user_id": "owner", "excluded": True},
        200,
        {"user_id": "owner", "excluded": False},
    )
    assert db.metadata == {"lens_self_opted_out": True, "lens_admin_excluded": False, "other": "preserved"}
    assert calls == ["owner", "owner"]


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
    calls: Final[list[str]] = []

    async def dashboard_session(_request: Request) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_id="owner")

    async def delete_cache(key: str) -> None:
        calls.append(key)

    monkeypatch.setattr(privacy_endpoints, "dashboard_session", dashboard_session)
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", SimpleNamespace(async_delete_cache=delete_cache))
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
    assert db.metadata == {"lens_self_opted_out": True, "other": "preserved"}
    saved: Final = client.patch(path, json=preference, headers=same_origin)
    enabled_status: Final = {"opted_out": False, "excluded": False, "allow_lens_self_opt_out": True}
    assert (saved.status_code, saved.json()) == (200, enabled_status)
    status: Final = client.get(path)
    assert (status.status_code, status.json()) == (200, enabled_status)
    assert db.metadata == {"lens_self_opted_out": False, "other": "preserved"}
    assert calls == ["owner"]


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
    prisma.tx = db.tx
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "master_key", "dashboard privacy fixture")
    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": "X-Dashboard-Key"})
    headers: Final = {header: f"Bearer {key}", "origin": "http://dashboard.test", "sec-fetch-site": "cross-site"}
    path: Final = "/lens/privacy/me"
    with time_machine.travel(now, tick=False):
        status: Final = client.get(path, headers=headers)
        saved: Final = client.patch(path, headers=headers, json={"opted_out": False})
    assert (status.status_code, saved.status_code, db.metadata["lens_self_opted_out"]) == (
        expected,
        expected,
        expected != 200,
    )
