from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from litellm.integrations.lens.proxy import privacy_endpoints
from litellm.proxy import proxy_server
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles


class _ExclusionsDB:
    def __init__(self) -> None:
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
            case ("owner", opted_out, excluded):
                if isinstance(opted_out, bool):
                    self.opted_out = opted_out
                if isinstance(excluded, bool):
                    self.excluded = excluded
            case ("owner",):
                pass
            case _:
                return ()
        return ({"opted_out": self.opted_out, "excluded": self.excluded},)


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
