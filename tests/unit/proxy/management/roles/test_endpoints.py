from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import product
from typing import Final

import pytest
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.control_plane.proxy.allowlist import NOT_SERVED, Allowed, Denied, decide
from litellm.proxy.management.roles.permissions import Permission
from tests.unit.proxy.management.roles.role_switch import switch_roles

pytestmark = pytest.mark.usefixtures("row_stores")

MINE: Final = "/management/v1/users/me/permissions"
EVERY_PERMISSION: Final = sorted(permission.value for permission in Permission)


@dataclass(slots=True)
class FakeDatabase:
    rows: Sequence[Mapping[str, object]] = ()
    failure: Exception | None = None
    reads: list[str] = field(default_factory=list)

    @property
    def writer_db(self) -> "FakeDatabase":
        return self

    @asynccontextmanager
    async def tx(self, **limits: object) -> AsyncIterator["FakeDatabase"]:
        yield self

    async def execute_raw(self, query: str) -> int:
        return 0

    async def query_raw(self, query: str, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        self.reads.extend(user_ids)
        if self.failure is not None:
            raise self.failure
        return [{**row, "user_id": user_id} for user_id, row in product(user_ids, self.rows)]


@pytest.fixture
def signed_in(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[UserAPIKeyAuth]]:
    switch_roles(monkeypatch, True)
    caller: Final = [
        UserAPIKeyAuth(user_id="someone", user_role=LitellmUserRoles.INTERNAL_USER, jwt_claims={"sub": "someone"})
    ]
    proxy_server.app.dependency_overrides[user_api_key_auth] = lambda: caller[0]
    yield caller
    del proxy_server.app.dependency_overrides[user_api_key_auth]


@pytest.mark.parametrize(
    "role, held",
    [
        (LitellmUserRoles.INTERNAL_USER, ["mcp.server.read"]),
        (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, ["mcp.server.read"]),
        (LitellmUserRoles.PROXY_ADMIN, EVERY_PERMISSION),
    ],
)
def test_a_person_reads_their_own_permissions(
    signed_in: list[UserAPIKeyAuth], monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles, held: list[str]
) -> None:
    monkeypatch.setattr(
        proxy_server, "prisma_client", FakeDatabase([{"role_id": "viewer", "permissions": ["mcp.server.read"]}])
    )
    signed_in[0] = UserAPIKeyAuth(user_id="someone", user_role=role, jwt_claims={"sub": "someone"})

    response: Final = TestClient(proxy_server.app).get(MINE)

    assert (response.status_code, response.json()) == (200, {"permissions": held})


def test_roles_that_cannot_be_read_add_nothing(
    signed_in: list[UserAPIKeyAuth], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", FakeDatabase(failure=ConnectionError("away")))

    response: Final = TestClient(proxy_server.app).get(MINE)

    assert (response.status_code, response.json()) == (200, {"permissions": []})


def test_the_route_does_not_exist_while_roles_are_off(
    signed_in: list[UserAPIKeyAuth], monkeypatch: pytest.MonkeyPatch
) -> None:
    database: Final = FakeDatabase([{"role_id": "viewer", "permissions": ["mcp.server.read"]}])
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    switch_roles(monkeypatch, None)

    response: Final = TestClient(proxy_server.app).get(MINE)

    assert (response.status_code, response.json(), database.reads) == (404, {"detail": "Not Found"}, [])


def test_the_control_plane_allows_the_route_only_behind_the_dataplanes_switch() -> None:
    assert decide("GET", MINE) == Allowed(MINE, frozenset({"enable_roles"}))
    assert decide("HEAD", MINE) == Denied(MINE, NOT_SERVED)
