"""Opt-in and rollback coverage for SCIM userName persistence."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient

from litellm.proxy._types import LiteLLM_UserTable
from tests.unit.proxy.management_endpoints.scim import test_scim_v2_endpoints as endpoints

proxy_scim_client = endpoints.proxy_scim_client
proxy_admin_caller = endpoints.proxy_admin_caller


@pytest.fixture
def persist_user_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from litellm.proxy import proxy_server

    config: Final = tmp_path / "scim.yaml"
    config.write_text("scim_settings:\n  persist_user_name: true\n")
    monkeypatch.setattr(proxy_server, "user_config_file_path", str(config))
    monkeypatch.setattr(proxy_server.proxy_config, "config", {"scim_settings": {"persist_user_name": True}})


class _OneUserTable:
    def __init__(self, row: LiteLLM_UserTable) -> None:
        self.row = row

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        skip: int | None = None,
        take: int | None = None,
        order: Mapping[str, str] | None = None,
    ) -> list[LiteLLM_UserTable]:
        return [self.row]

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        return 1

    async def find_unique(self, where: Mapping[str, object]) -> LiteLLM_UserTable | None:
        return self.row if where.get("user_id") == self.row.user_id else None

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> LiteLLM_UserTable:
        assert where == {"user_id": self.row.user_id}
        self.row = self.row.model_copy(update={"metadata": json.loads(str(data["metadata"]))})
        return self.row


@pytest.mark.asyncio
@pytest.mark.usefixtures("persist_user_name")
@pytest.mark.parametrize(
    "matched_by",
    ["1b2c-object-id", "jane.doe@example.com"],
    ids=["user-id", "email"],
)
async def test_every_user_response_after_a_lookup_carries_the_username_the_lookup_matched(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    matched_by: str,
):
    """Entra looks a user up by userName, then reads it back by id, and treats two userNames for one id
    as two users (DuplicateTargetEntries)"""
    existing: Final = LiteLLM_UserTable(
        user_id="1b2c-object-id",
        user_email="jane.doe@example.com",
        user_alias="Jane Doe",
        teams=[],
        metadata={},
    )
    endpoints._proxy_database(monkeypatch, users=_OneUserTable(existing), teams=MagicMock())

    async with proxy_scim_client as client:
        lookup: Final = await client.get("/scim/v2/Users", params={"filter": f'userName eq "{matched_by}"'})
        readback: Final = await client.get("/scim/v2/Users/1b2c-object-id")

    assert (lookup.status_code, readback.status_code) == (200, 200)
    assert (lookup.json()["Resources"][0]["userName"], readback.json()["userName"]) == (matched_by, matched_by)


@pytest.mark.asyncio
@pytest.mark.usefixtures("persist_user_name")
@pytest.mark.parametrize(
    "operation",
    [
        {"op": "replace", "path": "userName", "value": "renamed-object-id"},
        {"op": "replace", "value": {"userName": "renamed-object-id"}},
    ],
    ids=["path", "pathless"],
)
async def test_a_patched_username_is_the_username_the_user_is_read_back_with(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    operation: dict[str, object],
):
    existing: Final = LiteLLM_UserTable(
        user_id="1b2c-object-id",
        user_email="jane.doe@example.com",
        teams=[],
        metadata={},
    )
    endpoints._proxy_database(monkeypatch, users=_OneUserTable(existing), teams=MagicMock())

    async with proxy_scim_client as client:
        patched: Final = await client.patch(
            "/scim/v2/Users/1b2c-object-id",
            json={"schemas": ["urn:ietf:params:scim:api:messages:2.0:PatchOp"], "Operations": [operation]},
        )
        readback: Final = await client.get("/scim/v2/Users/1b2c-object-id")

    assert (patched.status_code, readback.status_code) == (200, 200), patched.text
    assert (patched.json()["userName"], readback.json()["userName"]) == ("renamed-object-id", "renamed-object-id")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"scim_settings": {"persist_user_name": False}},
        {"scim_settings": {"persist_user_name": "false"}},
        {"scim_settings": {"persist_user_name": "true"}},
        {"scim_settings": {"persist_user_name": 1}},
    ],
)
async def test_disabled_persistence_keeps_lookup_read_only_and_ignores_saved_names(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, object],
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server.proxy_config, "config", settings)
    row: Final = LiteLLM_UserTable(
        user_id="object-id",
        user_email="jane@example.com",
        teams=[],
        metadata={"scim_metadata": {"userName": "saved-name", "familyName": "Doe"}},
    )
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=row)
    users.find_many = AsyncMock(return_value=[row])
    users.count = AsyncMock(return_value=1)
    users.update = AsyncMock()
    endpoints._proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        lookup: Final = await client.get("/scim/v2/Users", params={"filter": 'userName eq "object-id"'})
        listed: Final = await client.get("/scim/v2/Users")
        direct: Final = await client.get("/scim/v2/Users/object-id")
    assert lookup.status_code == listed.status_code == direct.status_code == 200
    assert lookup.json()["Resources"][0]["userName"] == "object-id"
    assert direct.json()["userName"] == listed.json()["Resources"][0]["userName"] == "jane@example.com"
    assert direct.json()["name"]["familyName"] == "Doe"
    users.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize("enabled", [False, True])
async def test_scim_profile_writes_only_store_username_when_enabled(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    enabled: bool,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server.proxy_config, "config", {"scim_settings": {"persist_user_name": enabled}})
    row: Final = LiteLLM_UserTable(user_id="internal", user_email="jane@example.com", teams=[], metadata={})
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=None if method == "POST" else row)
    users.find_first = AsyncMock(return_value=row)
    users.update = AsyncMock(return_value=row)
    endpoints._proxy_database(monkeypatch, users=users, teams=MagicMock())
    async with proxy_scim_client as client:
        response: Final = await client.request(
            method,
            "/scim/v2/Users" if method == "POST" else "/scim/v2/Users/internal",
            json={
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                "userName": "object-id",
                "emails": [{"value": "jane@example.com"}],
            },
        )
    assert response.status_code == (201 if method == "POST" else 200), response.text
    assert response.json()["id"] == "internal"
    names: Final = json.loads(users.update.await_args.kwargs["data"]["metadata"])["scim_metadata"]
    assert names == {"givenName": None, "familyName": None, **({"userName": "object-id"} if enabled else {})}


@pytest.mark.asyncio
@pytest.mark.parametrize("pathless", [False, True])
async def test_disabled_persistence_preserves_legacy_username_patch(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    pathless: bool,
) -> None:
    row: Final = LiteLLM_UserTable(user_id="object-id", user_email="jane@example.com", teams=[], metadata={})
    users: Final = _OneUserTable(row)
    endpoints._proxy_database(monkeypatch, users=users, teams=MagicMock())
    operation: Final = (
        {"op": "replace", "value": {"userName": "new"}}
        if pathless
        else {"op": "replace", "path": "userName", "value": "new"}
    )
    async with proxy_scim_client as client:
        response: Final = await client.patch("/scim/v2/Users/object-id", json={"Operations": [operation]})
    assert response.status_code == 200, response.text
    assert response.json()["userName"] == "jane@example.com"
    assert users.row.metadata == ({"scim_metadata": {}} if pathless else {"username": "new", "scim_metadata": {}})
