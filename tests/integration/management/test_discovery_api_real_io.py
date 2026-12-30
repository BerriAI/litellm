from collections.abc import Iterator, Mapping
from typing import Final
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, HTTPException, Request
from httpx2 import ASGITransport, AsyncClient
from pydantic import TypeAdapter

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.api import access, router
from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.health import DiscoverySourceHealth
from litellm.proxy.agent_discovery.inventory import DiscoveryInventory, inventory
from litellm.proxy.agent_discovery.scans import finish
from litellm.proxy.agent_discovery.sources import create
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from tests.integration.management._discovery import AWS, ROWS, isolated_store
from tests.integration.management._discovery_scans import require_claim, scan
from tests.unit.proxy.agent_endpoints.discovery_switch import switch_discovery


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


async def page(store: Store, cursor: str | None = None, missing: bool = False) -> DiscoveryInventory:
    async with store.transaction(read=True) as tx:
        return await inventory(tx, None, missing, cursor)


async def test_read_only_admin_can_only_read_discovery(store: Store):
    app: Final = FastAPI()
    app.state.discovery = store
    auth: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer")
    scope: Final = {"type": "http", "app": app}
    await scan(store, await create(store, AWS), ROWS)
    reader: Final = await access(Request({**scope, "method": "GET"}), auth)
    assert reader is store
    assert (await page(reader)).count == len(ROWS)
    with pytest.raises(HTTPException) as denied:
        await access(Request({**scope, "method": "POST"}), auth)
    assert denied.value.status_code == 403


async def test_fresh_install_api_and_role_checks(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    app: Final = FastAPI()
    app.include_router(router)

    def sign_in(role: LitellmUserRoles) -> None:
        assert callable(user_api_key_auth)
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role, user_id="operator")

    async def refusal(method: str, url: str, body: Mapping[str, object] | None = None) -> tuple[int, str]:
        response: Final = await client.request(method, url, json=body)
        assert response.headers["cache-control"] == "no-store"
        return response.status_code, str(response.json()["detail"]["code"])

    async def listed() -> Mapping[str, object]:
        response: Final = await client.get("sources")
        return TypeAdapter(Mapping[str, object]).validate_python(response.json()["sources"][0])

    sign_in(LitellmUserRoles.PROXY_ADMIN)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test/v1/agents/discovery/") as client:
        absent: Final = await client.get("sources")
        assert (absent.status_code, absent.json()) == (404, {"detail": "Not Found"})
        switch_discovery(monkeypatch, True)
        app.state.discovery = store
        async with store.slots, store.slots:
            assert await refusal("GET", "inventory?source_id=not-a-uuid") == (400, "invalid_input")
            assert await refusal("GET", "sources") == (503, "unavailable")
        assert (await client.get("sources")).json() == {"stopped": False, "sources": []}
        assert await refusal("POST", f"sources/{uuid4()}/sync") == (404, "unknown_source")
        assert await refusal("POST", "sources", {}) == (400, "invalid_input")
        created: Final = await client.post("sources", json=AWS.model_dump())
        assert created.status_code == 201, created.text
        body: Final = TypeAdapter(Mapping[str, object]).validate_json(created.content)
        assert body.keys() == DiscoverySourceHealth.model_fields.keys()
        assert not {"scan_id", "expires", "crashes", "failures", "installation_id"} & body.keys()
        assert {field: body[field] for field in DiscoverySource.model_fields} == AWS.model_dump()
        assert (body["scope"], body["stale"], body["scanning"]) == (AWS.scope, "never_scanned", False)
        assert body["eligible"] is not None and body["retry_after"] is None
        assert body == await listed()
        responses: Final = TypeAdapter(Mapping[str, object]).validate_python(
            app.openapi()["paths"]["/v1/agents/discovery/sources"]["post"]["responses"]
        )
        assert set(responses) == {"201", "400", "409", "4XX", "503"}
        assert await refusal("POST", "sources", AWS.model_dump()) == (409, "duplicate_source")
        source_id: Final = TypeAdapter(UUID).validate_python(body["source_id"])
        path: Final = "sources/" + source_id.hex
        renamed: Final = await client.patch(path, json={"revision": 1, "name": "renamed"})
        assert renamed.status_code == 200, renamed.text
        assert (renamed.json()["name"], renamed.json()["revision"]) == ("renamed", 2)
        assert renamed.json() == await listed()
        assert await refusal("PATCH", path, {"revision": 1}) == (409, "source_changed")
        assert (await client.post("stop")).json()["stopped"] is True
        assert await refusal("POST", path + "/sync") == (409, "scanning_stopped")
        assert (await client.post("resume")).json()["stopped"] is False
        assert (await client.patch(path, json={"revision": 2, "state": "paused"})).json()["stale"] == "paused"
        assert await refusal("POST", path + "/sync") == (409, "source_inactive")
        assert (await client.patch(path, json={"revision": 3, "state": "active"})).status_code == 200
        assert (await client.post(path + "/sync")).status_code == 202
        assert await refusal("GET", "inventory?state=invalid") == (400, "invalid_input")
        assert await refusal("GET", f"inventory?source_id={uuid4()}") == (404, "unknown_source")
        sign_in(LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
        for resource in ("sources", "inventory"):
            readable = await client.get(resource)
            assert (readable.status_code, readable.headers.get("cache-control")) == (200, "no-store")
        for method, url in [
            ("POST", "stop"),
            ("POST", "resume"),
            ("POST", "sources"),
            ("PATCH", path),
            ("POST", path + "/sync"),
        ]:
            assert await refusal(method, url) == (403, "forbidden")
        assert await finish(store, await require_claim(store), ROWS)
        listing: Final = await client.get("inventory")
        assert listing.status_code == 200
        assert listing.headers["cache-control"] == "no-store"
        assert listing.json()["sources"][0]["scope"] == AWS.scope
        assert listing.json()["rows"][0]["external_id"] == "000"
        assert listing.json()["rows"][0]["registration"].keys() == {"status", "agents", "reason"}
        assert listing.json()["count"] == len(ROWS)
        sign_in(LitellmUserRoles.PROXY_ADMIN)
        assert (await client.post(path + "/sync")).status_code == 202
        assert await finish(store, await require_claim(store), ROWS[1:])
        assert await refusal("GET", "inventory?cursor=" + listing.json()["next"]) == (409, "inventory_changed")
        sign_in(LitellmUserRoles.INTERNAL_USER)
        assert await refusal("GET", "sources") == (403, "forbidden")
