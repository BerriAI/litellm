"""A person connecting their own key, and the only calls that key is ever used on."""

import base64
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final

import httpx
import jwt
import pytest

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy._types import hash_token
from litellm.proxy.agent_sessions.dependencies import agent_sessions
from litellm.proxy.agent_sessions.lifecycle import AgentSessions
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.services.catalog import parse_config_services
from litellm.proxy.services.configured import load_configured_services
from litellm.proxy.services.connection_endpoints import router as connection_router
from litellm.proxy.services.connections import PersonalKeys
from litellm.proxy.services.endpoints import router
from litellm.repositories.agent_session_repository import AgentSessionRepository
from litellm.repositories.service_connection_repository import ServiceConnectionRepository
from tests._master_key import MASTER_KEY
from tests.unit.proxy.agent_sessions.conftest import platform_key
from tests.unit.proxy.agent_sessions.key_desk import KeyDesk
from tests.unit.proxy.agent_sessions.running_proxy import TOKEN, Proxy, refusal
from tests.unit.proxy.services.stand_in_api import EVERYTHING, Api, send

OWN_KEY: Final = "-".join(("alice", "own", "f00d"))
PERSONAL: Final = {
    "name": "stripe",
    "url": "https://api.example.com",
    "source": "user",
    "auth": [{"in": "header", "name": "Authorization", "prefix": "Bearer"}],
    "allow": EVERYTHING,
}
ALICE: Final = f"sk-{'a' * 12}"
BOB: Final = f"sk-{'b' * 12}"


@pytest.fixture(autouse=True)
def personal_service(proxy: Proxy, api: Api) -> object:
    proxy.app.include_router(connection_router)
    proxy.app.include_router(router)
    api.services = [PERSONAL]
    load_configured_services(api.services)
    for token, person in ((ALICE, "alice"), (BOB, "bob")):
        proxy.stores.key.rows[hash_token(token)] = {
            "token": hash_token(token),
            "user_id": person,
            "models": [],
            "expires": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
        }
        proxy.stores.service.people[person] = ["stripe"]
    yield
    load_configured_services(None)


async def connect(proxy: Proxy, token: str = ALICE, key: str = OWN_KEY) -> httpx.Response:
    return await proxy.call("PUT", "/v1/services/stripe/connection", {"key": key}, token=token)


async def test_a_persons_own_key_is_used_from_the_next_call_and_until_they_disconnect(proxy: Proxy, api: Api) -> None:
    before: Final = await send(proxy, "GET", "/apis/stripe/v1")
    assert refusal(before) == (412, "credential_not_connected")
    assert before.json()["error"]["connect_url"] == "http://proxy/v1/services/stripe/connect"

    assert (await connect(proxy)).json() == {"name": "stripe", "connected": True}
    assert (await send(proxy, "GET", "/apis/stripe/v1")).status_code == 200
    assert api.sent.headers["authorization"] == f"Bearer {OWN_KEY}"

    removed: Final = await proxy.call("DELETE", "/v1/services/stripe/connection", token=ALICE)
    assert removed.json() == {"name": "stripe", "connected": False}
    assert refusal(await send(proxy, "GET", "/apis/stripe/v1")) == (412, "credential_not_connected")
    assert len(api.received) == 1


async def test_one_persons_key_is_never_used_for_another(proxy: Proxy, api: Api) -> None:
    await connect(proxy, BOB, "bobs-key")
    assert refusal(await send(proxy, "GET", "/apis/stripe/v1")) == (412, "credential_not_connected")
    assert api.received == []


async def test_a_connected_key_is_stored_encrypted_and_no_route_returns_it(proxy: Proxy, api: Api) -> None:
    api.reply = httpx.Response(200, json={"you_sent": OWN_KEY})
    replies: Final = [
        await connect(proxy),
        await proxy.call("GET", "/v1/services", token=ALICE),
        await proxy.call("GET", "/v1/services/stripe", token=MASTER_KEY),
        await send(proxy, "GET", "/apis/stripe/v1"),
    ]
    stored: Final = str(proxy.stores.service_connection.rows)

    assert [reply.status_code for reply in replies] == [200] * 4
    assert not any(OWN_KEY in reply.text for reply in replies)
    assert len(proxy.stores.service_connection.rows) == 1
    assert OWN_KEY not in stored and base64.b64encode(OWN_KEY.encode()).decode() not in stored


@pytest.mark.parametrize(
    "body",
    [
        {"key": [OWN_KEY]},
        {"key": OWN_KEY, "extra": OWN_KEY},
        {"api_key": OWN_KEY},
        {"key": f"{OWN_KEY}\nX-Other: 1"},
        {"key": f"{OWN_KEY}\u00e9"},
        {"key": OWN_KEY * 1000},
        {"key": ""},
    ],
)
async def test_a_key_that_can_not_be_sent_is_refused_without_repeating_it(
    proxy: Proxy, body: Mapping[str, object]
) -> None:
    refused: Final = await proxy.call("PUT", "/v1/services/stripe/connection", body, token=ALICE)
    assert refused.status_code in (400, 422)
    assert OWN_KEY not in refused.text
    assert proxy.stores.service_connection.rows == {}


async def test_only_a_person_connects_a_key_and_only_for_a_service_their_team_has(proxy: Proxy) -> None:
    assert refusal(await connect(proxy, TOKEN)) == (403, "route_not_allowed")

    proxy.app.dependency_overrides[user_api_key_auth] = lambda: platform_key().model_copy(update={"user_id": "alice"})
    assert (await connect(proxy)).status_code == 403
    proxy.app.dependency_overrides.pop(user_api_key_auth)

    proxy.stores.service.people[LITELLM_PROXY_ADMIN_NAME] = ["stripe"]
    assert (await connect(proxy, MASTER_KEY)).status_code == 403
    proxy.stores.service.people["alice"] = []
    assert (await connect(proxy)).status_code == 404
    del proxy.stores.service.people["alice"]
    assert (await connect(proxy)).status_code == 403
    assert proxy.stores.service_connection.rows == {}


async def test_a_session_that_acts_for_no_person_has_no_personal_services(proxy: Proxy, api: Api) -> None:
    await connect(proxy)
    proxy.grant(services=["stripe"], user_id=None)
    assert refusal(await send(proxy, "GET", "/apis/stripe/v1")) == (403, "service_not_in_session")
    assert api.received == []


async def test_a_person_sees_what_their_teams_have_and_whether_it_is_connected(proxy: Proxy) -> None:
    async def seen(token: str) -> list[tuple[str, str, str | None]]:
        listed: Final = (await proxy.call("GET", "/v1/services", token=token)).json()["services"]
        return [(item["name"], item["status"], item["connect_url"]) for item in listed]

    page: Final = "http://proxy/v1/services/stripe/connect"
    assert await seen(ALICE) == await seen(TOKEN) == [("stripe", "not_connected", page)]
    await connect(proxy)
    assert await seen(ALICE) == await seen(TOKEN) == [("stripe", "ready", None)]
    proxy.stores.service.people["bob"] = []
    assert await seen(BOB) == []


async def test_a_new_session_is_told_how_to_reach_each_service_it_asked_for(proxy: Proxy) -> None:
    proxy.stores.agent_session.people = {("user_id", "alice"): ("alice",)}
    desk: Final = KeyDesk()
    sessions: Final = AgentSessions(AgentSessionRepository(), desk.create, desk.evict)
    proxy.app.dependency_overrides[agent_sessions] = lambda: sessions
    asked: Final = {"team_id": "team-b", "on_behalf_of": {"user_id": "alice"}, "services": ["stripe", "other"]}

    async def told() -> list[tuple[str, str, str | None]]:
        proxy.app.dependency_overrides[user_api_key_auth] = lambda: platform_key()
        started: Final = await proxy.call("POST", "/v1/agent_sessions", asked)
        del proxy.app.dependency_overrides[user_api_key_auth]
        assert started.status_code == 201, started.text
        assert [item["base_url"] for item in started.json()["services"]] == ["/apis/stripe", "/apis/other"]
        return [(item["name"], item["status"], item["connect_url"]) for item in started.json()["services"]]

    page: Final = "http://proxy/v1/services/stripe/connect"
    assert await told() == [("stripe", "not_connected", page), ("other", "not_allowed", None)]
    await connect(proxy)
    assert await told() == [("stripe", "ready", None), ("other", "not_allowed", None)]


async def test_an_unreadable_connection_refuses_the_call(proxy: Proxy, api: Api) -> None:
    await connect(proxy)
    proxy.stores.service_connection.failure = ConnectionError("down")
    assert refusal(await send(proxy, "GET", "/apis/stripe/v1")) == (503, "credential_unavailable")
    assert api.received == []


@pytest.mark.parametrize(
    ("change", "still_connected"),
    [
        ({"how_to_use": "new words"}, True),
        ({"allow": [{"methods": ["GET"], "paths": ["/v2/*"]}]}, True),
        ({"url": "https://other.example.com"}, False),
        ({"extra_hosts": ["uploads.example.com"]}, False),
        ({"auth": [{"in": "query", "name": "key"}]}, False),
        ({"auth": [{"in": "header", "name": "Authorization"}]}, False),
    ],
)
async def test_a_key_is_only_sent_where_its_owner_agreed(
    change: Mapping[str, object], still_connected: bool, proxy: Proxy
) -> None:
    keys: Final = PersonalKeys(ServiceConnectionRepository())
    before, after = (parse_config_services([service])["stripe"] for service in (PERSONAL, {**PERSONAL, **change}))
    await keys.connect("alice", before, OWN_KEY)

    assert await keys.find("alice", after) == (OWN_KEY if still_connected else None)
    assert await keys.connected("alice", (after,)) == (frozenset(("stripe",)) if still_connected else frozenset())


async def test_changing_an_address_or_removing_a_service_deletes_every_key_for_it(proxy: Proxy, api: Api) -> None:
    load_configured_services(None)
    rows: Final = proxy.stores.service_connection.rows

    async def admin(method: str, path: str, body: Mapping[str, object] | None = None) -> int:
        return (await proxy.call(method, f"/v1/services{path}", body, token=MASTER_KEY)).status_code

    assert await admin("POST", "", PERSONAL) == 201
    await connect(proxy)
    await connect(proxy, BOB)
    assert await admin("PUT", "/stripe", {**PERSONAL, "how_to_use": "new words"}) == 200
    assert len(rows) == 2
    assert await admin("PUT", "/stripe", {**PERSONAL, "url": "https://other.example.com"}) == 200
    assert rows == {}
    await connect(proxy)
    assert await admin("DELETE", "/stripe") == 200
    assert rows == {}


class Browser:
    """A browser signed in to LiteLLM's own pages as ``person``, or as no one."""

    def __init__(self, proxy: Proxy, person: str | None = "alice", key: str = ALICE) -> None:
        self.proxy: Final = proxy
        expires: Final = datetime.now(timezone.utc) + timedelta(hours=1)
        claims: Final = {"user_id": person, "key": key, "login_method": "sso", "exp": expires}
        self.cookies: Final = {"token": jwt.encode(claims, MASTER_KEY, algorithm="HS256")} if person else {}

    async def open(self) -> httpx.Response:
        return await self._send("GET")

    async def submit(self, **form: str) -> httpx.Response:
        return await self._send("POST", form)

    async def seal(self) -> str:
        found: Final = re.search(r'name=seal value="(\w+)"', (await self.open()).text)
        assert found is not None
        return found[1]

    async def _send(self, method: str, form: Mapping[str, str] | None = None) -> httpx.Response:
        transport: Final = httpx.ASGITransport(app=self.proxy.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://proxy", cookies=self.cookies) as client:
            return await client.request(method, "/v1/services/stripe/connect", data=form)


async def test_the_page_says_where_the_key_goes_and_who_is_connecting_it(proxy: Proxy, api: Api) -> None:
    page: Final = await Browser(proxy).open()
    assert page.status_code == 200
    assert all(shown in page.text for shown in ("stripe", "https://api.example.com", "alice", "Not connected"))
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]


async def test_connecting_and_disconnecting_on_the_page(proxy: Proxy, api: Api) -> None:
    browser: Final = Browser(proxy)
    sent: Final = await browser.submit(seal=await browser.seal(), action="connect", key=f" {OWN_KEY} ")
    assert (sent.status_code, sent.headers["location"]) == (303, "connect")
    after: Final = await browser.open()
    assert "Replace key" in after.text and OWN_KEY not in after.text
    assert (await send(proxy, "GET", "/apis/stripe/v1")).status_code == 200
    assert api.sent.headers["authorization"] == f"Bearer {OWN_KEY}"

    await browser.submit(seal=await browser.seal(), action="disconnect")
    assert proxy.stores.service_connection.rows == {}


async def test_someone_who_is_not_signed_in_is_sent_to_sign_in_and_back(proxy: Proxy) -> None:
    signed_out: Final = Browser(proxy, person=None)
    for answer in (await signed_out.open(), await signed_out.submit(action="connect", key=OWN_KEY)):
        assert answer.status_code == 303
        assert answer.headers["location"] == (
            "http://proxy/sso/key/generate?return_to=%2Fv1%2Fservices%2Fstripe%2Fconnect"
        )
    assert proxy.stores.service_connection.rows == {}


async def test_a_signed_out_or_mismatched_cookie_is_not_a_sign_in(proxy: Proxy) -> None:
    assert (await Browser(proxy, person="alice", key=BOB).open()).status_code == 303
    proxy.stores.key.rows.pop(hash_token(ALICE))
    assert (await Browser(proxy).open()).status_code == 303


async def test_a_form_another_site_posts_changes_nothing(proxy: Proxy) -> None:
    browser: Final = Browser(proxy)
    bobs_seal: Final = await Browser(proxy, "bob", BOB).seal()
    for seal in ("", "0" * 64, bobs_seal):
        assert (await browser.submit(seal=seal, action="connect", key=OWN_KEY)).status_code == 400
    assert proxy.stores.service_connection.rows == {}


async def test_a_key_typed_for_one_address_is_not_saved_for_another(proxy: Proxy, api: Api) -> None:
    browser: Final = Browser(proxy)
    seal: Final = await browser.seal()
    load_configured_services([{**PERSONAL, "url": "https://other.example.com"}])

    answer: Final = await browser.submit(seal=seal, action="connect", key=OWN_KEY)

    assert answer.status_code == 400
    assert "https://other.example.com" in answer.text and OWN_KEY not in answer.text
    assert proxy.stores.service_connection.rows == {}


async def test_a_name_in_the_address_bar_is_never_written_into_the_page_as_html(proxy: Proxy) -> None:
    transport: Final = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://proxy", cookies=Browser(proxy).cookies
    ) as client:
        page: Final = await client.get("/v1/services/%3Cscript%3Ealert(1)%3C%2Fscript%3E/connect")
    assert "<script" not in page.text
