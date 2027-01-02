import asyncio
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final, Literal
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
import pytest
from integration._support.client import JSON_OBJECT, Gateway, string_value
from integration._support.mcp import call_tool
from integration._support.mcp_connect import (
    Authorization,
    Desktop,
    ProtectedServer,
    call_add,
    desktop,
    protected_server,
    sdk,
)
from integration._support.sign_in import signed_in
from integration._support.wire import Reply, wire_server
from mcp import ClientSession
from mcp.types import TextContent


@dataclass(frozen=True, slots=True)
class Connect:
    base: str
    desktop: Desktop
    browser: httpx.Client
    selected: ProtectedServer
    other: ProtectedServer
    owner: str = field(repr=False)
    second: str = field(repr=False)

    def start(self) -> str:
        response: Final = self.desktop.authorization.start(
            self.browser, self.desktop.authorize_url, resource=f"{self.base}/mcp/{self.selected.alias}"
        )
        assert response.status_code == 303
        location: Final = response.headers["location"]
        assert location.partition("?")[0] == self.base + "/ui/connect/"
        return parse_qs(urlsplit(location).query)["connect_flow"][0]

    def connected(self, flow: str) -> bool:
        description: Final = JSON_OBJECT.validate_json(
            self.browser.get("/authorize/flow", params={"flow": flow}).raise_for_status().content
        )
        assert description["state"] == "interactive"
        assert description["server_id"] == self.selected.identity
        connected: Final = description["connected"]
        assert isinstance(connected, bool)
        return connected

    def has_grant(self, server: ProtectedServer) -> bool:
        status: Final = JSON_OBJECT.validate_json(
            httpx.get(
                f"{self.base}/v1/mcp/server/{server.identity}/oauth-user-credential/status",
                headers={"Authorization": f"Bearer {self.owner}"},
                trust_env=False,
            )
            .raise_for_status()
            .content
        )
        granted: Final = status["has_credential"]
        assert isinstance(granted, bool)
        return granted

    def consent(self, server: ProtectedServer, decision: Literal["approve", "deny"]) -> None:
        with (
            wire_server(lambda _: Reply()) as listener,
            httpx.Client(base_url=self.base, headers={"x-litellm-api-key": self.owner}, trust_env=False) as member,
        ):
            redirect: Final = listener.url + "/return"
            registered: Final = member.post(
                f"/{server.alias}/register", json={"client_name": "integration", "redirect_uris": [redirect]}
            )
            assert registered.status_code in (200, 201)
            upstream: Final = Authorization(
                string_value(JSON_OBJECT.validate_json(registered.content)["client_id"]), redirect
            )
            started: Final = upstream.start(member, f"/{server.alias}/authorize", scope="tools.call")
            assert started.status_code in (302, 307)
            location: Final = started.headers["location"]
            assert location.partition("?")[0] == server.issuer.issuer + "/authorize"
            with httpx.Client(trust_env=False) as vendor:
                page: Final = vendor.get(location)
                assert page.status_code == 200
                assert "Approve" in page.text and "Deny" in page.text
                assert len(server.issuer.codes) == 0
                answered: Final = vendor.post(location, data={"decision": decision})
                assert answered.status_code == (302 if decision == "approve" else 303)
            callback: Final = answered.headers["location"]
            assert callback.partition("?")[0] == server.consent.redirect_uri
            returned: Final = member.get(callback)
            assert returned.status_code == 302
            destination: Final = returned.headers["location"]
            assert destination.partition("?")[0] == redirect
            assert httpx.get(destination, trust_env=False).status_code == 200
            (received,) = listener.drain()
            if decision == "deny":
                assert parse_qs(urlsplit(received.target).query) == {
                    "state": [upstream.state],
                    "error": ["access_denied"],
                }
                assert not server.issuer.codes and not server.issuer.access_tokens
                return
            token: Final = upstream.exchange(member, f"/{server.alias}/token", listener.url + received.target)
            assert server.issuer.is_live(token)
            assert len(server.issuer.access_tokens) == 1
            (exchange,) = server.issuer.token_requests()
            assert exchange["grant_type"] == "authorization_code"
            assert not server.issuer.clients
            assert not server.issuer.codes

    def refuse_finish(self, flow: str) -> None:
        refused: Final = self.browser.post("/authorize/complete", data={"flow": flow, "decision": "approve"})
        assert refused.status_code == 400
        assert JSON_OBJECT.validate_json(refused.content)["error"] == "invalid_request"
        assert self.desktop.listener.received.empty()

    def finish(self, flow: str, decision: Literal["approve", "deny"]) -> None:
        completed: Final = self.browser.post("/authorize/complete", data={"flow": flow, "decision": decision})
        assert completed.status_code == 303
        callback: Final = completed.headers["location"]
        assert callback.partition("?")[0] == self.desktop.authorization.redirect_uri
        assert httpx.get(callback, trust_env=False).status_code == 200


@contextmanager
def connect(gateway: Gateway, index: int) -> Generator[Connect]:
    base: Final = str(gateway.client.base_url).rstrip("/")
    with gateway.scenario() as scenario, httpx.Client(base_url=base, trust_env=False) as browser:
        user: Final = scenario.user(user_role="internal_user")
        signed_in(gateway, scenario, user)
        # /v2/login leaves the dashboard's session cookie on the client that posted it
        browser.cookies.set("token", gateway.client.cookies["token"])
        gateway.client.cookies.clear()
        first: Final = protected_server(scenario, user)
        second: Final = protected_server(scenario, user)
        client: Final = scenario.cleanups.enter_context(desktop(base))
        team: Final = scenario.team(object_permission={"mcp_servers": [first.identity, second.identity]})
        gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": user}})
        owner: Final = scenario.key(user_id=user, team_id=team, duration="10m")
        other: Final = scenario.key(user_id=scenario.member(team), team_id=team, duration="10m")
        servers: Final = (first, second)
        yield Connect(base, client, browser, servers[index], servers[1 - index], owner, other)


@pytest.mark.parametrize("index", [0, 1])
def test_finish_connects_only_the_selected_server_and_member(gateway: Gateway, index: int) -> None:
    with connect(gateway, index) as case:
        flow: Final = case.start()
        assert case.connected(flow) is False
        case.refuse_finish(flow)
        case.consent(case.selected, "approve")
        assert case.connected(flow) is True
        assert case.has_grant(case.selected) is True
        assert case.has_grant(case.other) is False
        assert case.desktop.listener.received.empty()
        assert case.selected.executions.empty() and case.other.executions.empty()
        case.finish(flow, "approve")
        assert case.desktop.listener.received.qsize() == 1
        session: Final = case.desktop.exchange()
        assert not case.selected.issuer.is_live(session)
        assert case.selected.executions.empty() and case.other.executions.empty()
        target: Final = case.selected
        assert asyncio.run(call_add(case.base, session, target.tool)) == f"{target.alias}: 42"
        assert target.executions.qsize() == 1 and case.other.executions.empty()
        args: Final[dict[str, object]] = {"a": 20, "b": 22}
        denied: Final = call_tool(gateway, case.second, target.identity, target.tool, args)
        assert denied.status_code == 401
        asyncio.run(assert_native_denial(case))
        assert target.executions.qsize() == 1 and case.other.executions.empty()
        assert asyncio.run(call_add(case.base, session, target.tool)) == f"{target.alias}: 42"
        assert target.executions.qsize() == 2 and case.other.executions.empty()
        assert case.desktop.listener.received.empty()
        assert not case.other.issuer.access_tokens


async def refused_call(client: ClientSession, tool: str) -> str:
    result: Final = await client.call_tool(tool, {"a": 20, "b": 22})
    assert result.is_error
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


async def assert_native_denial(case: Connect) -> None:
    async with sdk(case.base, case.second) as client:
        assert "unauthorized" in (await refused_call(client, case.selected.tool)).lower()


async def assert_other_server_out_of_reach(case: Connect, session_token: str) -> None:
    async with sdk(case.base, session_token) as client:
        names: Final = [item.name for item in (await client.list_tools()).tools]
        assert case.selected.tool in names and case.other.tool not in names
        await refused_call(client, case.other.tool)


def test_session_reaches_only_the_selected_server(gateway: Gateway) -> None:
    with connect(gateway, 0) as case:
        flow: Final = case.start()
        case.consent(case.selected, "approve")
        case.finish(flow, "approve")
        session: Final = case.desktop.exchange()
        case.consent(case.other, "approve")
        assert case.has_grant(case.other) is True
        asyncio.run(assert_other_server_out_of_reach(case, session))
        assert case.other.executions.empty()


def test_cancel_after_consent(gateway: Gateway) -> None:
    with connect(gateway, 0) as case:
        flow: Final = case.start()
        case.consent(case.selected, "approve")
        assert case.connected(flow)
        case.finish(flow, "deny")
        (callback,) = case.desktop.listener.drain()
        assert parse_qs(urlsplit(callback.target).query, keep_blank_values=True) == {
            "state": [case.desktop.authorization.state],
            "error": ["access_denied"],
        }
        assert case.selected.executions.empty() and case.other.executions.empty()


def test_deny_at_the_vendor_leaves_the_server_unconnected(gateway: Gateway) -> None:
    with connect(gateway, 0) as case:
        flow: Final = case.start()
        case.consent(case.selected, "deny")
        assert case.connected(flow) is False
        case.refuse_finish(flow)
        assert case.has_grant(case.selected) is False
        assert case.desktop.listener.received.empty()
        assert case.selected.executions.empty() and case.other.executions.empty()


@pytest.mark.parametrize("wrong_redirect", [True, False], ids=["wrong-redirect", "replay"])
def test_desktop_exchange_rejects_wrong_redirect_and_replay(gateway: Gateway, wrong_redirect: bool) -> None:
    with connect(gateway, 0) as case:
        flow: Final = case.start()
        case.consent(case.selected, "approve")
        case.finish(flow, "approve")
        (callback,) = case.desktop.listener.drain()
        authorization: Final = case.desktop.authorization
        (code,) = parse_qs(urlsplit(callback.target).query)["code"]
        form: Final = {
            "grant_type": "authorization_code",
            "client_id": authorization.client_id,
            "code": code,
            "code_verifier": authorization.verifier,
            "redirect_uri": authorization.redirect_uri,
        }
        other: Final = {**form, "redirect_uri": authorization.redirect_uri + "/other"}
        with httpx.Client(trust_env=False) as http:
            if not wrong_redirect:
                assert http.post(case.desktop.token_url, data=form).status_code == 200
            denied: Final = http.post(case.desktop.token_url, data=other if wrong_redirect else form)
        error: Final = JSON_OBJECT.validate_json(denied.content)
        assert denied.status_code == 400
        assert error["error"] == "invalid_grant"
        assert not ({"access_token", "refresh_token", "id_token"} & error.keys())
        assert len(case.selected.issuer.access_tokens) == 1
        assert case.selected.executions.empty() and case.other.executions.empty()
