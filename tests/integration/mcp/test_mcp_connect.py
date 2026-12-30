import asyncio
import queue
import socket
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Final, Literal
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from integration._support.client import JSON_OBJECT, Gateway, string_value
from integration._support.mcp import call_tool
from integration._support.mcp_connect import (
    Authorization,
    Desktop,
    ProtectedServer,
    call_add,
    desktop,
    login_member,
    protected_server,
    sdk,
)
from integration._support.wire import Reply, wire_server
from mcp.types import TextContent


@dataclass(frozen=True, slots=True)
class Connect:
    cleanups: ExitStack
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

    def consent(self, decision: Literal["approve", "deny"]) -> int:
        server: Final = self.selected
        with (
            wire_server(lambda _: Reply(), port=None) as listener,
            httpx.Client(base_url=self.base, headers={"x-litellm-api-key": self.owner}, trust_env=False) as member,
        ):
            redirect: Final = listener.url + "/return"
            registered: Final = member.post(
                f"/{server.alias}/register", json={"client_name": "integration", "redirect_uris": [redirect]}
            )
            assert registered.status_code in (200, 201)
            registered_body: Final = JSON_OBJECT.validate_json(registered.content)
            raw_secret: Final = registered_body.get("client_secret")
            secret: Final = raw_secret if isinstance(raw_secret, str) and raw_secret != "dummy" else None
            upstream: Final = Authorization(string_value(registered_body["client_id"]), redirect, client_secret=secret)
            started: Final = upstream.start(member, f"/{server.alias}/authorize", scope="tools.call")
            assert started.status_code in (302, 307)
            location: Final = started.headers["location"]
            assert location.partition("?")[0] == server.issuer.issuer + "/authorize"
            with httpx.Client(trust_env=False) as vendor:
                page: Final = vendor.get(location)
                assert page.status_code == 200
                assert "Approve" in page.text and "Deny" in page.text
                assert len(server.issuer.codes) == 0
                if decision == "deny":
                    denial: Final = vendor.post(location, data={"decision": "deny"})
                    assert denial.status_code == 303
                    assert parse_qs(urlsplit(denial.headers["location"]).query)["error"] == ["access_denied"]
                    assert not server.issuer.codes and not server.issuer.access_tokens
                    return 0
                approval: Final = vendor.post(location, data={"decision": "approve"})
                assert approval.status_code == 302
            callback: Final = approval.headers["location"]
            assert callback.partition("?")[0] == server.consent.redirect_uri
            returned: Final = member.get(callback)
            assert returned.status_code == 302
            destination: Final = returned.headers["location"]
            assert destination.partition("?")[0] == redirect
            assert httpx.get(destination, trust_env=False).status_code == 200
            (received,) = listener.drain()
            token: Final = upstream.exchange(member, f"/{server.alias}/token", listener.url + received.target)
            assert server.issuer.is_live(token)
            assert len(server.issuer.access_tokens) == 1
            requests: Final = server.issuer.drain()
            vendor_registrations: Final = sum(
                1 for item in requests if item.method == "POST" and urlsplit(item.target).path == "/register"
            )
            exchanges: Final = tuple(
                {name: values[0] for name, values in parse_qs(item.body.decode()).items()}
                for item in requests
                if item.target.startswith("/token")
            )
            (exchange,) = exchanges
            assert exchange["grant_type"] == "authorization_code"
            assert server.issuer.auth_methods == [server.consent.auth_method]
            if server.consent.client_id is None:
                assert vendor_registrations == 1
                (issued_client_id,) = tuple(server.issuer.clients)
                assert issued_client_id.startswith("dcr-") and issued_client_id != server.alias
                assert exchange["client_id"] == issued_client_id
            else:
                assert vendor_registrations == 0
                assert not server.issuer.clients
                assert exchange["client_id"] == server.consent.client_id
            assert not server.issuer.codes
            return vendor_registrations

    def finish(self, flow: str, decision: Literal["approve", "deny"]) -> None:
        completed: Final = self.browser.post("/authorize/complete", data={"flow": flow, "decision": decision})
        assert completed.status_code == 303
        callback: Final = completed.headers["location"]
        assert callback.partition("?")[0] == self.desktop.authorization.redirect_uri
        assert httpx.get(callback, trust_env=False).status_code == 200


@contextmanager
def connect(
    gateway: Gateway,
    index: int,
    *,
    registration: Literal["preconfigured", "dynamic"] = "preconfigured",
) -> Generator[Connect]:
    base: Final = str(gateway.client.base_url).rstrip("/")
    with gateway.scenario() as scenario, httpx.Client(base_url=base, trust_env=False) as browser:
        user: Final = login_member(scenario, browser)
        stack: Final = scenario.cleanups
        first: Final = protected_server(scenario, user, registration=registration)
        second: Final = protected_server(scenario, user, registration=registration)
        client: Final = stack.enter_context(desktop(base))
        team: Final = scenario.team(object_permission={"mcp_servers": [first.identity, second.identity]})
        gateway.post("/team/member_add", {"team_id": team, "member": {"role": "user", "user_id": user}})
        owner: Final = scenario.key(user_id=user, team_id=team, duration="10m")
        other: Final = scenario.key(user_id=scenario.member(team), team_id=team, duration="10m")
        servers: Final = (first, second)
        yield Connect(stack, base, client, browser, servers[index], servers[1 - index], owner, other)


@pytest.mark.parametrize("index", [0, 1])
def test_finish_connects_only_the_selected_server_and_member(gateway: Gateway, index: int) -> None:
    with connect(gateway, index) as case:
        flow: Final = case.start()
        assert case.connected(flow) is False
        case.consent("approve")
        assert case.connected(flow) is True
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


async def assert_native_denial(case: Connect) -> None:
    async with sdk(case.base, case.second) as client:
        result: Final = await client.call_tool(case.selected.tool, {"a": 20, "b": 22})
        assert result.is_error
        (content,) = result.content
        assert isinstance(content, TextContent)
        assert "unauthorized" in content.text.lower()


def test_cancel_after_consent(gateway: Gateway) -> None:
    with connect(gateway, 0) as case:
        flow: Final = case.start()
        case.consent("approve")
        assert case.connected(flow)
        case.finish(flow, "deny")
        (callback,) = case.desktop.listener.drain()
        assert parse_qs(urlsplit(callback.target).query, keep_blank_values=True) == {
            "state": [case.desktop.authorization.state],
            "error": ["access_denied"],
        }
        assert case.selected.executions.empty() and case.other.executions.empty()


def assert_exchange_rejected(
    endpoint: str,
    authorization: Authorization,
    callback: str,
    *,
    wrong_redirect: bool,
    client_secret: str | None = None,
) -> None:
    assert callback.partition("?")[0] == authorization.redirect_uri
    fields: Final = parse_qs(urlsplit(callback).query, keep_blank_values=True)
    (code,) = fields["code"]
    assert fields["state"] == [authorization.state]
    form: Final = {
        "grant_type": "authorization_code",
        "client_id": authorization.client_id,
        "code": code,
        "code_verifier": authorization.verifier,
        "redirect_uri": authorization.redirect_uri,
        **({"client_secret": client_secret} if client_secret is not None else {}),
    }
    with httpx.Client(trust_env=False) as http:
        if wrong_redirect:
            denied = http.post(endpoint, data={**form, "redirect_uri": authorization.redirect_uri + "/other"})
        else:
            first: Final = http.post(endpoint, data=form)
            assert first.status_code == 200
            assert string_value(JSON_OBJECT.validate_json(first.content)["access_token"])
            denied = http.post(endpoint, data=form)
    error: Final = JSON_OBJECT.validate_json(denied.content)
    assert denied.status_code == 400
    assert error["error"] == ("invalid_client" if wrong_redirect and client_secret is not None else "invalid_grant")
    assert not ({"access_token", "refresh_token", "id_token"} & error.keys())


@pytest.mark.parametrize("wrong_redirect", [True, False], ids=["wrong-redirect", "replay"])
def test_vendor_exchange_rejects_wrong_redirect_and_replay(gateway: Gateway, wrong_redirect: bool) -> None:
    with connect(gateway, 0) as case:
        server: Final = case.selected
        issuer: Final = server.issuer
        assert server.consent.client_id is not None
        auth: Final = Authorization(server.consent.client_id, server.consent.redirect_uri)
        with httpx.Client(trust_env=False) as vendor:
            pending: Final = auth.start(vendor, issuer.issuer + "/authorize", scope="tools.call")
            assert pending.status_code == 200
            approved: Final = vendor.post(pending.url, data={"decision": "approve"})
            assert approved.status_code == 302
        assert_exchange_rejected(
            issuer.issuer + "/token",
            auth,
            approved.headers["location"],
            wrong_redirect=wrong_redirect,
            client_secret=server.consent.secret,
        )
        assert len(issuer.access_tokens) == (0 if wrong_redirect else 1)
        assert server.executions.empty() and case.other.executions.empty()


@pytest.mark.parametrize("wrong_redirect", [True, False], ids=["wrong-redirect", "replay"])
def test_desktop_exchange_rejects_wrong_redirect_and_replay(gateway: Gateway, wrong_redirect: bool) -> None:
    with connect(gateway, 0) as case:
        flow: Final = case.start()
        case.consent("approve")
        case.finish(flow, "approve")
        (callback,) = case.desktop.listener.drain()
        assert_exchange_rejected(
            case.desktop.token_url,
            case.desktop.authorization,
            case.desktop.listener.url + callback.target,
            wrong_redirect=wrong_redirect,
        )
        assert len(case.selected.issuer.access_tokens) == 1
        assert case.selected.executions.empty() and case.other.executions.empty()


def fail_cleanup() -> None:
    raise RuntimeError("cleanup failure")


def interrupt_connect(gateway: Gateway, stage: str, order: list[str], acquired: list[Connect]) -> None:
    with connect(gateway, 1) as case:
        acquired.append(case)
        case.cleanups.callback(order.append, "last")
        case.cleanups.callback(fail_cleanup)
        case.cleanups.callback(order.append, "first")
        if stage != "registration":
            flow: Final = case.start()
            case.consent("deny" if stage == "consent" else "approve")
            if stage == "callback":
                assert case.connected(flow)
                with pytest.raises(queue.Empty):
                    case.desktop.listener.received.get(timeout=0.1)
            if stage == "execution":
                case.finish(flow, "approve")
                session: Final = case.desktop.exchange()
                assert asyncio.run(call_add(case.base, session, case.selected.tool)) == f"{case.selected.alias}: 42"
                assert case.selected.executions.qsize() == 1
        raise ValueError(stage)


@pytest.mark.parametrize("stage", ["registration", "consent", "callback", "execution"])
def test_cleanup(gateway: Gateway, stage: str) -> None:
    order: Final[list[str]] = []
    acquired: Final[list[Connect]] = []
    with pytest.raises(RuntimeError, match="cleanup failure") as failure:
        interrupt_connect(gateway, stage, order, acquired)
    (case,) = acquired
    assert isinstance(failure.value.__context__, ValueError)
    assert str(failure.value.__context__) == stage
    assert order == ["first", "last"]
    assert case.browser.is_closed
    for endpoint in (
        case.desktop.listener.url,
        case.selected.url,
        case.other.url,
        case.selected.issuer.issuer,
        case.other.issuer.issuer,
    ):
        port = urlsplit(endpoint).port
        assert port is not None
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()


@pytest.mark.parametrize("registration", ["preconfigured", "dynamic"])
def test_registration_mode_controls_vendor_client_registration(
    gateway: Gateway, registration: Literal["preconfigured", "dynamic"]
) -> None:
    with connect(gateway, 0, registration=registration) as case:
        flow: Final = case.start()
        assert case.connected(flow) is False
        assert case.desktop.authorization.client_id != case.selected.alias
        if registration == "dynamic":
            fallback: Final = Authorization(case.selected.alias, case.selected.consent.redirect_uri)
            with httpx.Client(trust_env=False) as vendor:
                rejected: Final = fallback.start(vendor, case.selected.issuer.issuer + "/authorize", scope="tools.call")
                assert rejected.status_code == 400
            case.selected.issuer.drain()
        vendor_registrations: Final = case.consent("approve")
        if registration == "dynamic":
            assert vendor_registrations == 1
            assert len(case.selected.issuer.clients) == 1
        else:
            assert vendor_registrations == 0
            assert not case.selected.issuer.clients
        assert case.connected(flow) is True
        case.finish(flow, "approve")
        session: Final = case.desktop.exchange()
        assert not case.selected.issuer.is_live(session)
        assert asyncio.run(call_add(case.base, session, case.selected.tool)) == f"{case.selected.alias}: 42"
        assert case.selected.executions.qsize() == 1 and case.other.executions.empty()
        assert case.desktop.authorization.client_id not in case.selected.issuer.clients
        assert not case.other.issuer.clients and not case.other.issuer.access_tokens
