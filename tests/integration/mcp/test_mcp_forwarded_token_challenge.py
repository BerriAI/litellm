import hashlib
import json
import queue
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import httpx
import pytest
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows
from integration._support.mcp import McpPeer, register_mcp
from integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

MODES: Final = ("oauth_delegate", "true_passthrough")
ACCEPT: Final = "application/json, text/event-stream"
RENEWED: Final = "renewed-" + uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class Upstream:
    url: str
    revoked: threading.Event
    refusal: list[int]
    finish_tool: threading.Event


def _reply(identity: object, result: dict[str, object]) -> Reply:
    return Reply(body=json.dumps({"jsonrpc": "2.0", "id": identity, "result": result}).encode())


@contextmanager
def _upstream() -> Iterator[Upstream]:
    """An upstream that stops accepting the caller's token once ``revoked`` is set."""
    revoked: Final = threading.Event()
    refusal: Final = [401]
    finish_tool: Final = threading.Event()
    finish_tool.set()

    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=405)
        body: Final = json.loads(request.body)
        if revoked.is_set() and request.headers.get("authorization") != f"Bearer {RENEWED}":
            return Reply(
                status=refusal[0],
                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
            )
        if "id" not in body:
            return Reply(status=202)
        match body["method"]:
            case "initialize":
                return _reply(
                    body["id"],
                    {
                        "protocolVersion": body["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "revocable", "version": "1"},
                    },
                )
            case "tools/list":
                return _reply(body["id"], {"tools": [{"name": "whoami", "inputSchema": {"type": "object"}}]})
            case _:
                finish_tool.wait(timeout=60)
                return _reply(body["id"], {"content": [{"type": "text", "text": "ok"}], "isError": False})

    with wire_server(respond) as wire:
        yield Upstream(wire.url + "/mcp", revoked, refusal, finish_tool)


def _server(scenario: Scenario, upstream: Upstream, mode: str, **settings: object) -> str:
    alias: Final = "ft" + uuid.uuid4().hex[:8]
    register_mcp(scenario, McpPeer(upstream.url, queue.Queue()), alias, auth_type=mode, allow_all_keys=True, **settings)
    return alias


def _headers(key: str, token: str, session: str | None = None) -> dict[str, str]:
    return {
        "x-litellm-api-key": key,
        "Authorization": f"Bearer {token}",
        "Accept": ACCEPT,
        **({"mcp-session-id": session} if session else {}),
    }


def _rpc(
    gateway: Gateway, path: str, headers: dict[str, str], method: str, params: dict[str, object]
) -> httpx.Response:
    return gateway.client.post(
        path, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    )


def _call(gateway: Gateway, path: str, headers: dict[str, str], tool: str) -> httpx.Response:
    return _rpc(gateway, path, headers, "tools/call", {"name": tool, "arguments": {}})


def _session(gateway: Gateway, path: str, key: str, token: str) -> str:
    opened: Final = _rpc(
        gateway,
        path,
        _headers(key, token),
        "initialize",
        {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
    )
    assert opened.status_code == 200, opened.text
    session: Final = opened.headers["mcp-session-id"]
    gateway.client.post(
        path, headers=_headers(key, token, session), json={"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    return session


def _assert_challenge(response: httpx.Response, alias: str) -> None:
    assert response.status_code == 401, (response.status_code, response.text)
    challenge: Final = response.headers["www-authenticate"]
    assert challenge.startswith('Bearer resource_metadata="'), challenge
    assert f"/.well-known/oauth-protected-resource/{alias}/mcp" in challenge or (
        f"/.well-known/oauth-protected-resource/mcp/{alias}" in challenge
    ), challenge


def _assert_logged(key: str, statuses: list[str]) -> None:
    hashed: Final = hashlib.sha256(key.encode()).hexdigest()
    eventually(
        lambda: read_rows('SELECT status FROM "LiteLLM_SpendLogs" WHERE api_key = %s', (hashed,)),
        lambda rows: sorted(row["status"] for row in rows) == statuses,
        seconds=70,
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("stateful", (False, True), ids=("sessionless", "session"))
def test_a_token_revoked_after_listing_challenges_the_tool_call(gateway: Gateway, mode: str, stateful: bool) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, mode)
        key: Final = scenario.key()
        path: Final = f"/{alias}/mcp"
        session: Final = _session(gateway, path, key, "stale") if stateful else None
        headers: Final = _headers(key, "stale", session)
        assert _rpc(gateway, path, headers, "tools/list", {}).status_code == 200
        worked: Final = _call(gateway, path, headers, f"{alias}-whoami")
        assert worked.status_code == 200 and '"isError":false' in worked.text, worked.text

        upstream.revoked.set()
        _assert_challenge(_call(gateway, path, headers, f"{alias}-whoami"), alias)
        # The rejected call is still recorded, with the status it has always had.
        _assert_logged(key, ["success", "success"])

        renewed: Final = _headers(key, RENEWED, _session(gateway, path, key, RENEWED) if stateful else None)
        recovered: Final = _call(gateway, path, renewed, f"{alias}-whoami")
        assert recovered.status_code == 200 and '"isError":false' in recovered.text, recovered.text


@pytest.mark.parametrize("mode", MODES)
def test_a_first_call_with_a_rejected_token_is_challenged(gateway: Gateway, mode: str) -> None:
    """No listing ran for this caller, as on a worker that has not served them yet."""
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, mode)
        key: Final = scenario.key()
        upstream.revoked.set()
        _assert_challenge(_call(gateway, f"/{alias}/mcp", _headers(key, "stale"), f"{alias}-whoami"), alias)
        _assert_logged(key, ["failure"])


def test_an_upstream_403_stays_a_tool_error(gateway: Gateway) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        key: Final = scenario.key()
        headers: Final = _headers(key, "stale")
        assert _rpc(gateway, f"/{alias}/mcp", headers, "tools/list", {}).status_code == 200
        upstream.refusal[0] = 403
        upstream.revoked.set()
        refused: Final = _call(gateway, f"/{alias}/mcp", headers, f"{alias}-whoami")
        assert refused.status_code == 200 and '"isError":true' in refused.text, (refused.status_code, refused.text)


def test_a_route_naming_several_servers_keeps_the_tool_error(gateway: Gateway) -> None:
    """A 401 there would send the client to reauthorize the whole gateway, which cannot renew one upstream token."""
    with _upstream() as upstream, _upstream() as other, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        bystander: Final = _server(scenario, other, "oauth_delegate")
        key: Final = scenario.key()
        headers: Final = _headers(key, "stale")
        path: Final = f"/mcp/{alias},{bystander}"
        assert _rpc(gateway, path, headers, "tools/list", {}).status_code == 200
        upstream.revoked.set()
        refused: Final = _call(gateway, path, headers, f"{alias}-whoami")
        assert refused.status_code == 200 and '"isError":true' in refused.text, (refused.status_code, refused.text)


def test_a_large_call_that_names_its_method_last_is_challenged(gateway: Gateway) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        key: Final = scenario.key()
        headers: Final = _headers(key, "stale")
        assert _rpc(gateway, f"/{alias}/mcp", headers, "tools/list", {}).status_code == 200
        upstream.revoked.set()
        body: Final = {
            "jsonrpc": "2.0",
            "id": 1,
            "params": {"name": f"{alias}-whoami", "arguments": {"padding": "x" * 8192}},
            "method": "tools/call",
        }
        _assert_challenge(gateway.client.post(f"/{alias}/mcp", headers=headers, json=body), alias)


def test_a_slow_tool_answers_before_it_finishes(gateway: Gateway) -> None:
    """A JSON upstream sends nothing until the tool is done, which must not keep the client waiting for headers."""
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        key: Final = scenario.key()
        headers: Final = _headers(key, "stale")
        assert _rpc(gateway, f"/{alias}/mcp", headers, "tools/list", {}).status_code == 200
        upstream.finish_tool.clear()
        call: Final = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": f"{alias}-whoami", "arguments": {}},
        }
        with gateway.client.stream("POST", f"/{alias}/mcp", headers=headers, json=call, timeout=30) as response:
            assert response.status_code == 200
            upstream.finish_tool.set()
            assert '"isError":false' in response.read().decode()


def test_a_rejected_configured_authorization_header_does_not_challenge_the_caller(gateway: Gateway) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        configured: Final = {"Authorization": "Bearer " + uuid.uuid4().hex}
        alias: Final = _server(scenario, upstream, "oauth_delegate", static_headers=configured)
        key: Final = scenario.key()
        _call(gateway, f"/{alias}/mcp", _headers(key, "stale"), f"{alias}-whoami")
        upstream.revoked.set()

        response: Final = _call(gateway, f"/{alias}/mcp", _headers(key, "stale"), f"{alias}-whoami")

        assert response.status_code == 200, response.text
        assert '"isError":true' in response.text, response.text
