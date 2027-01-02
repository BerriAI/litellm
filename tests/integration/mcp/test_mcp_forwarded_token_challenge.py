import hashlib
import json
import queue
import sys
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows
from integration._support.mcp import McpPeer, register_mcp
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

MODES: Final = ("oauth_delegate", "true_passthrough")
ACCEPT: Final = "application/json, text/event-stream"
RENEWED: Final = "renewed-" + uuid.uuid4().hex
READS: Final = ("prompts/get", "resources/read")
MODERN: Final = "2026-07-28"
RESULTS: Final = {
    "prompts/get": {"messages": [{"role": "user", "content": {"type": "text", "text": "prompt-ok"}}]},
    "resources/read": {"contents": [{"uri": "test://doc", "text": "resource-ok"}]},
}
STDIO_PEER: Final = """
import json, os, sys, time

results, release, error = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    reply = {"jsonrpc": "2.0", "id": message["id"]}
    if message["method"] == "initialize":
        reply["result"] = {
            "protocolVersion": message["params"]["protocolVersion"],
            "capabilities": {"prompts": {}, "resources": {}},
            "serverInfo": {"name": "stdio-reads", "version": "1"},
        }
    else:
        while release and not os.path.exists(release):
            time.sleep(0.01)
        reply.update({"error": json.loads(error)} if error else {"result": results[message["method"]]})
    print(json.dumps(reply), flush=True)
"""


@dataclass(frozen=True, slots=True)
class Upstream:
    url: str
    revoked: threading.Event
    refusal: list[int]
    finish_tool: threading.Event
    read_statuses: list[int]
    read_errors: list[int]
    finish_stream: threading.Event


def _reply(identity: object, result: dict[str, object]) -> Reply:
    return Reply(body=json.dumps({"jsonrpc": "2.0", "id": identity, "result": result}).encode())


@contextmanager
def _upstream() -> Iterator[Upstream]:
    """An upstream that stops accepting the caller's token once ``revoked`` is set."""
    revoked: Final = threading.Event()
    refusal: Final = [401]
    finish_tool: Final = threading.Event()
    finish_tool.set()
    read_statuses: Final[list[int]] = []
    read_errors: Final[list[int]] = []
    finish_stream: Final = threading.Event()
    finish_stream.set()

    def respond(request: Request) -> Reply:
        # Checked before the method, so an sse server is refused on its GET.
        if revoked.is_set() and request.headers.get("authorization") != f"Bearer {RENEWED}":
            return Reply(
                status=refusal[0],
                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
            )
        if request.method != "POST":
            return Reply(status=405)
        body: Final = json.loads(request.body)
        if "id" not in body:
            return Reply(status=202)
        match body["method"]:
            case "initialize":
                return _reply(
                    body["id"],
                    {
                        "protocolVersion": body["params"]["protocolVersion"],
                        "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                        "serverInfo": {"name": "revocable", "version": "1"},
                    },
                )
            case "tools/list":
                return _reply(body["id"], {"tools": [{"name": "whoami", "inputSchema": {"type": "object"}}]})
            case "resources/list":
                return _reply(body["id"], {"resources": []})
            case "resources/templates/list":
                return _reply(body["id"], {"resourceTemplates": []})
            case "prompts/get" | "resources/read":
                finish_tool.wait(timeout=60)
                if read_statuses:
                    return Reply(status=read_statuses[0])
                if read_errors:
                    error: Final = {"code": read_errors[0], "message": "refused"}
                    return Reply(body=json.dumps({"jsonrpc": "2.0", "id": body["id"], "error": error}).encode())
                if not finish_stream.is_set():
                    result: Final = {"jsonrpc": "2.0", "id": body["id"], "result": RESULTS[body["method"]]}
                    return Reply(
                        content_type="text/event-stream",
                        chunks=(b": accepted\n\n", f"event: message\ndata: {json.dumps(result)}\n\n".encode()),
                        gate_after_first=finish_stream,
                    )
                return _reply(body["id"], RESULTS[body["method"]])
            case _:
                finish_tool.wait(timeout=60)
                return _reply(body["id"], {"content": [{"type": "text", "text": "ok"}], "isError": False})

    with wire_server(respond) as wire:
        yield Upstream(wire.url + "/mcp", revoked, refusal, finish_tool, read_statuses, read_errors, finish_stream)


def _register(scenario: Scenario, peer: McpPeer, mode: str, **settings: object) -> str:
    alias: Final = "ft" + uuid.uuid4().hex[:8]
    register_mcp(scenario, peer, alias, auth_type=mode, allow_all_keys=True, **settings)
    return alias


def _server(scenario: Scenario, upstream: Upstream, mode: str, **settings: object) -> str:
    return _register(scenario, McpPeer(upstream.url, queue.Queue()), mode, **settings)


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


def _stdio_server(scenario: Scenario, directory: Path, release: str = "", error: str = "") -> str:
    script: Final = directory / f"reads-{uuid.uuid4().hex}.py"
    script.write_text(STDIO_PEER)
    args: Final = (str(script), json.dumps(RESULTS), release, error)
    return _register(scenario, McpPeer("", queue.Queue(), "stdio", sys.executable, args), "oauth_delegate")


def _read_params(method: str, alias: str) -> dict[str, object]:
    return {"name": f"{alias}-greet"} if method == "prompts/get" else {"uri": "test://doc"}


def _read(gateway: Gateway, path: str, headers: dict[str, str], method: str, alias: str) -> httpx.Response:
    return _rpc(gateway, path, headers, method, _read_params(method, alias))


def _modern_read(gateway: Gateway, path: str, headers: dict[str, str], method: str, alias: str) -> httpx.Response:
    params: Final = _read_params(method, alias)
    meta: Final = {
        "io.modelcontextprotocol/protocolVersion": MODERN,
        "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    modern: Final = {
        "MCP-Protocol-Version": MODERN,
        "Mcp-Method": method,
        "Mcp-Name": str(params.get("name", params.get("uri"))),
    }
    return _rpc(gateway, path, {**headers, **modern}, method, {**params, "_meta": meta})


@contextmanager
def _modern_gateway(gateway: Gateway, directory: Path) -> Iterator[Gateway]:
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    advertised: Final = ["2025-11-25", MODERN]
    config: Final = {**base, "general_settings": {**base["general_settings"], "mcp_advertised_versions": advertised}}
    path: Final = directory / "modern.yaml"
    path.write_text(yaml.safe_dump(config))
    with owned_proxy(gateway, directory, {"DISABLE_SCHEMA_UPDATE": "true"}, config=path) as modern:
        yield modern


def _assert_error(response: httpx.Response, status: int = 200) -> None:
    assert response.status_code == status and '"error"' in response.text, (response.status_code, response.text)


@pytest.mark.parametrize("method", READS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("transport", ("http", "sse"))
@pytest.mark.parametrize("stateful", (False, True), ids=("sessionless", "session"))
def test_a_rejected_credential_on_a_read_answers_401(
    gateway: Gateway, method: str, mode: str, transport: str, stateful: bool
) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _register(scenario, McpPeer(upstream.url, queue.Queue(), transport), mode)
        key: Final = scenario.key()
        path: Final = f"/{alias}/mcp"
        headers: Final = _headers(key, "stale", _session(gateway, path, key, "stale") if stateful else None)
        upstream.revoked.set()

        _assert_challenge(_read(gateway, path, headers, method, alias), alias)


def test_a_rejected_credential_on_a_modern_read_answers_401(gateway: Gateway, tmp_path: Path) -> None:
    with _upstream() as upstream, _modern_gateway(gateway, tmp_path) as modern, modern.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        headers: Final = _headers(scenario.key(), "stale")
        for method in READS:
            upstream.revoked.clear()
            accepted: Final = _modern_read(modern, f"/{alias}/mcp", headers, method, alias)
            assert accepted.status_code == 200 and "-ok" in accepted.text, accepted.text
            upstream.revoked.set()

            _assert_challenge(_modern_read(modern, f"/{alias}/mcp", headers, method, alias), alias)


@pytest.mark.parametrize("padding", (0, 8192), ids=("small", "large"))
@pytest.mark.parametrize("method", READS)
def test_an_accepted_read_returns_its_result(gateway: Gateway, method: str, padding: int) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        headers: Final = _headers(scenario.key(), "stale")
        params: Final = {**_read_params(method, alias), "_meta": {"padding": "x" * padding}}

        response: Final = _rpc(gateway, f"/{alias}/mcp", headers, method, params)

        assert response.status_code == 200 and "-ok" in response.text, response.text


@pytest.mark.parametrize(("status", "code"), ((403, None), (500, None), (None, -32602)))
@pytest.mark.parametrize("method", READS)
def test_other_read_failures_keep_their_answer(
    gateway: Gateway, method: str, status: int | None, code: int | None
) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        upstream.read_statuses.extend(() if status is None else (status,))
        upstream.read_errors.extend(() if code is None else (code,))
        alias: Final = _server(scenario, upstream, "oauth_delegate")

        _assert_error(_read(gateway, f"/{alias}/mcp", _headers(scenario.key(), "stale"), method, alias))


def test_other_modern_read_failures_keep_their_status(gateway: Gateway, tmp_path: Path) -> None:
    cases: Final = ((403, None, 200), (500, None, 200), (None, -32602, 400), (None, -32601, 404))
    with _upstream() as upstream, _modern_gateway(gateway, tmp_path) as modern, modern.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        headers: Final = _headers(scenario.key(), "stale")
        for method in READS:
            for status, code, answered in cases:
                upstream.read_statuses[:] = () if status is None else (status,)
                upstream.read_errors[:] = () if code is None else (code,)

                _assert_error(_modern_read(modern, f"/{alias}/mcp", headers, method, alias), answered)


@pytest.mark.parametrize("method", READS)
def test_reads_without_a_client_credential_keep_their_answer(gateway: Gateway, method: str, tmp_path: Path) -> None:
    spec: Final = tmp_path / "openapi.json"
    spec.write_text(json.dumps({"openapi": "3.0.0", "info": {"title": "t", "version": "1"}, "paths": {}}))
    refused: Final = json.dumps({"code": -32000, "message": "refused"})
    with _upstream() as upstream, _upstream() as other, gateway.scenario() as scenario:
        configured: Final = {"Authorization": "Bearer " + uuid.uuid4().hex}
        aliases: Final = (
            _server(scenario, upstream, "oauth_delegate", static_headers=configured),
            _server(scenario, upstream, "bearer_token", credentials={"auth_value": uuid.uuid4().hex}),
            _register(scenario, McpPeer(upstream.url, queue.Queue(), spec_path=spec), "oauth_delegate"),
            _stdio_server(scenario, tmp_path, error=refused),
        )
        pair: Final = (
            _server(scenario, upstream, "oauth_delegate"),
            _server(scenario, other, "oauth_delegate"),
        )
        headers: Final = _headers(scenario.key(), "stale")
        upstream.revoked.set()

        for alias in aliases:
            _assert_error(_read(gateway, f"/{alias}/mcp", headers, method, alias))
        _assert_error(_read(gateway, f"/mcp/{pair[0]},{pair[1]}", headers, method, pair[0]))


@pytest.mark.parametrize("method", READS)
def test_a_slow_read_starts_its_response(gateway: Gateway, method: str, tmp_path: Path) -> None:
    release: Final = tmp_path / "release"
    with _upstream() as upstream, gateway.scenario() as scenario:
        slow_http: Final = _server(scenario, upstream, "oauth_delegate")
        slow_stdio: Final = _stdio_server(scenario, tmp_path, release=str(release))
        headers: Final = _headers(scenario.key(), "stale")
        upstream.finish_tool.clear()
        # An http read is held for the 10 s limit; a stdio read is never held, so it must start well before that.
        for alias, timeout, finish in (
            (slow_http, 30, upstream.finish_tool.set),
            (slow_stdio, 5, release.touch),
        ):
            read: Final = {"jsonrpc": "2.0", "id": 1, "method": method, "params": _read_params(method, alias)}
            with gateway.client.stream(
                "POST", f"/{alias}/mcp", headers=headers, json=read, timeout=timeout
            ) as response:
                assert response.status_code == 200
                finish()
                assert "-ok" in response.read().decode()


@pytest.mark.parametrize("method", READS)
def test_an_accepted_read_starts_its_response_before_the_upstream_finishes(gateway: Gateway, method: str) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        headers: Final = _headers(scenario.key(), "stale")
        upstream.finish_stream.clear()
        read: Final = {"jsonrpc": "2.0", "id": 1, "method": method, "params": _read_params(method, alias)}
        # Shorter than the 10 s hold: only the upstream's 200 can have released the response.
        with gateway.client.stream("POST", f"/{alias}/mcp", headers=headers, json=read, timeout=5) as response:
            assert response.status_code == 200
            upstream.finish_stream.set()
            assert "-ok" in response.read().decode()


@pytest.mark.parametrize("method_last", (False, True), ids=("method-first", "method-last"))
@pytest.mark.parametrize("method", READS)
def test_a_large_read_is_still_challenged(gateway: Gateway, method: str, method_last: bool) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, "oauth_delegate")
        headers: Final = _headers(scenario.key(), "stale")
        upstream.revoked.set()
        params: Final = {**_read_params(method, alias), "_meta": {"padding": "x" * 8192}}
        fields: Final = (("jsonrpc", "2.0"), ("id", 1), ("method", method), ("params", params))
        body: Final = dict((*fields[:2], fields[3], fields[2]) if method_last else fields)

        _assert_challenge(gateway.client.post(f"/{alias}/mcp", headers=headers, json=body), alias)
