import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.mcp import (
    McpPeer,
    mcp_peer,
    openapi_peer,
    register_mcp,
    scratch_directory,
    stdio_peer,
    tool_calls,
)
from integration._support.mcp_profile_matrix import (
    ALPHA,
    BRAVO,
    DEFAULT_TENANT,
    DEFAULT_TENANT_HEADER,
    UNSUPPORTED_HOSTS,
    CallerKind,
    Carriers,
    Credential,
    Entry,
    Grant,
    Host,
    Kind,
    Observation,
    Rig,
    Seen,
    Verdict,
    assert_clean,
    assert_refused,
    assert_upstream_saw,
    build_callers,
    observe_rest,
    observe_rpc,
    profile_fixture,
    profile_peer,
    refusal_for,
    register_profiled_server,
    scan_proxy_logs,
    store_profiles_encrypted,
    sweep_responses,
    verdict,
)

ENTRIES: Final = (Entry.MCP_CALL, Entry.REST_CALL)


@dataclass(frozen=True, slots=True)
class HostedServer:
    server_id: str
    alias: str
    tool: str
    arguments: Mapping[str, object]
    received: Callable[[], tuple[Seen, ...]]
    accepts: Callable[[Credential], bool]


def _text(value: object) -> str | None:
    return value.decode() if isinstance(value, bytes) else None


def _sdk_requests(peer: McpPeer) -> tuple[Seen, ...]:
    return tuple(
        Seen(
            "tools/call",
            Credential(_text(call["headers"].get(b"authorization")), _text(call["headers"].get(b"x-api-key"))),
            _text(call["headers"].get(DEFAULT_TENANT_HEADER.encode())),
        )
        for call in tool_calls(peer.drain())
    )


def _unattributed(count: int) -> tuple[Seen, ...]:
    return tuple(Seen("tools/call", Credential(), None) for _ in range(count))


@contextmanager
def hosted(host: Host, scenario: Scenario) -> Iterator[HostedServer]:
    alias: Final = "r3" + uuid.uuid4().hex[:8]
    alpha: Final = profile_fixture(Kind.BEARER, ALPHA)
    both: Final = (alpha, profile_fixture(Kind.BEARER, BRAVO))
    match host:
        case Host.BYOK:
            with profile_peer() as peer:
                server_id: Final = register_profiled_server(scenario, peer.url, alias, (), fields={"is_byok": True})
                store_profiles_encrypted(server_id, both)
                yield HostedServer(
                    server_id,
                    alias,
                    "ping",
                    {},
                    lambda: tuple(request for request in peer.drain() if request.method == "tools/call"),
                    alpha.accepts,
                )
        case Host.SSE:
            with mcp_peer("sse") as sse:
                server_id = register_profiled_server(scenario, sse.url, alias, both, fields={"transport": "sse"})
                yield HostedServer(server_id, alias, "add", {"a": 2, "b": 3}, lambda: _sdk_requests(sse), alpha.accepts)
        case Host.STDIO:
            with stdio_peer(scratch_directory()) as stdio:
                server_id = register_mcp(scenario, stdio, alias)
                store_profiles_encrypted(server_id, both)
                yield HostedServer(
                    server_id,
                    alias,
                    "add",
                    {"a": 2, "b": 3},
                    lambda: _unattributed(len(tool_calls(stdio.drain()))),
                    alpha.accepts,
                )
        case Host.OPENAPI:
            with openapi_peer() as api:
                server_id = register_mcp(scenario, api, alias)
                store_profiles_encrypted(server_id, both)
                yield HostedServer(
                    server_id, alias, "getPet", {"petId": "7"}, lambda: _unattributed(len(api.drain())), alpha.accepts
                )


def _cells() -> Iterator[object]:
    for host in (Host.SSE, *sorted(UNSUPPORTED_HOSTS)):
        for entry in ENTRIES:
            yield pytest.param(host, entry, id=f"{host.value}-{Grant.VALID.value}-{entry.value}")


def _observe(rig: Rig, served: HostedServer, entry: Entry) -> Observation:
    if entry is Entry.MCP_CALL:
        rpc: Final = rig.caller("mcp").rpc(
            "tools/call", {"name": f"{served.alias}-{served.tool}", "arguments": dict(served.arguments)}
        )
        return observe_rpc(rpc)
    return observe_rest(
        rig.gateway.client.post(
            "/mcp-rest/tools/call",
            headers=rig.request_headers(),
            json={"server_id": served.server_id, "name": served.tool, "arguments": dict(served.arguments)},
        )
    )


@pytest.fixture(scope="module", autouse=True)
def proxy_logs_stay_clean() -> Iterator[None]:
    yield
    scan_proxy_logs()


@pytest.mark.parametrize(("host", "entry"), _cells())
def test_a_granted_profile_is_applied_on_a_host_that_takes_it_and_refused_on_one_that_does_not(
    gateway: Gateway, host: Host, entry: Entry
) -> None:
    carriers: Final = Carriers(key=Grant.VALID)
    expected: Final = verdict(has_profiles=True, carriers=carriers, host=host)
    with sweep_responses(gateway), gateway.scenario() as scenario, hosted(host, scenario) as served:
        key, headers = build_callers(scenario, served.server_id, CallerKind.KEY, carriers)
        rig: Final = Rig(gateway, served.server_id, served.alias, None, key, headers)
        served.received()

        observed: Final = _observe(rig, served, entry)
        received: Final = served.received()

        if expected is Verdict.REFUSED:
            assert received == ()
            assert_refused(entry, (observed,), refusal_for(Grant.VALID, served.server_id, host=host))
            return
        assert not observed.is_error, observed
        assert_upstream_saw(received, served.accepts, tenant=DEFAULT_TENANT)
        assert_clean(observed.text)
