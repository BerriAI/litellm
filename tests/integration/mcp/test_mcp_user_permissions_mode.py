import json
import uuid
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeAlias

import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.mcp import McpCaller, McpPeer, echo_tool, register_mcp, scripted_peer, tool_calls
from integration._support.mcp_grants import create_toolset
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

_USER_HEADER: Final = "x-integration-user"


def _additive_config(directory: Path) -> Path:
    base: Final = yaml.safe_load((Path(__file__).resolve().parents[1] / "proxy_config.yaml").read_text())
    additive: Final = {
        **base,
        "general_settings": {**base.get("general_settings", {}), "mcp_user_permissions_mode": "additive"},
    }
    path: Final = directory / "additive_mcp_user_permissions.yaml"
    path.write_text(yaml.safe_dump(additive))
    return path


@dataclass(frozen=True)
class _Server:
    alias: str
    identity: str


def _server(scenario: Scenario, peer: McpPeer) -> _Server:
    alias: Final = "userperm" + uuid.uuid4().hex[:8]
    return _Server(alias, register_mcp(scenario, peer, alias))


def _member_key(scenario: Scenario, team_id: str, grant: dict[str, list[str]]) -> str:
    user_id: Final = scenario.user(user_role="internal_user", object_permission=grant)
    scenario.gateway.post("/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": user_id}})
    return scenario.key(team_id=team_id, user_id=user_id)


@contextmanager
def _team_a_b_user_x(gateway: Gateway) -> Iterator[tuple[str, tuple[_Server, _Server, _Server]]]:
    with scripted_peer(echo_tool("echo")) as peer, gateway.scenario() as scenario:
        a, b, x = (_server(scenario, peer) for _ in range(3))
        team_id: Final = scenario.team(object_permission={"mcp_servers": [a.identity, b.identity]})
        yield _member_key(scenario, team_id, {"mcp_servers": [x.identity]}), (a, b, x)


def test_a_server_on_the_user_adds_to_the_team(gateway: Gateway, tmp_path: Path) -> None:
    with (
        owned_proxy(gateway, tmp_path, {}, config=_additive_config(tmp_path), workers=2) as additive,
        _team_a_b_user_x(additive) as (key, servers),
    ):
        aggregate: Final = McpCaller(additive, key, "mcp")
        rest: Final = McpCaller(additive, key, "rest")
        expected: Final = {f"{server.alias}-echo" for server in servers}

        listed: Final = aggregate.list_tools()
        assert {name for name in listed.tools if name.startswith("userperm")} == expected, listed.raw
        for server in servers:
            by_rest = rest.list_tools(server.identity)
            assert by_rest.ok and by_rest.tools, (server.alias, by_rest.status, by_rest.raw)
            for called in (
                aggregate.call(f"{server.alias}-echo", {"n": 1}),
                rest.call(f"{server.alias}-echo", {"n": 1}, server.identity),
            ):
                assert called.ok and called.text == '{"n": 1}', (server.alias, called.status, called.raw)


def test_without_the_setting_the_user_grant_restricts(gateway: Gateway) -> None:
    with _team_a_b_user_x(gateway) as (key, (a, b, _)):
        caller: Final = McpCaller(gateway, key, "mcp")

        listed: Final = caller.list_tools()
        assert not {f"{a.alias}-echo", f"{b.alias}-echo"} & set(listed.tools), listed.raw
        refused: Final = caller.call(f"{a.alias}-echo", {"n": 1})
        assert not refused.ok, refused.raw


def test_a_toolset_on_the_user_opens_its_route(gateway: Gateway, tmp_path: Path) -> None:
    with (
        owned_proxy(gateway, tmp_path, {}, config=_additive_config(tmp_path), workers=2) as additive,
        scripted_peer(echo_tool("echo"), echo_tool("other")) as peer,
        additive.scenario() as scenario,
    ):
        server: Final = _server(scenario, peer)
        name: Final = "userperm" + uuid.uuid4().hex[:8]
        toolset_id: Final = create_toolset(scenario, ((server.identity, "echo"),), toolset_name=name)
        key: Final = _member_key(scenario, scenario.team(), {"mcp_toolsets": [toolset_id]})
        route: Final = McpCaller(additive, key, "server_mcp", alias=f"toolset/{name}")

        listed: Final = route.list_tools()
        assert listed.ok and listed.tools == (f"{server.alias}-echo",), (listed.status, listed.raw)
        called: Final = route.call(f"{server.alias}-echo", {"n": 1})
        assert called.ok and called.text == '{"n": 1}', (called.status, called.raw)


def _header_config(directory: Path, mode: str | None) -> Path:
    base: Final = yaml.safe_load((Path(__file__).resolve().parents[1] / "proxy_config.yaml").read_text())
    mapped: Final = {
        **base,
        "general_settings": {
            **base.get("general_settings", {}),
            "user_header_mappings": [{"header_name": _USER_HEADER, "litellm_user_role": "internal_user"}],
            **({} if mode is None else {"mcp_user_permissions_mode": mode}),
        },
    }
    path: Final = directory / "header_mapped_mcp_user_permissions.yaml"
    path.write_text(yaml.safe_dump(mapped))
    return path


def _scripted_model(request: Request) -> Reply:
    """Calls the tool the input names, then answers once it is handed the result."""
    if request.method == "GET":
        return Reply(body=b'{"object":"list","data":[]}')
    body: Final = json.loads(request.body)
    asked: Final = body["input"]
    answered: Final = asked == "nothing" or (
        not isinstance(asked, str) and any(item.get("type") == "function_call_output" for item in asked)
    )
    name: Final = asked if isinstance(asked, str) else asked[0]["content"]
    output: Final = (
        {
            "type": "message",
            "id": "msg_done",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "done", "annotations": []}],
        }
        if answered
        else {
            "type": "function_call",
            "id": "fc_echo",
            "call_id": "call_echo",
            "name": name if isinstance(name, str) else name[0]["text"],
            "arguments": json.dumps({"n": 1}),
            "status": "completed",
        }
    )
    return Reply(
        body=json.dumps(
            {
                "id": f"resp_{uuid.uuid4().hex}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "gpt-4o-mini",
                "output": [output],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            }
        ).encode()
    )


@dataclass(frozen=True)
class _Headered:
    """A team of two servers, a key owner and another user who each add one of them and one of their own."""

    proxy: Gateway
    scenario: Scenario
    model: str
    sent_to_model: list[tuple[str, ...]]
    servers: Mapping[str, tuple[_Server, McpPeer]]
    team_id: str
    users: Mapping[str, str]

    def key(self) -> str:
        return self.scenario.key(team_id=self.team_id, user_id=self.users["owner"])

    def headers(self, named: str) -> Mapping[str, str]:
        return {} if named == "absent" else {_USER_HEADER: self.users[named]}


_GRANTS: Final = MappingProxyType(
    {"team": ("team_owner", "team_other"), "owner": ("team_owner", "owner_only"), "other": ("team_other", "other_only")}
)
_EVERY_SERVER: Final = ("team_owner", "team_other", "owner_only", "other_only")
_ENTRIES: Final = ("mcp", "rest", "responses")


@pytest.fixture(scope="module", params=["additive", None], ids=["additive", "unset"])
def headered(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Headered]:
    mode: Final = request.param
    directory: Final = tmp_path_factory.mktemp(f"headered-{mode}")
    sent: Final[list[tuple[str, ...]]] = []

    def respond(asked: Request) -> Reply:
        if asked.method == "POST":
            sent.append(tuple(str(tool.get("name")) for tool in json.loads(asked.body).get("tools", ())))
        return _scripted_model(asked)

    with ExitStack() as stack:
        shared: Final = stack.enter_context(gateway_from_environment())
        wire: Final = stack.enter_context(wire_server(respond))
        peers: Final = {name: stack.enter_context(scripted_peer(echo_tool("echo"))) for name in _EVERY_SERVER}
        proxy: Final = stack.enter_context(
            owned_proxy(shared, directory, {}, config=_header_config(directory, mode), workers=2)
        )
        scenario: Final = stack.enter_context(proxy.scenario())
        servers: Final = {name: (_server(scenario, peer), peer) for name, peer in peers.items()}

        def grant(holder: str) -> dict[str, list[str]]:
            return {"mcp_servers": [servers[name][0].identity for name in _GRANTS[holder]]}

        team_id: Final = scenario.team(object_permission=grant("team"))
        users: Final = {
            name: scenario.user(user_role="internal_user", object_permission=grant(name)) for name in ("owner", "other")
        }
        for user_id in users.values():
            scenario.gateway.post("/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": user_id}})
        model: Final = scenario.model(model="openai/responses/gpt-4o-mini", api_base=wire.url + "/v1")
        yield _Headered(
            proxy,
            scenario,
            model,
            sent,
            servers,
            team_id,
            {**users, "unknown": "unknown-" + uuid.uuid4().hex},
        )


def _respond_with(world: _Headered, key: str, named: str, tool: str) -> None:
    world.proxy.client.post(
        "/v1/responses",
        headers={"Authorization": f"Bearer {key}", **world.headers(named)},
        json={
            "model": world.model,
            "input": tool,
            "tools": [
                {"type": "mcp", "server_url": "litellm_proxy", "server_label": "litellm", "require_approval": "never"}
            ],
        },
        timeout=90,
    )


def _listed(world: _Headered, key: str, named: str, entry: str) -> frozenset[str]:
    if entry == "responses":
        del world.sent_to_model[:]
        _respond_with(world, key, named, "nothing")
        seen: Final = " ".join(world.sent_to_model[0]) if world.sent_to_model else ""
    else:
        outcome: Final = McpCaller(
            world.proxy, key, "mcp" if entry == "mcp" else "rest", headers=world.headers(named)
        ).list_tools()
        seen = outcome.raw if outcome.ok else ""
    return frozenset(name for name, (server, _) in world.servers.items() if server.alias in seen)


def _called(world: _Headered, key: str, named: str, entry: str) -> frozenset[str]:
    """The servers whose MCP peer received the call."""
    reached: Final[list[str]] = []
    for name, (server, peer) in world.servers.items():
        tool: Final = f"{server.alias}-echo"
        peer.drain()
        if entry == "responses":
            _respond_with(world, key, named, tool)
        elif entry == "mcp":
            McpCaller(world.proxy, key, "mcp", headers=world.headers(named)).call(tool, {"n": 1})
        else:
            McpCaller(world.proxy, key, "rest", headers=world.headers(named)).call(tool, {"n": 1}, server.identity)
        if tool_calls(peer.drain()):
            reached.append(name)
    return frozenset(reached)


Table: TypeAlias = Mapping[str, tuple[frozenset[str], frozenset[str]]]
_OWNERS: Final = frozenset({"team_owner", "team_other", "owner_only"})


_TEAM_AND_OWNER: Final = (frozenset({"team_owner"}), frozenset({"team_owner"}))
_UNMAPPED: Final = MappingProxyType({entry: _TEAM_AND_OWNER for entry in _ENTRIES})
# As on main: only /v1/responses applies the header before it resolves access.
_RESTRICTIVE: Final[Mapping[str, Table]] = MappingProxyType(
    {
        "absent": _UNMAPPED,
        "owner": _UNMAPPED,
        "other": {**_UNMAPPED, "responses": (frozenset({"team_other"}), frozenset({"team_other"}))},
        "unknown": {
            **_UNMAPPED,
            "responses": (frozenset({"team_owner", "team_other"}), frozenset({"team_owner", "team_other"})),
        },
    }
)


def _expected(mode: str | None, named: str) -> Table:
    if mode == "additive":
        return {entry: (_OWNERS, _OWNERS) for entry in _ENTRIES}
    return _RESTRICTIVE[named]


@pytest.mark.parametrize("named", ["absent", "owner", "other", "unknown"])
def test_whose_grants_a_request_that_names_a_user_lists_and_calls(
    headered: _Headered, request: pytest.FixtureRequest, named: str
) -> None:
    mode: Final = request.node.callspec.params["headered"]
    key: Final = headered.key()

    observed: Final = {
        entry: (_listed(headered, key, named, entry), _called(headered, key, named, entry)) for entry in _ENTRIES
    }

    assert observed == _expected(mode, named)


@pytest.mark.parametrize("headered", ["additive"], indirect=True)
@pytest.mark.parametrize("named", ["other", "unknown"])
def test_spend_is_logged_to_the_user_the_header_names(headered: _Headered, named: str) -> None:
    key: Final = headered.key()
    server, peer = headered.servers["team_owner"]
    tool: Final = f"{server.alias}-echo"
    peer.drain()

    assert McpCaller(headered.proxy, key, "mcp", headers=headered.headers(named)).call(tool, {"n": 1}).ok
    assert McpCaller(headered.proxy, key, "rest", headers=headered.headers(named)).call(
        tool, {"n": 1}, server.identity
    ).ok
    _respond_with(headered, key, named, tool)

    assert len(tool_calls(peer.drain())) == 3
    logged: Final = eventually(
        lambda: headered.proxy.rows(
            'SELECT "user" FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type=%s ORDER BY "startTime"',
            (sha256(key.encode()).hexdigest(), "call_mcp_tool"),
        ),
        lambda rows: len(rows) == 3,
        seconds=60,
    )
    # As on main: /mcp tools/call bills the key's owner, the other two routes the named user.
    assert [row["user"] for row in logged] == [headered.users["owner"], *[headered.users[named]] * 2]
