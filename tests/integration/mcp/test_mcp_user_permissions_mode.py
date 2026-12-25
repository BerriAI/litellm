import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml
from integration._support.client import Gateway, Scenario
from integration._support.mcp import McpCaller, McpPeer, echo_tool, register_mcp, scripted_peer
from integration._support.mcp_grants import create_toolset
from integration._support.process import owned_proxy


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
