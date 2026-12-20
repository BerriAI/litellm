import os
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import product
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from integration._support.client import Gateway, Scenario, string_value
from integration._support.mcp import JsonRpc, McpCaller, ScriptedTool, register_mcp, scripted_peer, text_result
from integration._support.mcp_grants import create_agent, delete_end_user
from pydantic import JsonValue, TypeAdapter

from litellm.proxy.mcp_server.auth.access_rule import (
    KeyToolSources,
    ServerGrants,
    ToolGrants,
    Tools,
    ToolSources,
    key_tools,
    level_tools,
    reachable_servers,
    reachable_tools,
)

Level: TypeAlias = Literal["team", "key", "user", "end_user", "agent", "access_group", "org"]
Pair: TypeAlias = tuple[str, str]
Answers: TypeAlias = Mapping[Pair, frozenset[bool]]

LEVELS: Final[tuple[Level, ...]] = get_args(Level)
SERVERS: Final = ("a", "b", "c")
TOOLS: Final = ("add", "multiply")
PAIRS: Final = tuple(product(SERVERS, TOOLS))
_NONCE: Final = TypeAdapter(Mapping[str, str])
# BUG: /end_user/update answers 500 when a permission list is left out.
_LISTS_AN_END_USER_UPDATE_NEEDS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        name: []
        for name in (
            "agent_access_groups",
            "agents",
            "apps",
            "blocked_tools",
            "mcp_access_groups",
            "mcp_toolsets",
            "models",
            "search_tools",
            "skills",
            "vector_stores",
        )
    }
)


@dataclass(frozen=True, slots=True)
class Setting:
    """One level's MCP lists as an admin writes them. No servers and no tools is a cleared level."""

    servers: frozenset[str] = frozenset()
    tools: Mapping[str, frozenset[str]] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def named(self) -> frozenset[str]:
        return self.servers.union(self.tools)

    def __str__(self) -> str:
        tools: Final = (f"{server} only {sorted(allowed)}" for server, allowed in sorted(self.tools.items()))
        return "; ".join((f"servers {sorted(self.servers)}", *tools))


def _servers(mix: Mapping[Level, Setting]) -> frozenset[str]:
    servers, _ = reachable_servers(
        ServerGrants(
            key=mix["key"].named,
            team=mix["team"].named,
            groups=mix["access_group"].servers,
            end_user=mix["end_user"].named,
            agent=mix["agent"].named,
            user=mix["user"].named,
            org=mix["org"].named,
        )
    )
    return servers


def _tools(mix: Mapping[Level, Setting], server: str) -> Tools:
    def limit(level: Level) -> Tools:
        return level_tools(ToolSources(direct=mix[level].tools.get(server)))

    group: Final = mix["access_group"]
    group_tools: Final = group.tools.get(server) if server in group.servers else None
    return reachable_tools(
        ToolGrants(
            key=key_tools(
                KeyToolSources(
                    direct=mix["key"].tools.get(server),
                    owned_groups=group_tools,
                    attached_groups=group_tools,
                    holds_server=server in mix["key"].servers | group.servers,
                )
            ),
            team=limit("team"),
            end_user=limit("end_user"),
            user=limit("user"),
            agent=limit("agent"),
            org=limit("org"),
        )
    )


def answers(values: Mapping[Level, tuple[Setting, ...]]) -> Answers:
    """Per (server, tool), every answer some mix of ``values`` gives. A request reads a level's servers and its tools
    in two steps, so the two lists may come from different mixes."""
    mixes: Final = tuple(dict(zip(values, mix, strict=True)) for mix in product(*values.values()))
    served: Final = tuple(_servers(mix) for mix in mixes)

    def either(server: str, tool: str) -> frozenset[bool]:
        limits: Final = tuple(_tools(mix, server) for mix in mixes)
        reached: Final = {server in servers for servers in served}
        allowed: Final = {limit is None or tool in limit for limit in limits}
        return frozenset(one and other for one, other in product(reached, allowed))

    return MappingProxyType({pair: either(*pair) for pair in PAIRS})


def notices(mix: Mapping[Level, Setting], level: Level, part: Literal["servers", "tools"]) -> bool:
    """Whether some answer for ``mix`` would change if the gateway ignored the servers, or the tools, of one level."""
    served: Final = _servers({**mix, level: Setting()} if part == "servers" else mix)
    limits: Final = {**mix, level: Setting(mix[level].named)} if part == "tools" else mix

    def allowed(server: str, tool: str) -> bool:
        limit: Final = _tools(limits, server)
        return server in served and (limit is None or tool in limit)

    right: Final = answers({name: (setting,) for name, setting in mix.items()})
    return any(right[pair] != {allowed(*pair)} for pair in PAIRS)


def _tool_lists(setting: Setting) -> dict[str, JsonValue]:  # mutable-ok: a JsonValue object is a dict
    return {server: sorted(tools) for server, tools in setting.tools.items()}


@dataclass(frozen=True, slots=True)
class _Address:
    """Where the admin API updates one level."""

    method: str
    path: str
    identity: Mapping[str, JsonValue] = field(default_factory=dict)


class GrantWorld:
    """One caller: a key in a team, owned by a user and holding an access group. It is tied to an agent, names an end
    user or sits in an organization when the world starts with that level.

    Every admin write goes through ``change``, so the world always knows which answers the gateway may give. Those come
    from the gateway's own ``access_rule``: the unit facts prove the rule, and this proves the gateway applies it."""

    def __init__(
        self,
        initial: Mapping[Level, Setting],
        addresses: Mapping[Level, _Address],
        server_ids: Mapping[str, str],
        aliases: Mapping[str, str],
        arrivals: Mapping[str, Pair],
        caller: Callable[[Gateway], McpCaller],
    ) -> None:
        self._addresses = addresses
        self._server_ids = server_ids
        self._aliases = aliases
        self._arrivals = arrivals
        self._caller = caller
        self._lock = threading.Lock()
        self._values: Mapping[Level, tuple[Setting, ...]] = {level: (setting,) for level, setting in initial.items()}
        self._history: tuple[Answers, ...] = (answers(self._values),)
        self._trail: tuple[str, ...] = tuple(f"start {level}: {setting}" for level, setting in initial.items())

    def change(self, level: Level, setting: Setting, through: Gateway) -> None:
        with self._lock:
            self._values = {**self._values, level: (*self._values[level], setting)}
            self._history = (*self._history, answers(self._values))
            self._trail = (*self._trail, f"{through.client.base_url} {level}: {setting}")
        address: Final = self._addresses[level]
        stored: Final = _stored_as(setting, self._server_ids)
        response: Final = through.request(
            address.method, address.path, {**address.identity, **_grant_fields(level, stored)}
        )
        assert response.status_code == 200, f"{level}: {response.status_code} {response.text}"

    def history(self) -> tuple[Answers, ...]:
        """The answers the gateway may give, once per ``change`` and ``settle``. A slow request can see any of those
        that held while it ran."""
        return self._history

    def final(self) -> Mapping[Pair, bool]:
        with self._lock:
            settled: Final = answers({level: values[-1:] for level, values in self._values.items()})
        return {pair: True in answer for pair, answer in settled.items()}

    def settle(self) -> None:
        with self._lock:
            self._values = {level: values[-1:] for level, values in self._values.items()}
            self._history = (*self._history, answers(self._values))

    def listed(self, replica: Gateway) -> Mapping[Pair, bool]:
        listing: Final = self._caller(replica).list_tools()
        assert listing.ok, listing
        return {(server, tool): f"{self._aliases[server]}-{tool}" in listing.tools for server, tool in PAIRS}

    def called(self, replica: Gateway, pair: Pair) -> bool:
        server, tool = pair
        nonce: Final = uuid.uuid4().hex
        outcome: Final = self._caller(replica).call(f"{self._aliases[server]}-{tool}", {"nonce": nonce})
        arrived: Final = self._arrivals.get(nonce)
        assert (arrived, outcome.text if outcome.ok else None) == ((pair, nonce) if outcome.ok else (None, None)), (
            f"calling {tool} on {server} answered {outcome} and reached {arrived}"
        )
        assert outcome.ok or "not allowed" in (outcome.error or ""), f"not a refusal: {outcome}"
        return outcome.ok

    def __str__(self) -> str:
        expected: Final = f"once settled, only these are allowed: {[pair for pair, ok in self.final().items() if ok]}"
        with self._lock:
            values: Final = tuple(
                f"{level}: {' or '.join(str(setting) for setting in settings)}"
                for level, settings in self._values.items()
            )
            return "\n  ".join(("changes so far", *self._trail, "values that may be live", *values, expected))


def _stored_as(setting: Setting, server_ids: Mapping[str, str]) -> Setting:
    return Setting(
        frozenset(server_ids[server] for server in setting.servers),
        {server_ids[server]: tools for server, tools in setting.tools.items()},
    )


def _grant_fields(level: Level, stored: Setting) -> Mapping[str, JsonValue]:
    if level == "access_group":
        return {"access_mcp_server_ids": sorted(stored.servers), "mcp_tool_permissions": _tool_lists(stored)}
    required: Final = _LISTS_AN_END_USER_UPDATE_NEEDS if level == "end_user" else {}
    return {
        "object_permission": {
            **required,
            "mcp_servers": sorted(stored.servers),
            "mcp_tool_permissions": _tool_lists(stored),
        }
    }


def _recording_tool(
    server: str,
    tool: str,
    arrivals: MutableMapping[str, Pair],  # mutable-ok: the upstream thread records into it
) -> ScriptedTool:
    def respond(params: JsonRpc) -> JsonRpc:
        nonce: Final = _NONCE.validate_python(params["arguments"])["nonce"]
        arrivals[nonce] = (server, tool)
        return text_result(nonce)

    return ScriptedTool(tool, respond)


def _delete_access_group(gateway: Gateway, identity: str) -> None:
    response: Final = gateway.request("DELETE", f"/v1/access_group/{identity}")
    assert response.status_code == 204, response.text


def _licensed_org(scenario: Scenario, grant: Mapping[str, JsonValue]) -> str:
    assert os.environ.get("LITELLM_LICENSE"), (
        "organizations are enterprise-only: this case needs LITELLM_LICENSE (CI forwards it); without it "
        "/organization/new answers 403 and the failure reads as a regression instead of a missing license"
    )
    return scenario.organization(**grant)


@contextmanager
def grant_world(gateway: Gateway, start: Mapping[Level, Setting]) -> Iterator[GrantWorld]:
    initial: Final[Mapping[Level, Setting]] = {level: start.get(level, Setting()) for level in LEVELS}
    arrivals: Final[MutableMapping[str, Pair]] = {}  # mutable-ok: the upstream threads record into it
    with ExitStack() as peers, gateway.scenario() as scenario:
        aliases: Final = {server: f"world{server}{uuid.uuid4().hex[:8]}" for server in SERVERS}
        server_ids: Final = {
            server: register_mcp(
                scenario,
                peers.enter_context(scripted_peer(*(_recording_tool(server, tool, arrivals) for tool in TOOLS))),
                alias,
            )
            for server, alias in aliases.items()
        }
        grants: Final = {
            level: _grant_fields(level, _stored_as(setting, server_ids)) for level, setting in initial.items()
        }
        marker: Final = f"integration-{uuid.uuid4().hex}"

        org: Final = {"organization_id": _licensed_org(scenario, grants["org"])} if "org" in start else {}
        team: Final = scenario.team(**org, **grants["team"])
        user: Final = scenario.user(**grants["user"])
        if "end_user" in start:
            gateway.post("/end_user/new", {"user_id": marker, **grants["end_user"]})
            scenario.cleanups.callback(delete_end_user, gateway, marker)
        headers: Final = {"x-litellm-end-user-id": marker} if "end_user" in start else {}
        agent: Final = {"agent_id": create_agent(scenario, marker, **grants["agent"])} if "agent" in start else {}
        created: Final = gateway.request(
            "POST", "/v1/access_group", {"access_group_name": marker, **grants["access_group"]}
        )
        assert created.status_code == 201, created.text
        group: Final = string_value(created.json()["access_group_id"])
        scenario.cleanups.callback(_delete_access_group, gateway, group)
        key: Final = scenario.key(team_id=team, user_id=user, **agent, access_group_ids=[group], **grants["key"])
        yield GrantWorld(
            initial,
            {
                "key": _Address("POST", "/key/update", {"key": key}),
                "team": _Address("POST", "/team/update", {"team_id": team}),
                "user": _Address("POST", "/user/update", {"user_id": user}),
                "end_user": _Address("POST", "/end_user/update", {"user_id": marker}),
                "agent": _Address("PATCH", f"/v1/agents/{agent.get('agent_id')}"),
                "access_group": _Address("PUT", f"/v1/access_group/{group}"),
                "org": _Address("PATCH", "/organization/update", org),
            },
            server_ids,
            aliases,
            arrivals,
            lambda replica: McpCaller(replica, key, "mcp", headers=headers),
        )
