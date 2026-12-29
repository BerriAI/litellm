"""mcp_user_permissions_mode: how a user's own MCP grants combine with their team's."""

import asyncio
import itertools
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Final, TypeAlias
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from mcp.types import ListToolsRequest
from starlette.requests import Request

import litellm
from litellm.caching.dual_cache import DualCache, LimitedSizeOrderedDict
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.models.access_group import LiteLLM_AccessGroupTable
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_caller import agent_caller_from_headers
from litellm.proxy.auth import auth_checks
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server import catalog, rest_endpoints
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import CatalogEntitlements, MCPRequestHandler
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.mcp_server.operations import prepare_context
from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry
from litellm.proxy.mcp_server.ui_session_utils import acting_user_auth, can_access_mcp_server, granted_toolset_ids
from litellm.types.agents import AgentResponse
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.mcp_server.tool_registry import MCPTool
from tests.unit.proxy.rust_auth_stores import RustAuthStores

ALL: Final = frozenset({"t1", "t2", "t3"})
SERVERS: Final = ("a", "b", "c", "x")
CEILING: Final = frozenset({"a", "x"})

Grants: TypeAlias = Mapping[str, frozenset[str] | None]
Reach: TypeAlias = frozenset[tuple[str, str]]


def _permission(permission_id: str, **grants: object) -> LiteLLM_ObjectPermissionTable:
    return LiteLLM_ObjectPermissionTable.model_validate({"object_permission_id": permission_id, **grants})


USER_GRANTS: Final[Mapping[str, Mapping[str, object] | None]] = {
    "nogrant": None,
    "servers": {"mcp_servers": ["x", "a"]},
    "toolset": {"mcp_toolsets": ["toolset-x"]},
    "group": {"mcp_access_groups": ["research"]},
    "emptygroup": {"mcp_access_groups": ["nobody"]},
    "gonetoolset": {"mcp_toolsets": ["deleted"]},
    "tools": {"mcp_tool_permissions": {"a": ["t2"], "x": ["t1"]}},
    "bound": {"mcp_servers": ["c"]},
    "optout": {"mcp_servers": ["no-mcp-servers"]},
    "unreadable": {},
}
# What each grant resolves to: None means denied outright.
RESOLVED: Final[Mapping[str, Grants | None]] = {
    "servers": {"x": None, "a": None},
    "toolset": {"x": frozenset({"t1"})},
    "group": {"x": None},
    "emptygroup": {},
    "gonetoolset": {},
    "tools": {"a": frozenset({"t2"}), "x": frozenset({"t1"})},
    "bound": {"c": None},
    "optout": None,
    "unreadable": None,
}
TEAMS: Final[Mapping[str, Mapping[str, object]]] = {
    "servers": {"mcp_servers": ["a", "b"]},
    "tools": {"mcp_servers": ["b"], "mcp_tool_permissions": {"a": ["t1"]}},
    "empty": {},
}
TEAM_GRANTS: Final[Mapping[str, Grants | None]] = {
    "none": None,
    "servers": {"a": None, "b": None},
    "tools": {"a": frozenset({"t1"}), "b": None},
    "empty": None,
    "unreadable": None,
}
KEYS: Final[Mapping[str, Mapping[str, object] | None]] = {
    "none": None,
    "servers": {"mcp_servers": ["a"]},
    "tools": {"mcp_tool_permissions": {"a": ["t2"]}},
    "optout": {"mcp_servers": ["no-mcp-servers"]},
    "group": None,
}
KEY_SERVERS: Final[Mapping[str, Grants]] = {
    "none": {},
    "servers": {"a": None},
    "tools": {"a": frozenset({"t2"})},
    "optout": {},
    "group": {},
}


@dataclass(frozen=True)
class World:
    stores: RustAuthStores
    monkeypatch: pytest.MonkeyPatch

    def mode(self, mode: object, **settings: object) -> None:
        self.monkeypatch.setattr(
            proxy_server,
            "general_settings",
            {**({} if mode is None else {"mcp_user_permissions_mode": mode}), **settings},
        )
        self.fresh()

    def fresh(self) -> None:
        self.monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        self.monkeypatch.setattr(proxy_server, "mcp_state_cache", DualCache())
        self.monkeypatch.setattr(auth_checks, "last_db_access_time", LimitedSizeOrderedDict(max_size=100))
        # Module-level, so it stays bound to an earlier test's event loop.
        self.monkeypatch.setattr(auth_checks, "_END_USER_REGISTRY_LOAD_LOCK", asyncio.Lock())

    def ceilings(self) -> None:
        """The agent's, end user's and org's lists, each ``CEILING``, and the key's access group."""
        ceiling: Final = _permission("perm-agent", mcp_servers=sorted(CEILING))
        self.stores.object_permission.seed("perm-agent", ceiling)
        self.permission("perm-org", mcp_servers=sorted(CEILING))
        self.stores.organization.rows["org"] = {
            "organization_id": "org",
            "organization_alias": "org",
            "budget_id": "budget",
            "object_permission_id": "perm-org",
            "models": [],
            "created_by": "admin",
            "updated_by": "admin",
        }
        self.stores.end_user.rows["customer"] = {
            "user_id": "customer",
            "blocked": False,
            "object_permission_id": "perm-agent",
            "object_permission": ceiling.model_dump(),
        }
        self.stores.access_group.seed(
            "key-group",
            LiteLLM_AccessGroupTable(
                access_group_id="key-group",
                access_group_name="key-group",
                access_mcp_server_ids=["c"],
                mcp_tool_permissions={"c": ["t1"]},
            ),
        )

    def permission(self, permission_id: str, **grants: object) -> None:
        self.stores.object_permission.seed(permission_id, _permission(permission_id, **grants))

    def team_row(self, **grants: object) -> None:
        self.permission("perm-team", **grants)
        self.stores.team.rows["team"] = {"team_id": "team", "object_permission_id": "perm-team"}

    def raw_team(self, team_id: str, **row: object) -> None:
        self.stores.team.rows[team_id] = {"team_id": team_id, **row}

    def block_team(self, team_id: str) -> None:
        self.stores.team.rows[team_id] = {**self.stores.team.rows[team_id], "blocked": True}

    def fail_first_user_read(self) -> None:
        self.stores.user.rows = _FirstReadFails(dict(self.stores.user.rows))

    def user(self, user_id: str, grant: str, teams: Sequence[str] = ()) -> None:
        permission: Final = USER_GRANTS[grant]
        permission_id: Final = None if permission is None else f"perm-{user_id}"
        self.stores.user.rows[user_id] = {
            "user_id": user_id,
            "object_permission_id": permission_id,
            "teams": list(teams),
        }
        if permission_id is not None:
            row: Final = RuntimeError("down") if grant == "unreadable" else _permission(permission_id, **permission)
            self.stores.object_permission.seed(permission_id, row)

    def team(self, team_id: str, kind: str) -> None:
        if kind == "unreadable":
            self.stores.team.rows[team_id] = RuntimeError("down")
            return
        permission_id: Final = f"perm-{team_id}"
        self.stores.object_permission.seed(permission_id, _permission(permission_id, **TEAMS[kind]))
        self.stores.team.rows[team_id] = {"team_id": team_id, "object_permission_id": permission_id}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores) -> World:
    toolsets: Final = {
        "toolset-x": [{"server_id": "x", "tool_name": "t1"}],
        "toolset-team": [{"server_id": "a", "tool_name": "t1"}],
    }

    async def find_toolsets(*, where: Mapping[str, Mapping[str, Sequence[str]]]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(model_dump=lambda i=i: {"toolset_id": i, "toolset_name": i, "tools": toolsets[i]})
            for i in where["toolset_id"]["in"]
            if i in toolsets
        ]

    prisma: Final = MagicMock()
    for client in (prisma.db, prisma.writer_db):
        client.litellm_mcptoolsettable.find_many = AsyncMock(side_effect=find_toolsets)
        client.litellm_mcpservertable.find_many = AsyncMock(return_value=[])
        client.litellm_config.find_unique = AsyncMock(return_value=None)
        client.litellm_agentstable.find_unique = AsyncMock(
            return_value=SimpleNamespace(object_permission_id="perm-agent")
        )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    for server_id in SERVERS:
        server: Final = MCPServer(
            server_id=server_id,
            name=server_id,
            server_name=server_id,
            url=f"https://{server_id}.example.com",
            transport=MCPTransport.http,
            access_groups=["research"] if server_id == "x" else None,
        )
        monkeypatch.setitem(global_mcp_server_manager.registry, server_id, server)
        monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, server_id, server)
    built: Final = World(stores=rust_auth_stores, monkeypatch=monkeypatch)
    built.ceilings()
    built.mode("additive")
    return built


def _add_open_server(world: World) -> None:
    server: Final = MCPServer(
        server_id="open", name="open", url="https://open.example.com", transport=MCPTransport.http, allow_all_keys=True
    )
    world.monkeypatch.setitem(global_mcp_server_manager.registry, "open", server)


def _key(kind: str = "none", **fields: object) -> UserAPIKeyAuth:
    permission: Final = KEYS[kind]
    return UserAPIKeyAuth(
        **{
            "api_key": "hashed-key",
            "user_id": "alice",
            "object_permission": None if permission is None else _permission("perm-key", **permission),
            "object_permission_id": None if permission is None else "perm-key",
            "access_group_ids": ["key-group"] if kind == "group" else None,
            **fields,
        }
    )


async def _servers(auth: UserAPIKeyAuth) -> set[str]:
    return set(await MCPRequestHandler.get_allowed_mcp_servers(auth))


async def _listed(auth: UserAPIKeyAuth) -> set[str]:
    """What the listing shows of the test's servers, open ones included."""
    return {*SERVERS, "open"} & set(await global_mcp_server_manager.get_allowed_mcp_servers(auth))


async def _tools(server_id: str, auth: UserAPIKeyAuth) -> frozenset[str]:
    allowed: Final = await MCPRequestHandler.get_allowed_tools_for_server(server_id, auth)
    return ALL if allowed is None else ALL & frozenset(allowed)


async def _reach(auth: UserAPIKeyAuth) -> Reach:
    pairs: Final[set[tuple[str, str]]] = set()
    for server in await _servers(auth):
        pairs.update(itertools.product((server,), await _tools(server, auth)))
    return frozenset(pairs)


def _model(
    level: Grants | None,
    key: str,
    *,
    require: bool,
    ceiling: str,
    user_cap: Grants | None = None,
    group_servers: bool = True,
) -> Reach:
    """The rule for one key and one grant level (the team, or the user in its place). None restricts nothing."""
    if key == "optout":
        return frozenset()
    own: Final = KEY_SERVERS[key]
    base: Final = (
        frozenset(own)
        if level is None
        else (frozenset() if require else frozenset(level))
        if not own
        else frozenset(own) & frozenset(level)
    )
    extras: Final = frozenset({"c"} if key == "group" and group_servers else ())
    limit: Final = CEILING if ceiling in ("end_user", "agent") else frozenset(SERVERS)
    capped: Final = (base | extras) & limit & frozenset(SERVERS if user_cap is None else user_cap)
    restricted: Final = bool(
        own or level is not None or extras or ceiling in ("end_user", "agent") or user_cap is not None
    )
    servers: Final = capped if ceiling != "org" else capped & CEILING if restricted else CEILING

    def tools(server: str) -> frozenset[str]:
        bound: Final = frozenset({"t1"}) if key == "group" and server == "c" else ALL
        return (
            ALL
            & ((level or {}).get(server) or ALL)
            & (own.get(server) or ALL)
            & ((user_cap or {}).get(server) or ALL)
            & bound
        )

    return frozenset(itertools.chain.from_iterable(itertools.product((s,), tools(s)) for s in servers))


@dataclass(frozen=True)
class Scenario:
    team: str
    key: str
    require: bool
    ceiling: str
    personal: bool = False

    def teams(self) -> tuple[str, ...]:
        return () if self.team == "none" else (f"team-{self.team}",)

    def auth(self) -> UserAPIKeyAuth:
        return _key(
            self.key,
            team_id=None if self.team == "none" or self.personal else f"team-{self.team}",
            end_user_id="customer" if self.ceiling == "end_user" else None,
            agent_id="bot" if self.ceiling == "agent" else None,
            org_id="org" if self.ceiling == "org" else None,
        )

    def without_user(self) -> Reach:
        if self.team == "unreadable" or (self.personal and self.team == "none"):
            return frozenset()
        return _model(TEAM_GRANTS[self.team], self.key, require=self.require, ceiling=self.ceiling)


SCENARIOS: Final = tuple(
    Scenario(*parts)
    for parts in itertools.product(TEAM_GRANTS, KEYS, (False, True), ("", "end_user", "agent", "org"), (False, True))
)


async def _every_scenario(world: World, grant: str) -> list[tuple[Scenario, Reach, Reach]]:
    """``(scenario, reach with no user grant, reach with ``grant``)`` under additive."""
    for team in TEAMS:
        world.team(f"team-{team}", team)
    world.team("team-unreadable", "unreadable")

    async def reach(scenario: Scenario, user_grant: str) -> Reach:
        world.user("alice", user_grant, teams=scenario.teams())
        world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", scenario.personal)
        world.mode("additive", require_key_mcp_access_defined=scenario.require)
        return await _reach(scenario.auth())

    return [(s, await reach(s, "nogrant"), await reach(s, grant)) for s in SCENARIOS]


@pytest.mark.parametrize("mode", [None, "restrictive", "addtive", True], ids=str)
async def test_other_modes_keep_the_ceiling(world: World, mode: object) -> None:
    for team in TEAMS:
        world.team(f"team-{team}", team)
    for grant, team, key in itertools.product(USER_GRANTS, TEAMS, KEYS):
        world.user("alice", grant)
        world.mode(mode)
        resolved: Final = RESOLVED.get(grant)
        level: Final = TEAM_GRANTS[team]
        # A deleted toolset already denies every tool on main, so it reaches nothing there.
        expected: Final = (
            _model(level, key, require=False, ceiling="")
            if grant == "nogrant"
            else frozenset()
            if grant in ("optout", "unreadable", "emptygroup", "gonetoolset")
            else _model(level, key, require=False, ceiling="", user_cap=resolved)
        )
        assert await _reach(_key(key, team_id=f"team-{team}")) == expected, (grant, team, key)


@pytest.mark.parametrize("user_servers", [["x"], ["a"]], ids=["another-server", "a-team-server"])
async def test_additive_servers(world: World, user_servers: list[str]) -> None:
    world.team("team", "servers")
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=user_servers)

    assert await _servers(_key(team_id="team")) == {"a", "b", *user_servers}


@pytest.mark.parametrize(
    ("team_tools", "user_tools", "server", "expected"),
    [
        pytest.param({"a": ["t1"]}, {"a": ["t2"]}, "a", {"t1", "t2"}, id="both-lists-union"),
        pytest.param({}, {"a": ["t2"]}, "a", ALL, id="team-all-wins"),
        pytest.param({"a": ["t1"]}, {}, "a", ALL, id="user-all-wins"),
        pytest.param({"a": ["t1"]}, {"x": ["t3"]}, "x", {"t3"}, id="only-the-user-grants-it"),
    ],
)
async def test_additive_tools(
    world: World,
    team_tools: Mapping[str, list[str]],
    user_tools: Mapping[str, list[str]],
    server: str,
    expected: frozenset[str],
) -> None:
    world.team_row(mcp_servers=["a", "b"], mcp_tool_permissions=team_tools)
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=[] if user_tools else ["a"], mcp_tool_permissions=user_tools)
    auth: Final = _key(team_id="team")

    assert server in await _servers(auth)
    assert await _tools(server, auth) == expected


@pytest.mark.parametrize("grant", [g for g in USER_GRANTS if g not in ("nogrant", "optout", "unreadable")])
async def test_a_grant_never_takes_access_away(world: World, grant: str) -> None:
    for scenario, before, after in await _every_scenario(world, grant):
        assert after >= before, (scenario, sorted(before - after))


@pytest.mark.parametrize("grant", [g for g in USER_GRANTS if g not in ("nogrant", "optout", "unreadable")])
async def test_nothing_is_reached_that_nobody_granted(world: World, grant: str) -> None:
    resolved: Final = RESOLVED[grant]
    for scenario, before, after in await _every_scenario(world, grant):
        granted: Final = _model(
            resolved, scenario.key, require=scenario.require, ceiling=scenario.ceiling, group_servers=False
        )
        assert before == scenario.without_user(), (scenario, sorted(before ^ scenario.without_user()))
        if scenario.team == "unreadable" and not scenario.personal:
            # Ceilings that have to read the team deny the user's source too, so this is a bound.
            assert after <= granted, (scenario, sorted(after - granted))
        else:
            assert after == before | granted, (scenario, sorted(after ^ (before | granted)))


@pytest.mark.parametrize("mode", [None, "additive"], ids=str)
@pytest.mark.parametrize("grant", ["optout", "unreadable"])
async def test_opt_out_and_unreadable_grants_deny(world: World, grant: str, mode: str | None) -> None:
    _add_open_server(world)
    world.team("team", "servers")
    world.user("alice", grant, teams=["team"])
    world.mode(mode)
    open_tools: Final = ALL if grant == "optout" else set()
    team_key: Final = _key(team_id="team")

    assert await _listed(team_key) == {"open"}
    assert await _tools("open", team_key) == open_tools
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    assert await _listed(_key()) == {"open"}
    assert await _tools("open", _key()) == open_tools


@pytest.mark.parametrize("mode", [None, "additive"], ids=str)
async def test_an_opted_out_user_tool_list_still_narrows_an_open_server(world: World, mode: str | None) -> None:
    _add_open_server(world)
    _agent_allows(world, ("open",))
    world.team("team", "empty")
    world.user("alice", "optout")
    world.permission("perm-alice", mcp_servers=["no-mcp-servers"], mcp_tool_permissions={"open": ["t1"]})
    world.mode(mode)
    agent: Final = _agent_key("team", object_permission=None, object_permission_id=None)

    assert await _tools("open", _key()) == {"t1"}
    assert await _tools("open", agent) == {"t1"}


@pytest.mark.parametrize("mode", [None, "additive"], ids=str)
async def test_an_unreadable_owner_row_keeps_open_servers(world: World, mode: str | None) -> None:
    _add_open_server(world)
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    world.team("team", "servers")
    world.user("alice", "unreadable", teams=["team"])
    world.mode(mode)
    auth: Final = _key()
    server: Final = global_mcp_server_manager.registry["open"]

    assert await MCPRequestHandler.guardrail_auths_for_listing(auth, server) == (auth,)
    access: Final = await MCPRequestHandler.resolve_personal_key_team_servers(auth)
    assert set(await global_mcp_server_manager.get_allowed_mcp_servers(auth, access=access)) >= {"open"}


@pytest.mark.parametrize(
    ("key", "require", "expected"),
    [pytest.param("servers", False, {"a"}, id="scoped-key"), pytest.param("none", True, set(), id="require-flag")],
)
async def test_the_key_still_bounds_the_user_grant(world: World, key: str, require: bool, expected: set[str]) -> None:
    world.team("team", "servers")
    world.user("alice", "servers")
    world.mode("additive", require_key_mcp_access_defined=require)

    assert await _servers(_key(key, team_id="team")) == expected


@pytest.mark.parametrize("teams", [["team"], []], ids=["with-teams", "without-teams"])
async def test_personal_key_adds_the_owner_grant(world: World, teams: list[str]) -> None:
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    world.team("team", "servers")
    world.user("alice", "servers", teams=teams)
    auth: Final = _key()

    async def billed_team(server_id: str) -> str | None:
        billed: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            auth,
            "t1",
            scoped_server=global_mcp_server_manager.registry[server_id],
            native_tool_name="t1",
            allowed_mcp_servers=[],
        )
        return billed.team_id

    assert await _servers(auth) == ({"a", "b", "x"} if teams else {"a", "x"})
    assert await _tools("x", auth) == ALL
    assert await billed_team("x") is None
    assert await billed_team("a") == ("team" if teams else None)


@pytest.mark.parametrize("team_id", [None, UI_SESSION_TOKEN_TEAM_ID], ids=["admin-key", "admin-session"])
async def test_an_admin_keeps_the_registry(world: World, team_id: str | None) -> None:
    world.user("alice", "tools")
    auth: Final = _key(team_id=team_id, user_role=LitellmUserRoles.PROXY_ADMIN)

    assert set(SERVERS) <= set(await global_mcp_server_manager.get_allowed_mcp_servers(auth))
    assert await _tools("x", auth) == ALL


@pytest.mark.parametrize(
    ("mode", "grant", "row", "expected"),
    [
        pytest.param("additive", "nogrant", None, set(SERVERS), id="no-grant"),
        pytest.param("additive", "optout", None, set(), id="opted-out"),
        pytest.param("additive", "unreadable", None, set(), id="unreadable"),
        pytest.param("additive", "servers", {"mcp_servers": None}, set(SERVERS), id="no-server-list"),
        pytest.param("restrictive", "servers", {"mcp_servers": ["x"]}, set(), id="restrictive"),
        pytest.param("restrictive", "gonetoolset", None, set(), id="restrictive-unresolved"),
        pytest.param("restrictive", "nogrant", None, set(SERVERS), id="restrictive-no-grant"),
    ],
)
async def test_an_admin_registry_follows_the_grant(
    world: World, mode: str, grant: str, row: Mapping[str, object] | None, expected: set[str]
) -> None:
    world.user("alice", grant)
    if row is not None:
        world.permission("perm-alice", **row)
    world.mode(mode)

    allowed: Final = await global_mcp_server_manager.get_allowed_mcp_servers(
        _key(user_role=LitellmUserRoles.PROXY_ADMIN)
    )

    assert set(allowed) & set(SERVERS) == expected


def _agent_key(team_id: str | None, **fields: object) -> UserAPIKeyAuth:
    agent: Final = _key(
        **{
            "object_permission": _permission("perm-key", mcp_servers=list(SERVERS)),
            "object_permission_id": "perm-key",
            "user_id": None,
            "agent_id": "bot",
            **fields,
        }
    )
    headers: Final = {"x-litellm-user-id": "alice", "x-litellm-team-id": team_id or ""}
    return agent.model_copy(update=MappingProxyType({"agent_caller": agent_caller_from_headers(headers, agent)}))


def _agent_allows(world: World, servers: Sequence[str]) -> None:
    world.permission("perm-agent", mcp_servers=list(servers))


@pytest.mark.parametrize(
    ("team", "require", "expected", "tools_on_a", "tools_on_x"),
    [
        pytest.param("servers", False, {"a", "b", "x"}, ALL, {"t1"}, id="union"),
        pytest.param("servers", True, {"a", "b", "x"}, ALL, {"t1"}, id="union-under-require-flag"),
        pytest.param("tools", False, {"a", "b", "x"}, {"t1", "t2"}, {"t1"}, id="tool-union"),
        pytest.param("empty", False, set(SERVERS), ALL, ALL, id="team-names-no-server"),
    ],
)
async def test_agent_caller_is_capped_to_the_union(
    world: World,
    team: str,
    require: bool,
    expected: set[str],
    tools_on_a: frozenset[str],
    tools_on_x: frozenset[str],
) -> None:
    _agent_allows(world, SERVERS)
    world.team("team", team)
    world.user("alice", "tools")
    world.mode("additive", require_key_mcp_access_defined=require)
    auth: Final = _agent_key("team")

    assert await _servers(auth) == expected
    assert await _tools("a", auth) == tools_on_a
    assert await _tools("x", auth) == tools_on_x


@pytest.mark.parametrize(
    ("team_tools", "user_grant", "expected"),
    [
        pytest.param({"a": ["t1"]}, {"mcp_servers": ["a"]}, ALL, id="user-has-every-tool"),
        pytest.param({"a": ["t1"]}, {"mcp_servers": ["x"]}, {"t1"}, id="user-does-not-name-it"),
        pytest.param({"a": ["t1"]}, {"mcp_toolsets": ["deleted"]}, {"t1"}, id="user-grant-unresolved"),
    ],
)
async def test_agent_caller_tools_on_a_team_server(
    world: World,
    team_tools: Mapping[str, list[str]],
    user_grant: Mapping[str, list[str]],
    expected: frozenset[str],
) -> None:
    _agent_allows(world, SERVERS)
    world.team_row(mcp_servers=["a"], mcp_tool_permissions=team_tools)
    world.user("alice", "servers")
    world.permission("perm-alice", **user_grant)

    assert await _tools("a", _agent_key("team")) == expected


@pytest.mark.parametrize("mode", [None, "restrictive"], ids=str)
async def test_agent_caller_tools_intersect_without_the_setting(world: World, mode: str | None) -> None:
    _agent_allows(world, SERVERS)
    world.team_row(mcp_servers=["a"], mcp_tool_permissions={"a": ["t1", "t2"]})
    world.user("alice", "tools")
    world.mode(mode)

    assert await _tools("a", _agent_key("team")) == {"t2"}


@pytest.mark.parametrize("user_grant", ["tools", "servers", "gonetoolset", "emptygroup"])
@pytest.mark.parametrize("team", [None, "empty"], ids=["no-team", "team-names-no-server"])
async def test_an_agent_caller_grant_only_adds(world: World, team: str | None, user_grant: str) -> None:
    _agent_allows(world, SERVERS)
    if team is not None:
        world.team("team", team)
    world.user("alice", user_grant)

    assert await _reach(_agent_key(None if team is None else "team")) == set(itertools.product(SERVERS, ALL))


async def test_an_agent_caller_grant_does_not_narrow_an_open_server(world: World) -> None:
    _add_open_server(world)
    _agent_allows(world, ("a", "open"))
    world.team_row(mcp_servers=["a"])
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_tool_permissions={"open": ["t1"]})
    auth: Final = _agent_key(
        "team", object_permission=_permission("perm-key", mcp_servers=["a", "open"]), object_permission_id="perm-key"
    )

    assert await _tools("open", auth) == ALL


@pytest.mark.parametrize(
    ("submitter", "expected"),
    [pytest.param("owner", {"t1"}, id="agent-owners"), pytest.param("alice", ALL, id="callers-own")],
)
async def test_whose_submission_lifts_the_agent_callers_tool_list(
    world: World, submitter: str, expected: frozenset[str]
) -> None:
    _agent_allows(world, SERVERS)
    world.team_row(mcp_servers=["b"])
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_tool_permissions={"a": ["t1"]})
    _submitted({submitter: "a"})
    auth: Final = _agent_key("team", user_id="owner", object_permission=None, object_permission_id=None)

    assert await _tools("a", auth) == expected


@pytest.mark.parametrize(
    ("team", "tools"),
    [
        pytest.param("blocked", True, id="blocked-team"),
        pytest.param("missing", False, id="missing-team"),
        pytest.param("unreadable", False, id="unreadable-team"),
    ],
)
async def test_agent_caller_with_an_unusable_team(world: World, team: str, tools: bool) -> None:
    _agent_allows(world, SERVERS)
    if team == "unreadable":
        world.team("team", team)
    if team == "blocked":
        world.team("team", "empty")
        world.block_team("team")
    world.user("alice", "tools")
    auth: Final = _agent_key("team")

    assert await _servers(auth) == set(SERVERS)
    assert await _tools("a", auth) == (ALL if tools else set())


async def test_an_uncapped_agent_caller_keeps_the_org_list(world: World) -> None:
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=["b"])
    auth: Final = _agent_key(None, object_permission=None, object_permission_id=None, org_id="org", agent_id="free")
    proxy_server.prisma_client.db.litellm_agentstable.find_unique.return_value = None
    proxy_server.prisma_client.writer_db.litellm_agentstable.find_unique.return_value = None

    assert await _servers(auth) == {"a", "x"}


async def test_agent_caller_cap_ignores_the_key_flag(world: World) -> None:
    _agent_allows(world, SERVERS)
    world.team_row(mcp_servers=["a"])
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=["a"])
    world.mode("additive", require_key_mcp_access_defined=True)

    assert await _servers(_agent_key("team")) == {"a"}


async def test_open_servers_stay_open(world: World) -> None:
    _add_open_server(world)
    world.team("team", "servers")
    world.user("alice", "tools", teams=["team"])
    world.permission("perm-alice", mcp_tool_permissions={"open": ["t1"]})
    auth: Final = _key(team_id="team").model_copy(update={"via_virtual_key": True})

    for personal in (False, True):
        world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", personal)
        caller: Final = _key().model_copy(update={"via_virtual_key": True}) if personal else auth
        world.mode("additive")
        assert await _tools("open", caller) == ALL, personal
        world.mode("additive", mcp_allow_all_keys_respects_mcp_scope=True)
        assert await _tools("open", caller) == {"t1"}, personal


@pytest.mark.parametrize("grant", ["gonetoolset", "emptygroup"])
async def test_grants_that_resolve_to_nothing_leave_the_team(world: World, grant: str) -> None:
    world.team("team", "servers")
    world.user("alice", grant)
    auth: Final = _key(team_id="team")

    assert await _servers(auth) == {"a", "b"}
    assert await _tools("a", auth) == ALL


@pytest.mark.parametrize("marker", ["team", "user"])
async def test_the_marker_cannot_be_sent(world: World, marker: str) -> None:
    world.team("team", "servers")
    world.user("alice", "servers")
    fields: Final = {"api_key": "hashed-key", "user_id": "alice", "team_id": "team"}

    plain: Final = await _reach(UserAPIKeyAuth(**fields))

    assert await _reach(UserAPIKeyAuth(**fields, mcp_grant_source=marker)) == plain
    assert await _reach(UserAPIKeyAuth.model_validate({**fields, "mcp_grant_source": marker})) == plain


async def test_a_key_group_server_stays_on_the_team_source(world: World) -> None:
    world.stores.access_group.seed(
        "open-group",
        LiteLLM_AccessGroupTable(
            access_group_id="open-group", access_group_name="open-group", access_mcp_server_ids=["c"]
        ),
    )
    world.team_row(mcp_servers=["a"], mcp_tool_permissions={"c": ["t2"]})
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=["x"])
    auth: Final = _key(team_id="team", access_group_ids=["open-group"])

    assert await _servers(auth) == {"a", "c", "x"}
    assert await _tools("c", auth) == {"t2"}


async def _key_group_tools(world: World, personal: bool, extra: Mapping[str, list[str]]) -> tuple[set[str], set[str]]:
    """Tools reached on ``c``, a server from the key's access group, without and with a user grant elsewhere."""
    world.stores.access_group.seed(
        "open-group",
        LiteLLM_AccessGroupTable(
            access_group_id="open-group", access_group_name="open-group", access_mcp_server_ids=["c"]
        ),
    )
    world.team_row(mcp_servers=["a"], mcp_tool_permissions={"c": ["t2"]})
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", personal)
    auth: Final = _key(team_id=None if personal else "team", access_group_ids=["open-group"])

    async def on_c(grant: str) -> set[str]:
        world.user("alice", grant, teams=["team"])
        if grant != "nogrant":
            world.permission("perm-alice", mcp_servers=["x"], **extra)
        world.fresh()
        return {tool for server, tool in await _reach(auth) if server == "c"}

    return await on_c("nogrant"), await on_c("servers")


@pytest.mark.parametrize("personal", [False, True], ids=["team-key", "personal-key"])
@pytest.mark.parametrize(
    "extra", [{}, {"mcp_toolsets": ["deleted"]}], ids=["another-server", "another-server-and-deleted-toolset"]
)
async def test_a_key_group_server_keeps_the_team_tools(
    world: World, personal: bool, extra: Mapping[str, list[str]]
) -> None:
    without, granted = await _key_group_tools(world, personal, extra)

    assert without == {"t2"}
    assert granted <= without


@pytest.mark.parametrize("personal", [False, True], ids=["team-key", "personal-key"])
async def test_a_grant_elsewhere_leaves_the_key_group_server(world: World, personal: bool) -> None:
    without, granted = await _key_group_tools(world, personal, {})

    assert granted == without


class _FirstReadFails(dict[str, Mapping[str, object] | Exception]):
    failures = 1

    def get(self, key: str, default: object = None) -> object:
        if self.failures:
            self.failures -= 1
            raise RuntimeError("blip")
        return super().get(key, default)


async def test_a_failed_link_read_leaves_the_team(world: World) -> None:
    world.team("team", "servers")
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=["x"])
    auth: Final = _key(team_id="team")

    world.fail_first_user_read()
    assert await _servers(auth) == {"a", "b"}

    world.fresh()
    world.fail_first_user_read()
    assert await _tools("a", auth) == ALL


@pytest.mark.parametrize("tool_lists", [False, True], ids=["all-tools", "tool-lists"])
@pytest.mark.parametrize("caller", ["team-key", "personal-key", "agent-key"])
async def test_a_listing_resolves_the_sources_once(
    world: World, caplog: pytest.LogCaptureFixture, caller: str, tool_lists: bool
) -> None:
    caplog.set_level(logging.DEBUG, logger="LiteLLM")
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", caller == "personal-key")
    world.team_row(mcp_servers=["a", "b"], mcp_access_groups=["research"])
    group_reads: Final = proxy_server.prisma_client.db.litellm_mcpservertable.find_many
    other_reads: Final = (
        proxy_server.prisma_client.db.litellm_agentstable.find_unique,
        proxy_server.prisma_client.db.litellm_mcptoolsettable.find_many,
    )

    async def reads_to_list(count: int) -> tuple[int, ...]:
        names: Final = tuple(f"own-{count}-{index}" for index in range(count))
        for name in names:
            server: Final = MCPServer(
                server_id=name, name=name, url=f"https://{name}.example.com", transport=MCPTransport.http
            )
            world.monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, name, server)
            world.monkeypatch.setitem(global_mcp_server_manager.registry, name, server)
        world.user("alice", "servers", teams=["team"])
        world.permission(
            "perm-alice",
            mcp_servers=list(names),
            mcp_access_groups=["research"],
            mcp_tool_permissions={name: ["t1"] for name in names} if tool_lists else None,
        )
        _agent_allows(world, names)
        world.fresh()
        auth: Final = (
            _agent_key("team", object_permission=_permission("perm-key", mcp_servers=list(names)))
            if caller == "agent-key"
            else _key(team_id="team" if caller == "team-key" else None)
        )
        for read in (group_reads, *other_reads):
            read.reset_mock()
        caplog.clear()
        with CatalogEntitlements().bind():
            await _servers(auth)
            tools: Final = await asyncio.gather(*(_tools(server, auth) for server in names))
        assert set(tools) == {frozenset({"t1"}) if tool_lists else ALL}
        resolutions: Final = sum("Allowed MCP Servers for user api key auth" in str(r.msg) for r in caplog.records)
        return (resolutions, *(read.await_count for read in (group_reads, *other_reads)))

    assert await reads_to_list(2) == await reads_to_list(12)


_CONFIG_SERVERS_ONLY: Final = MappingProxyType({"supported_db_objects": []})  # no DB reload


def _serve_tools(world: World, *server_ids: str) -> None:
    """Servers whose tools come from the local registry, so a listing needs no upstream.
    Call after ``world.mode(..., **_CONFIG_SERVERS_ONLY)``, or the catalog reload drops them."""
    for server_id in server_ids:
        server: Final = MCPServer(
            server_id=server_id,
            name=server_id,
            server_name=server_id,
            url=f"https://{server_id}.example.com",
            spec_path=f"https://{server_id}.example.com/openapi.json",
            transport=MCPTransport.http,
        )
        world.monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, server_id, server)
        world.monkeypatch.setitem(global_mcp_server_manager.registry, server_id, server)
        for tool in ALL:
            name: Final = f"{server_id}-{tool}"
            world.monkeypatch.setitem(
                global_mcp_tool_registry.published_tools,
                name,
                MCPTool(name=name, description=tool, input_schema={"type": "object"}, handler=print),
            )


async def _rest_listing(auth: UserAPIKeyAuth) -> set[str]:
    """The test servers' ``server/tool`` as ``GET /mcp-rest/tools/list`` answers ``auth``."""
    route: Final = next(r for r in rest_endpoints.router.routes if getattr(r, "path", "").endswith("/tools/list"))
    body: Final = await route.endpoint(
        request=Request({"type": "http", "method": "GET", "path": route.path, "headers": [], "query_string": b""}),
        server_id=None,
        mcp_server_name=None,
        toolset_name=None,
        include_disabled_tools=False,
        user_api_key_dict=auth,
    )
    named: Final = ((tool.mcp_info["server_id"], tool.name.rsplit("-", 1)[-1]) for tool in body["tools"])
    return {f"{server}/{name}" for server, name in named if name in ALL}  # not the built-in server's


@pytest.mark.parametrize("mode", [None, "restrictive"])
async def test_a_failed_user_read_does_not_outlive_its_lookup_on_rest(world: World, mode: str | None) -> None:
    world.mode(mode, **_CONFIG_SERVERS_ONLY)
    _serve_tools(world, "a", "b")
    world.team_row(mcp_servers=["a", "b"])
    world.user("alice", "servers", teams=["team"])
    world.permission("perm-alice", mcp_tool_permissions={"a": ["t1"]})
    world.fail_first_user_read()
    assert await _rest_listing(_key(team_id="team")) == {"a/t1", "b/t1", "b/t2", "b/t3"}


class _CountingCache(UserApiKeyCache):
    """Counts row lookups, which every unshared resolution repeats."""

    def __init__(self) -> None:
        super().__init__()
        self.lookups: list[str] = []

    async def async_get_cache(self, key: str, *args: object, **kwargs: object) -> object:  # kwargs-ok: forwards
        self.lookups.append(key)
        return await super().async_get_cache(key, *args, **kwargs)


async def test_the_rest_listing_shares_its_reads(world: World) -> None:
    world.mode("additive", **_CONFIG_SERVERS_ONLY)
    world.team_row(mcp_servers=["a"])

    async def lookups_to_list(count: int) -> int:
        names: Final = tuple(f"own{index}" for index in range(count))
        _serve_tools(world, *names)
        world.user("alice", "servers", teams=["team"])
        world.permission("perm-alice", mcp_servers=list(names))
        world.fresh()
        cache: Final = _CountingCache()
        world.monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
        listed: Final = await _rest_listing(_key(team_id="team"))
        assert {f"{name}/t1" for name in names} <= listed
        return sum("perm-alice" in str(key) for key in cache.lookups)

    assert await lookups_to_list(2) == await lookups_to_list(12)


async def test_a_listing_keeps_each_caller_apart(world: World) -> None:
    world.team_row(mcp_servers=["a"])
    world.raw_team("other", object_permission_id=None)
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=["x"])
    world.user("bob", "servers")
    world.permission("perm-bob", mcp_servers=["c"])

    with CatalogEntitlements().bind():
        alice: Final = await _servers(_key(team_id="team"))
        bob: Final = await _servers(_key(team_id="other", user_id="bob"))

    assert alice == {"a", "x"}
    assert bob == {"c"}


@pytest.mark.parametrize(("teams", "billed"), [(["team-b", "team-a"], "team-a"), (["team-a", "team-b"], "team-a")])
async def test_personal_key_bills_the_first_team_that_allows_the_call(
    world: World, teams: list[str], billed: str
) -> None:
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    world.team("team-a", "servers")
    world.team("team-b", "servers")
    world.user("alice", "servers", teams=teams)

    charged: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        _key(),
        "t1",
        scoped_server=global_mcp_server_manager.registry["a"],
        native_tool_name="t1",
        allowed_mcp_servers=[],
    )

    assert charged.team_id == billed
    assert await MCPRequestHandler.personal_key_attributing_source(_key(), "c", "t1") is None


def _owner_as_team_member(world: World, *, spend: float, organization_id: str | None = None) -> None:
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    world.permission("perm-team", mcp_servers=["a"])
    world.raw_team(
        "team",
        object_permission_id="perm-team",
        organization_id=organization_id,
        members_with_roles=[{"user_id": "alice", "role": "user"}],
    )
    world.user("alice", "nogrant", teams=["team"])
    world.user("bob", "nogrant")
    world.stores.team_membership.rows[("alice", "team")] = {
        "user_id": "alice",
        "team_id": "team",
        "spend": spend,
        "litellm_budget_table": {"max_budget": 5.0, "rpm_limit": 7, "tpm_limit": 700},
    }
    world.fresh()


@pytest.mark.parametrize("organization_id", [None, "unreadable-org"], ids=["no-org", "unreadable-org"])
@pytest.mark.parametrize("named", [None, "bob"], ids=["no-header", "names-a-non-member"])
async def test_the_call_carries_the_owners_team_membership(
    world: World, named: str | None, organization_id: str | None
) -> None:
    _owner_as_team_member(world, spend=3.0, organization_id=organization_id)
    world.stores.organization.rows["unreadable-org"] = httpx.ConnectError("down")
    auth: Final = _key() if named is None else _named(_key(), named)

    charged: Final = await MCPRequestHandler.billing_auth_for_tool_call(
        auth,
        "t1",
        scoped_server=global_mcp_server_manager.registry["a"],
        native_tool_name="t1",
        allowed_mcp_servers=[],
    )

    assert charged.team_id == "team"
    assert charged.user_id == (named or "alice")
    assert charged.team_member is not None
    assert charged.team_member.user_id == "alice"
    assert (charged.team_member_spend, charged.team_member_rpm_limit, charged.team_member_tpm_limit) == (3.0, 7, 700)


@pytest.mark.parametrize("named", [None, "bob"], ids=["no-header", "names-a-non-member"])
@pytest.mark.parametrize(("spend", "expected"), [(3.0, {"a"}), (6.0, set())], ids=["within", "over"])
async def test_the_owners_team_member_budget_holds(
    world: World, named: str | None, spend: float, expected: set[str]
) -> None:
    _owner_as_team_member(world, spend=spend)

    assert await _servers(_key() if named is None else _named(_key(), named)) == expected


@pytest.mark.parametrize(
    ("mode", "grant", "require", "team_id", "expected"),
    [
        pytest.param("additive", "toolset", False, "team", {"toolset-x", "toolset-team"}, id="union"),
        pytest.param("additive", "toolset", False, None, {"toolset-x"}, id="no-team"),
        pytest.param("additive", "nogrant", False, "team", {"toolset-team"}, id="team-only"),
        pytest.param("additive", "nogrant", False, None, set(), id="nothing"),
        pytest.param("additive", "toolset", True, "team", set(), id="require-flag"),
        pytest.param("additive", "optout", False, "team", set(), id="opted-out"),
        pytest.param("additive", "unreadable", False, "team", set(), id="unreadable"),
        pytest.param("restrictive", "toolset", False, "team", {"toolset-team"}, id="restrictive"),
    ],
)
async def test_toolset_route_grants(
    world: World, mode: str, grant: str, require: bool, team_id: str | None, expected: set[str]
) -> None:
    world.team_row(mcp_toolsets=["toolset-team"])
    world.user("alice", grant)
    world.mode(mode, require_key_mcp_access_defined=require)

    assert await granted_toolset_ids(_key(team_id=team_id)) == expected


async def test_a_dashboard_session_resolves_toolsets_as_its_user(world: World) -> None:
    world.user("alice", "toolset")

    assert await granted_toolset_ids(_key(team_id=UI_SESSION_TOKEN_TEAM_ID)) == {"toolset-x"}


async def test_a_key_row_without_an_mcp_grant_takes_the_team_toolset(world: World) -> None:
    world.team_row(mcp_toolsets=["toolset-team"])
    world.user("alice", "toolset")
    world.permission("perm-key", vector_stores=["docs"])
    auth: Final = _key(object_permission=_permission("perm-key", vector_stores=["docs"]), team_id="team")

    assert await granted_toolset_ids(auth) == {"toolset-team", "toolset-x"}


async def test_a_grant_source_answers_for_itself(world: World) -> None:
    world.user("alice", "tools")
    source: Final = _key().model_copy(update=MappingProxyType({"mcp_grant_source": "user"}))

    assert await _tools("a", source) == {"t2"}


async def test_a_managed_agent_takes_nothing_from_its_user(world: World) -> None:
    world.user("alice", "toolset")
    policy: Final = AgentResponse(agent_id="bot", agent_name="bot", agent_card_params={})
    managed: Final = _key().model_copy(update=MappingProxyType({"managed_agent_policy": policy}))
    admitted: Final = _key().model_copy(update=MappingProxyType({"mcp_admitted_user_subject": True}))

    assert await MCPRequestHandler.additive_grant_sources(managed) is None
    assert await MCPRequestHandler.additive_grant_sources(admitted) is None


@pytest.mark.parametrize("mode", [None, "additive"], ids=str)
async def test_no_caller_reaches_what_main_gives_no_caller(world: World, mode: str | None) -> None:
    world.mode(mode)

    access: Final = await MCPRequestHandler.get_mcp_server_access(None)

    assert (access.server_ids, access.scope) == ((), "unscoped")


async def test_a_grant_without_a_server_list_still_adds(world: World) -> None:
    world.team("team", "servers")
    world.user("alice", "toolset")
    world.permission("perm-alice", mcp_servers=None, mcp_toolsets=["toolset-x"])

    assert await _servers(_key(team_id="team")) == {"a", "b", "x"}


async def test_a_resolution_for_one_grant_source_ignores_the_user(world: World) -> None:
    world.team("team", "tools")
    world.user("alice", "tools")

    tools: Final = await MCPRequestHandler.get_allowed_tools_for_server("a", _key(team_id="team"), keyless_source=True)

    assert tools == ["t1"]


@pytest.mark.parametrize("grant", ["gonetoolset", "emptygroup"])
async def test_an_unresolved_grant_does_not_open_the_key_scope(world: World, grant: str) -> None:
    world.team_row(mcp_servers=["b"])
    world.user("alice", grant)

    assert await _servers(_key("servers", team_id="team")) == set()


@pytest.mark.parametrize("holder", ["team", "user"])
async def test_a_key_with_its_own_servers_takes_no_toolset(world: World, holder: str) -> None:
    world.team_row(**({"mcp_toolsets": ["toolset-team"]} if holder == "team" else {"mcp_servers": ["a"]}))
    world.user("alice", "toolset" if holder == "user" else "nogrant")

    assert await granted_toolset_ids(_key("servers", team_id="team")) == set()


async def test_a_resolution_for_one_grant_source_lists_the_team_alone(world: World) -> None:
    world.team("team", "servers")
    world.user("alice", "servers")

    access: Final = await MCPRequestHandler.get_mcp_server_access(_key(team_id="team"), keyless_source=True)

    assert set(access.server_ids) == {"a", "b"}


async def test_a_grant_source_has_no_sources_of_its_own(world: World) -> None:
    world.user("alice", "servers")
    source: Final = _key().model_copy(update=MappingProxyType({"mcp_grant_source": "user"}))

    assert await MCPRequestHandler.additive_grant_sources(source) is None


async def test_only_a_managed_admin_keeps_the_ceiling(world: World) -> None:
    world.user("alice", "servers")
    admin: Final = _key(user_role=LitellmUserRoles.PROXY_ADMIN)
    policy: Final = AgentResponse(agent_id="bot", agent_name="bot", agent_card_params={})
    admitted: Final = admin.model_copy(update=MappingProxyType({"mcp_admitted_user_subject": True}))
    managed: Final = admin.model_copy(update=MappingProxyType({"managed_agent_policy": policy}))

    assert await MCPRequestHandler.admin_view_unscoped(admin) is True
    assert await MCPRequestHandler.admin_view_unscoped(admitted) is True
    assert await MCPRequestHandler.admin_view_unscoped(managed) is False


async def test_the_answer_is_unscoped_when_the_team_source_is(world: World) -> None:
    world.user("alice", "servers")

    access: Final = await MCPRequestHandler.get_mcp_server_access(_key())

    assert (set(access.server_ids), access.scope) == ({"a", "x"}, "unscoped")


async def test_an_open_server_the_user_names_stays_open_to_an_unscoped_key(world: World) -> None:
    _add_open_server(world)
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_tool_permissions={"open": ["t1"]})
    world.mode("additive", mcp_allow_all_keys_respects_mcp_scope=True)

    assert await _tools("open", _key().model_copy(update=MappingProxyType({"via_virtual_key": True}))) == ALL


async def test_a_server_nobody_grants_keeps_the_team_answer(world: World) -> None:
    world.team("team", "servers")
    world.user("alice", "servers")

    assert await _tools("c", _key(team_id="team")) == ALL


@pytest.mark.parametrize("mode", [None, "additive"], ids=str)
async def test_personal_key_owner_grant_by_mode(world: World, mode: str | None) -> None:
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    world.team("team", "servers")
    world.user("alice", "servers", teams=["team"])
    world.mode(mode)

    assert await _servers(_key()) == ({"a"} if mode is None else {"a", "b", "x"})


@pytest.mark.parametrize("mode", [None, "additive"], ids=str)
async def test_a_team_access_group_tool_bound_stays_on_the_team(world: World, mode: str | None) -> None:
    world.stores.access_group.seed(
        "team-group",
        LiteLLM_AccessGroupTable(
            access_group_id="team-group",
            access_group_name="team-group",
            access_mcp_server_ids=["a"],
            mcp_tool_permissions={"a": ["t1"]},
        ),
    )
    world.raw_team("team", access_group_ids=["team-group"])
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_servers=["x"])
    world.mode(mode)

    assert await MCPRequestHandler.get_allowed_tools_for_server("a", _key(team_id="team")) == ["t1"]


@pytest.mark.parametrize(
    ("grant", "expected"),
    [pytest.param("nogrant", {"a", "b"}, id="no-grant"), pytest.param("optout", set(), id="opted-out")],
)
async def test_agent_caller_follows_the_echoed_user(world: World, grant: str, expected: set[str]) -> None:
    _agent_allows(world, SERVERS)
    world.team("team", "servers")
    world.user("alice", grant)
    auth: Final = _agent_key("team")

    assert await _servers(auth) == expected
    assert await _tools("a", auth) == ALL


async def test_agent_caller_with_an_unresolved_grant_keeps_the_team(world: World) -> None:
    _agent_allows(world, SERVERS)
    world.team("team", "servers")
    world.user("alice", "gonetoolset")

    assert await _servers(_agent_key("team")) == {"a", "b"}


async def test_agent_caller_whose_row_grants_no_mcp_is_not_capped(world: World) -> None:
    _agent_allows(world, SERVERS)
    world.user("alice", "servers")
    world.permission("perm-alice", vector_stores=["docs"])

    assert await _servers(_agent_key(None)) == set(SERVERS)


async def test_an_opted_out_agent_caller_is_not_handed_the_org_list(world: World) -> None:
    world.user("alice", "optout")
    auth: Final = _agent_key(None, object_permission=None, object_permission_id=None, org_id="org", agent_id="free")
    proxy_server.prisma_client.db.litellm_agentstable.find_unique.return_value = None
    proxy_server.prisma_client.writer_db.litellm_agentstable.find_unique.return_value = None

    assert await _servers(auth) == set()


async def test_the_user_cap_never_widens_the_agent_tool_list(world: World) -> None:
    _agent_allows(world, SERVERS)
    world.team_row(mcp_servers=["a"], mcp_tool_permissions={"a": ["t3"]})
    world.user("alice", "servers")
    world.permission("perm-alice", mcp_tool_permissions={"a": ["t2"]})
    auth: Final = _agent_key(
        "team",
        object_permission=_permission("perm-key", mcp_servers=list(SERVERS), mcp_tool_permissions={"a": ["t1"]}),
    )

    assert await _tools("a", auth) == set()


@pytest.mark.parametrize(("fresh", "expected"), [(False, {"t1"}), (True, {"t2"})], ids=["replica", "writer"])
async def test_a_fresh_policy_caller_reads_the_writer(world: World, fresh: bool, expected: set[str]) -> None:
    async def writer_toolsets(**_: object) -> list[SimpleNamespace]:
        row: Final = {
            "toolset_id": "toolset-x",
            "toolset_name": "toolset-x",
            "tools": [{"server_id": "x", "tool_name": "t2"}],
        }
        return [SimpleNamespace(model_dump=lambda: row)]

    proxy_server.prisma_client.writer_db.litellm_mcptoolsettable.find_many.side_effect = writer_toolsets
    world.team("team", "servers")
    world.team_row(mcp_servers=["x"])
    world.user("alice", "toolset")
    world.mode("restrictive")
    auth: Final = _key(team_id="team").model_copy(update=MappingProxyType({"requires_fresh_policy": fresh}))

    assert await _tools("x", auth) == expected


async def test_a_cancelled_listing_stops_its_reads(world: World) -> None:
    world.team_row(mcp_access_groups=["research"])
    world.user("alice", "servers")
    started: Final = asyncio.Event()
    stopped: Final = asyncio.Event()

    async def hang(**_: object) -> list[object]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopped.set()
            raise
        return []

    proxy_server.prisma_client.db.litellm_mcpservertable.find_many.side_effect = hang

    async def listing() -> None:
        with CatalogEntitlements().bind():
            await _servers(_key(team_id="team"))

    running: Final = asyncio.create_task(listing())
    await started.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    for _ in range(20):
        await asyncio.sleep(0)

    assert stopped.is_set()


async def test_a_team_tool_list_on_an_open_server_holds_for_a_personal_key(world: World) -> None:
    _add_open_server(world)
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    world.team_row(mcp_servers=["open"], mcp_tool_permissions={"open": ["t1"]})
    world.user("alice", "servers", teams=["team"])

    assert await _tools("open", _key()) == {"t1"}


def _session(grant: str, row: Mapping[str, object] | None = None, **fields: object) -> UserAPIKeyAuth:
    """An OAuth sign-in session of ``alice``, carrying their row as admission loads it."""
    permission: Final = USER_GRANTS[grant] if row is None else row
    session: Final = UserAPIKeyAuth.model_validate(
        {
            "user_id": "alice",
            "object_permission_id": None if permission is None else "perm-alice",
            "object_permission": None
            if permission is None or grant == "unreadable"
            else _permission("perm-alice", **permission),
        }
    )
    # Server-only fields are dropped on validation, so they are set afterwards, as admission does.
    return session.model_copy(update=MappingProxyType({"mcp_admitted_user_subject": True, **fields}))


async def _listed_reach(auth: UserAPIKeyAuth) -> Reach:
    pairs: Final[set[tuple[str, str]]] = set()
    for server in await _listed(auth):
        pairs.update(itertools.product((server,), await _tools(server, auth)))
    return frozenset(pairs)


_REGISTRY: Final[Reach] = frozenset(itertools.product(SERVERS, ALL))


@pytest.mark.parametrize(
    ("mode", "grant", "expected"),
    [
        pytest.param("additive", "servers", _REGISTRY, id="servers"),
        pytest.param("additive", "tools", _REGISTRY, id="tool-list"),
        pytest.param("additive", "toolset", _REGISTRY, id="toolset"),
        pytest.param("additive", "optout", frozenset(), id="opted-out"),
        pytest.param("additive", "unreadable", frozenset(), id="unreadable"),
        pytest.param("restrictive", "servers", frozenset(itertools.product(("a", "x"), ALL)), id="restrictive"),
        pytest.param(None, "servers", frozenset(itertools.product(("a", "x"), ALL)), id="unset"),
    ],
)
async def test_an_admitted_admin_keeps_the_registry(
    world: World, mode: str | None, grant: str, expected: Reach
) -> None:
    world.user("alice", grant)
    world.mode(mode)

    assert await _listed_reach(_session(grant, user_role=LitellmUserRoles.PROXY_ADMIN)) == expected


async def test_a_session_resource_scope_still_caps_an_admitted_admin(world: World) -> None:
    world.user("alice", "servers")
    auth: Final = _session("servers", user_role=LitellmUserRoles.PROXY_ADMIN, mcp_session_resource_server_ids=["b"])

    assert await _listed(auth) == {"b"}


@pytest.mark.parametrize("role", [None, LitellmUserRoles.PROXY_ADMIN], ids=["user", "admin"])
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        pytest.param("additive", ALL, id="additive"),
        pytest.param("restrictive", {"t1"}, id="restrictive"),
        pytest.param(None, {"t1"}, id="unset"),
    ],
)
async def test_a_session_grant_does_not_narrow_an_open_server(
    world: World, role: LitellmUserRoles | None, mode: str | None, expected: frozenset[str]
) -> None:
    _add_open_server(world)
    row: Final = {"mcp_tool_permissions": {"open": ["t1"]}}
    world.user("alice", "servers")
    world.permission("perm-alice", **row)
    world.mode(mode)

    assert await _tools("open", _session("servers", row, user_role=role)) == expected


async def test_the_org_still_narrows_a_session_on_an_open_server(world: World) -> None:
    _add_open_server(world)
    row: Final = {"mcp_tool_permissions": {"open": ["t1"]}}
    world.user("alice", "servers")
    world.permission("perm-alice", **row)
    world.permission("perm-org", mcp_tool_permissions={"open": ["t2"]})

    assert await _tools("open", _session("servers", row, org_id="org")) == {"t2"}


async def test_a_toolset_route_still_narrows_a_session(world: World) -> None:
    row: Final = {"mcp_tool_permissions": {"x": ["t2"]}}
    world.user("alice", "servers")
    world.permission("perm-alice", **row)
    auth: Final = _session("servers", row, user_role=LitellmUserRoles.PROXY_ADMIN, mcp_toolset_id="toolset-x")

    assert await _tools("x", auth) == {"t1"}
    assert await _tools("a", auth) == set()


async def test_an_opted_out_session_tool_list_still_narrows_an_open_server(world: World) -> None:
    _add_open_server(world)
    row: Final = {"mcp_servers": ["no-mcp-servers"], "mcp_tool_permissions": {"open": ["t1"]}}
    world.user("alice", "servers")
    world.permission("perm-alice", **row)

    assert await _tools("open", _session("servers", row)) == {"t1"}


@pytest.mark.parametrize("role", [None, LitellmUserRoles.PROXY_ADMIN], ids=["user", "admin"])
@pytest.mark.parametrize("grant", [g for g in USER_GRANTS if g not in ("nogrant", "optout", "unreadable")])
async def test_a_session_grant_never_takes_access_away(
    world: World, grant: str, role: LitellmUserRoles | None
) -> None:
    for team in TEAMS:
        world.team(f"team-{team}", team)
        world.stores.team.rows[f"team-{team}"] |= {"members_with_roles": [{"user_id": "alice", "role": "user"}]}
    shared: Final = global_mcp_server_manager.registry["x"]

    async def reach(teams: Sequence[str], user_grant: str) -> Reach:
        world.user("alice", user_grant, teams=teams)
        world.fresh()
        return await _listed_reach(_session(user_grant, user_role=role))

    for is_open, teams in itertools.product((False, True), ((), *((f"team-{team}",) for team in TEAMS))):
        world.monkeypatch.setitem(
            global_mcp_server_manager.registry, "x", shared.model_copy(update={"allow_all_keys": is_open})
        )
        before, after = await reach(teams, "nogrant"), await reach(teams, grant)
        assert after >= before, (is_open, teams, sorted(before - after))


_OWN: Final = frozenset({"additive"})
_HEADER_MODES: Final = ("additive", None, "restrictive")


def _owner_and_named(world: World, mode: str | None) -> None:
    """``alice`` owns ``x`` and is on the team of ``a``; ``bob`` owns ``c`` and is on the team of ``b``."""
    for team_id, member, server_id in (("team", "alice", "a"), ("other", "bob", "b")):
        world.permission(f"perm-{team_id}", mcp_servers=[server_id])
        world.raw_team(
            team_id, object_permission_id=f"perm-{team_id}", members_with_roles=[{"user_id": member, "role": "user"}]
        )
    world.user("alice", "servers", teams=["team"])
    world.permission("perm-alice", mcp_servers=["x"])
    world.user("bob", "bound", teams=["other"])
    world.user("carol", "optout")
    world.mode(mode)


def _named(auth: UserAPIKeyAuth, user_id: str) -> UserAPIKeyAuth:
    auth.apply_user_attribution(user_id)
    return auth


@pytest.mark.parametrize(
    ("mode", "named", "expected"),
    [
        pytest.param("additive", "alice", {"a", "x"}, id="additive-owner"),
        pytest.param("additive", "bob", {"a", "x"}, id="additive-another-user"),
        pytest.param("additive", "carol", {"a", "x"}, id="additive-opted-out-user"),
        pytest.param("additive", "nobody", {"a", "x"}, id="additive-unknown-user"),
        pytest.param(None, "alice", set(), id="unset-owner"),
        pytest.param(None, "bob", set(), id="unset-another-user"),
        pytest.param(None, "carol", set(), id="unset-opted-out-user"),
        pytest.param(None, "nobody", {"a"}, id="unset-unknown-user"),
        pytest.param("restrictive", "bob", set(), id="restrictive-another-user"),
        pytest.param("restrictive", "nobody", {"a"}, id="restrictive-unknown-user"),
    ],
)
async def test_whose_grant_a_team_key_holds_when_a_header_names_a_user(
    world: World, mode: str | None, named: str, expected: set[str]
) -> None:
    _owner_and_named(world, mode)
    auth: Final = _named(_key(team_id="team"), named)

    assert await _reach(auth) == frozenset(itertools.product(expected, ALL))
    assert auth.user_id == named


@pytest.mark.parametrize("mode", _HEADER_MODES, ids=["additive", "unset", "restrictive"])
async def test_an_opted_out_owner_and_a_header_that_names_a_user_with_grants(world: World, mode: str | None) -> None:
    _owner_and_named(world, mode)
    world.permission("perm-alice", mcp_servers=["no-mcp-servers"])
    world.permission("perm-bob", mcp_servers=["a"])

    assert await _servers(_named(_key(team_id="team"), "bob")) == (set() if mode in _OWN else {"a"})


@pytest.mark.parametrize("mode", _HEADER_MODES, ids=["additive", "unset", "restrictive"])
@pytest.mark.parametrize("named", ["bob", "carol"])
async def test_a_key_without_an_owner_and_a_header(world: World, mode: str | None, named: str) -> None:
    _owner_and_named(world, mode)
    world.permission("perm-bob", mcp_servers=["a", "c"] if named == "bob" else ["no-mcp-servers"])
    restricted: Final = {"a"} if named == "bob" else set()

    assert await _servers(_named(_key(team_id="team", user_id=None), named)) == ({"a"} if mode in _OWN else restricted)


@pytest.mark.parametrize("mode", _HEADER_MODES, ids=["additive", "unset", "restrictive"])
async def test_a_key_without_an_owner_inherits_no_teams_from_a_header(world: World, mode: str | None) -> None:
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    _owner_and_named(world, mode)

    assert await _servers(_named(_key("servers", user_id=None), "bob")) == ({"a"} if mode in _OWN else set())


@pytest.mark.parametrize("mode", _HEADER_MODES, ids=["additive", "unset", "restrictive"])
async def test_whose_teams_a_personal_key_inherits_when_a_header_names_a_user(world: World, mode: str | None) -> None:
    world.monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    _owner_and_named(world, mode)
    auth: Final = _named(_key(), "bob")

    assert await _servers(auth) == ({"a", "x"} if mode in _OWN else set())
    world.permission("perm-bob", mcp_servers=["b", "c"])
    world.fresh()
    assert await _servers(auth) == ({"a", "x"} if mode in _OWN else {"b"})


def _submitted(servers_by_user: Mapping[str, str]) -> None:
    async def find_servers(*, where: Mapping[str, object], **_: object) -> list[SimpleNamespace]:
        server_id: Final = servers_by_user.get(str(where.get("submitted_by")))
        return [] if server_id is None else [SimpleNamespace(server_id=server_id)]

    for client in (proxy_server.prisma_client.db, proxy_server.prisma_client.writer_db):
        client.litellm_mcpservertable.find_many = AsyncMock(side_effect=find_servers)


@pytest.mark.parametrize("mode", _HEADER_MODES, ids=["additive", "unset", "restrictive"])
async def test_whose_submissions_a_header_named_caller_reaches(world: World, mode: str | None) -> None:
    _submitted({"alice": "b", "bob": "c"})
    world.user("alice", "nogrant")
    world.user("bob", "nogrant")
    world.mode(mode)

    assert await _listed(_named(_key(), "bob")) == ({"b"} if mode in _OWN else {"c"})


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("additive", {"a", "x"}), (None, {"b", "x"}), ("restrictive", {"b", "x"})],
    ids=["additive", "unset", "restrictive"],
)
async def test_whose_grants_a_sign_in_session_holds_when_a_header_names_a_user(
    world: World, mode: str | None, expected: set[str]
) -> None:
    _owner_and_named(world, mode)
    session: Final = _named(_session("servers", row={"mcp_servers": ["x"]}), "bob")

    assert await _listed(session) == expected
    refreshed: Final = await MCPRequestHandler.refresh_catalog_authority(session)
    assert refreshed is not None
    assert refreshed.user_id == "bob"
    assert refreshed.object_permission is not None
    assert refreshed.object_permission.mcp_servers == (["x"] if mode in _OWN else ["c"])


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("additive", {"a", "x"}), (None, {"b", "c"}), ("restrictive", {"b", "c"})],
    ids=["additive", "unset", "restrictive"],
)
async def test_who_a_dashboard_session_acts_as_when_a_header_names_a_user(
    world: World, mode: str | None, expected: set[str]
) -> None:
    _owner_and_named(world, mode)
    dashboard: Final = _named(_key(team_id=UI_SESSION_TOKEN_TEAM_ID), "bob")

    acting: Final = await acting_user_auth(dashboard)

    assert await _listed(acting) == expected
    assert acting.user_id == "bob"
    reachable: Final = {s for s in SERVERS if await can_access_mcp_server(dashboard, s, _allowed)}
    assert reachable == expected


async def _allowed(auth: UserAPIKeyAuth) -> list[str]:
    return await global_mcp_server_manager.get_allowed_mcp_servers(auth)


_WIDE: Final = tuple(f"wide{index}" for index in range(6))


def _finder(toolsets: Mapping[str, Mapping[str, str]]) -> Callable[..., Awaitable[list[SimpleNamespace]]]:
    """``find_many`` over ``toolset id -> server id -> the one tool it grants there``."""

    async def find(*, where: Mapping[str, Mapping[str, Sequence[str]]]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                model_dump=lambda i=i: {
                    "toolset_id": i,
                    "toolset_name": i,
                    "tools": [{"server_id": server, "tool_name": tool} for server, tool in toolsets[i].items()],
                }
            )
            for i in where["toolset_id"]["in"]
            if i in toolsets
        ]

    return find


def _toolsets(toolsets: Mapping[str, Mapping[str, str]]) -> None:
    for client in (proxy_server.prisma_client.db, proxy_server.prisma_client.writer_db):
        client.litellm_mcptoolsettable.find_many.side_effect = _finder(toolsets)


def _toolset_reads() -> int:
    return sum(
        client.litellm_mcptoolsettable.find_many.await_count
        for client in (proxy_server.prisma_client.db, proxy_server.prisma_client.writer_db)
    )


@pytest.mark.parametrize(
    ("mode", "holders"),
    [
        pytest.param(None, ("key",), id="key"),
        pytest.param(None, ("team",), id="team"),
        pytest.param(None, ("key", "team"), id="key-and-team"),
        pytest.param("additive", ("user",), id="user"),
        pytest.param("additive", ("user", "team"), id="user-and-team"),
    ],
)
async def test_a_listing_reads_a_toolset_once(world: World, mode: str | None, holders: tuple[str, ...]) -> None:
    world.mode(mode, **_CONFIG_SERVERS_ONLY)
    _serve_tools(world, *_WIDE)
    _toolsets({"wide": dict.fromkeys(_WIDE, "t1")})
    granted: Final = {"mcp_toolsets": ["wide"]}
    world.team_row(**(granted if "team" in holders else {"mcp_servers": [] if "key" in holders else list(_WIDE)}))
    world.user("alice", "nogrant", teams=["team"])
    if "user" in holders:
        world.user("alice", "toolset", teams=["team"])
        world.permission("perm-alice", **granted)
    if "key" in holders:
        world.permission("perm-key", **granted)
    key_row: Final = _permission("perm-key", **granted) if "key" in holders else None
    auth: Final = _key(
        team_id="team",
        object_permission=key_row,
        object_permission_id=None if key_row is None else "perm-key",
    )

    # ``/mcp`` itself marks this caller fresh: its policy names a toolset.
    listed: Final = await catalog.list_gateway_catalog(
        prepare_context(user_api_key_auth=auth), ListToolsRequest(), log_list_tools_to_spendlogs=False
    )

    # A team that lists every server leaves the user's toolset nothing to narrow.
    tools: Final = ALL if holders == ("user",) else {"t1"}
    assert {tool.name for tool in listed.tools if tool.name.startswith("wide")} == {
        f"{server}-{tool}" for server, tool in itertools.product(_WIDE, tools)
    }
    assert _toolset_reads() == 1


@pytest.mark.parametrize(
    ("team_ids", "user_ids"),
    [(["one"], ["two"]), (["one", "two"], ["one,two"])],
    ids=["different-toolsets", "a-comma-in-an-id"],
)
async def test_a_listing_keeps_toolset_sets_apart(world: World, team_ids: list[str], user_ids: list[str]) -> None:
    _toolsets({"one": {"a": "t1"}, "two": {"b": "t2"}, "one,two": {"c": "t3"}})
    world.team_row(mcp_toolsets=team_ids)
    world.user("alice", "toolset", teams=["team"])
    world.permission("perm-alice", mcp_toolsets=user_ids)
    auth: Final = _key(team_id="team").model_copy(update=MappingProxyType({"requires_fresh_policy": True}))

    with CatalogEntitlements().bind():
        reach: Final = await _reach(auth)

    expected: Final = {("a", "t1"), ("b", "t2")} if "two" in user_ids else {("a", "t1"), ("b", "t2"), ("c", "t3")}
    assert reach == expected
    assert _toolset_reads() == 2


async def test_a_listing_keeps_fresh_and_cached_toolset_reads_apart(world: World) -> None:
    proxy_server.prisma_client.db.litellm_mcptoolsettable.find_many.side_effect = _finder({"toolset-x": {"x": "t1"}})
    writer: Final = proxy_server.prisma_client.writer_db.litellm_mcptoolsettable.find_many
    writer.side_effect = _finder({"toolset-x": {"x": "t2"}})
    world.team_row(mcp_toolsets=["toolset-x"])
    cached: Final = _key(team_id="team")
    fresh: Final = cached.model_copy(update=MappingProxyType({"requires_fresh_policy": True}))

    with CatalogEntitlements().bind():
        tools: Final = [await _tools("x", cached), await _tools("x", fresh)]

    assert tools == [{"t1"}, {"t2"}]


async def test_a_failed_toolset_read_is_not_shared(world: World) -> None:
    writer: Final = proxy_server.prisma_client.writer_db.litellm_mcptoolsettable.find_many
    working: Final = writer.side_effect
    world.team_row(mcp_toolsets=["toolset-team"])
    auth: Final = _key(team_id="team").model_copy(update=MappingProxyType({"requires_fresh_policy": True}))

    async def fail_once(**query: object) -> object:
        writer.side_effect = working
        raise RuntimeError("blip")

    writer.side_effect = fail_once
    with CatalogEntitlements().bind():
        denied: Final = await _servers(auth)
        retried: Final = await _servers(auth)
        tools: Final = await _tools("a", auth)

    assert (denied, retried, tools) == (set(), {"a"}, {"t1"})
    assert _toolset_reads() == 2


async def test_each_call_outside_a_listing_reads_the_toolset(world: World) -> None:
    world.team_row(mcp_toolsets=["toolset-team"])
    auth: Final = _key(team_id="team").model_copy(update=MappingProxyType({"requires_fresh_policy": True}))

    assert await _tools("a", auth) == {"t1"}
    first: Final = _toolset_reads()
    assert await _tools("a", auth) == {"t1"}
    assert _toolset_reads() == 2 * first > 0


async def test_a_toolset_route_listing_reads_it_once(world: World) -> None:
    _toolsets({"wide": dict.fromkeys(SERVERS, "t1")})
    world.user("alice", "servers")
    row: Final = {"mcp_servers": list(SERVERS)}
    world.permission("perm-alice", **row)
    auth: Final = _session("servers", row, mcp_toolset_id="wide", requires_fresh_policy=True)

    with CatalogEntitlements().bind():
        reach: Final = await _reach(auth)

    assert reach == {(server, "t1") for server in SERVERS}
    assert _toolset_reads() == 1


def _toolset_caller(world: World, holder: str, toolset_id: str, *, fresh: bool = False) -> UserAPIKeyAuth:
    """A team key whose key or team holds ``toolset_id``."""
    granted: Final = {"mcp_toolsets": [toolset_id]}
    world.team_row(**(granted if holder == "team" else {"mcp_servers": list(SERVERS)}))
    if holder == "key":
        world.permission("perm-key", **granted)
    own: Final = (
        {"object_permission": _permission("perm-key", **granted), "object_permission_id": "perm-key"}
        if holder == "key"
        else {}
    )
    # Server-only fields are dropped on validation, so this one is set afterwards.
    return _key(team_id="team", **own).model_copy(update=MappingProxyType({"requires_fresh_policy": fresh}))


async def test_a_cancelled_listing_stops_its_toolset_read(world: World) -> None:
    auth: Final = _toolset_caller(world, "key", "toolset-team", fresh=True)
    started: Final = asyncio.Event()
    stopped: Final = asyncio.Event()

    async def hang(**_: object) -> list[object]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopped.set()
            raise
        return []

    proxy_server.prisma_client.writer_db.litellm_mcptoolsettable.find_many.side_effect = hang

    async def listing() -> None:
        with CatalogEntitlements().bind():
            await _servers(auth)

    running: Final = asyncio.create_task(listing())
    await asyncio.wait_for(started.wait(), timeout=10)  # a guard, so a listing that never reads fails
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    for _ in range(20):
        await asyncio.sleep(0)

    assert stopped.is_set()


def _uncached_toolsets() -> None:
    """As after an eviction: every cached toolset read goes back to the database."""
    proxy_server.mcp_state_cache.in_memory_cache.max_size_in_memory = 0  # the test's own cache, from World.fresh


async def _tools_of_every_server(auth: UserAPIKeyAuth, together: bool) -> list[frozenset[str]]:
    with CatalogEntitlements().bind():
        await _servers(auth)
        if together:
            return await asyncio.gather(*(_tools(server, auth) for server in SERVERS))
        return [await _tools(server, auth) for server in SERVERS]


@pytest.mark.parametrize("together", [False, True], ids=["one-by-one", "together"])
@pytest.mark.parametrize("holder", ["key", "team"])
async def test_a_listing_reads_again_after_a_swallowed_toolset_fault(world: World, holder: str, together: bool) -> None:
    _toolsets({"wide": dict.fromkeys(SERVERS, "t1")})
    find_many: Final = proxy_server.prisma_client.db.litellm_mcptoolsettable.find_many
    working: Final = find_many.side_effect

    async def fail_once(**_: object) -> list[object]:
        find_many.side_effect = working
        raise RuntimeError("blip")

    find_many.side_effect = fail_once
    _uncached_toolsets()

    assert await _tools_of_every_server(_toolset_caller(world, holder, "wide"), together) == [{"t1"}] * len(SERVERS)


@pytest.mark.parametrize("together", [False, True], ids=["one-by-one", "together"])
@pytest.mark.parametrize("toolset_id", ["deleted", "hollow"])
@pytest.mark.parametrize(("holder", "expected"), [("key", frozenset()), ("team", frozenset())])
@pytest.mark.parametrize("fresh", [False, True], ids=["cached", "fresh"])
async def test_a_toolset_that_grants_nothing(
    world: World, holder: str, expected: frozenset[str], toolset_id: str, together: bool, fresh: bool
) -> None:
    _toolsets({"hollow": {}})
    auth: Final = _toolset_caller(world, holder, toolset_id, fresh=fresh)

    assert await _tools_of_every_server(auth, together) == [expected] * len(SERVERS)


@pytest.mark.parametrize("toolset_id", ["deleted", "hollow"])
async def test_a_user_grant_does_not_reopen_a_key_whose_toolsets_grant_nothing(world: World, toolset_id: str) -> None:
    _toolsets({"hollow": {}})
    world.user("alice", "servers", teams=["team"])
    auth: Final = _toolset_caller(world, "key", toolset_id)

    assert await _reach(auth) == frozenset()


@pytest.mark.parametrize("holder", ["user", "team"])
async def test_a_key_keeps_its_access_group_servers_when_it_picks_a_live_toolset(world: World, holder: str) -> None:
    from litellm.proxy.mcp_server.server import apply_toolset_scope

    world.team_row(**({"mcp_toolsets": ["toolset-x"]} if holder == "team" else {"mcp_servers": list(SERVERS)}))
    world.user("alice", "toolset" if holder == "user" else "nogrant", teams=["team"])
    scoped: Final = await apply_toolset_scope(_key("group", team_id="team"), "toolset-x")

    assert await _reach(scoped) == {("x", "t1"), ("c", "t1")}
