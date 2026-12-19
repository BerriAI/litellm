"""The resolver reads each level and hands it to the access rule. Every case here changes what one read answers."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, SpecialMCPServerNames, UserAPIKeyAuth
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
    KeyGroupTools,
    MCPRequestHandler,
    MCPServerAccess,
    UnloadableEntitlementError,
)
from litellm.types.agents import AgentCaller

KEY: Final = "_get_allowed_mcp_servers_for_key"
KEY_PERMISSION: Final = "_key_object_permission_hydrated"
TEAM: Final = "_get_allowed_mcp_servers_for_policy"
GROUPS: Final = "_get_key_access_group_mcp_server_extras"
TOOLSETS: Final = "_key_or_team_declares_toolsets"
END_USER: Final = "_get_allowed_mcp_servers_for_end_user"
AGENT: Final = "get_allowed_mcp_servers_for_agent"
AGENT_GROUPS: Final = "_get_agent_access_group_server_ceiling"
CALLER_TEAM: Final = "_get_allowed_mcp_servers_for_team"
CALLER_USER: Final = "_agent_caller_user"
USER: Final = "_user"
ORG: Final = "_get_allowed_mcp_servers_for_org"

UNLIMITED: Final[Mapping[str, object]] = MappingProxyType(
    {
        "_multi_source_server_access": None,
        KEY: ("a", "b"),
        KEY_PERMISSION: None,
        TEAM: (),
        GROUPS: (),
        TOOLSETS: False,
        END_USER: (),
        AGENT: (),
        AGENT_GROUPS: None,
        CALLER_TEAM: (),
        CALLER_USER: (),
        USER: (),
        ORG: (),
    }
)
OPTED_OUT: Final = SpecialMCPServerNames.no_mcp_servers.value
REQUIRE_KEY: Final = "require_key_mcp_access_defined"
REQUIRE_END_USER: Final = "require_end_user_mcp_access_defined"


def _caller(**fields: object) -> UserAPIKeyAuth:
    auth: Final = UserAPIKeyAuth(
        **{"api_key": "test-key", "user_id": "owner", "team_id": "team", "agent_id": "agent", "org_id": "org"}
        | {"end_user_id": "visitor"}
        | fields
    )
    auth.agent_caller = AgentCaller(user_id="caller", team_id="callers")
    return auth


def _answer_reads(
    monkeypatch: pytest.MonkeyPatch, reads: Mapping[str, object], settings: tuple[str, ...] = ()
) -> Mapping[str, AsyncMock]:
    answers: Final = {**UNLIMITED, **reads}
    by_user: Final = {"owner": answers[USER], "caller": answers[CALLER_USER]}
    readers: Final = {
        **{name: AsyncMock(return_value=answers[name]) for name in answers.keys() - {USER, CALLER_USER}},
        "_get_allowed_mcp_servers_for_user": AsyncMock(side_effect=lambda auth: by_user[auth.user_id]),
    }
    for name, reader in readers.items():
        monkeypatch.setattr(MCPRequestHandler, name, reader)
    monkeypatch.setattr(proxy_server, "general_settings", dict.fromkeys(settings, True))
    return readers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reads", "expected"),
    [
        pytest.param({}, {"a", "b"}, id="no-level-limits"),
        pytest.param({TEAM: ("b", "c")}, {"b"}, id="team"),
        pytest.param({KEY: (), TEAM: ("b", "c")}, {"b", "c"}, id="team-inherited"),
        pytest.param({GROUPS: ("c",)}, {"a", "b", "c"}, id="groups-add"),
        pytest.param({END_USER: ("a", "c")}, {"a"}, id="end-user"),
        pytest.param({AGENT: ("a", "c")}, {"a"}, id="agent"),
        pytest.param({AGENT_GROUPS: frozenset({"b", "c"})}, {"b"}, id="agent-groups"),
        pytest.param({AGENT_GROUPS: frozenset()}, set(), id="agent-groups-that-name-no-server"),
        pytest.param({CALLER_TEAM: ("a", "c")}, {"a"}, id="caller-team"),
        pytest.param({CALLER_USER: ("a", "c")}, {"a"}, id="caller-user"),
        pytest.param({USER: ("a", "c")}, {"a"}, id="user"),
        pytest.param({ORG: ("a", "c")}, {"a"}, id="org"),
        pytest.param({ORG: None}, {"a", "b"}, id="org-unreadable"),
        pytest.param({KEY: (), ORG: ("c",)}, {"c"}, id="org-list-for-an-unlimited-key"),
        pytest.param({KEY: (), ORG: ("c",), TOOLSETS: True}, set(), id="declared-toolsets-are-a-limit"),
        pytest.param({KEY: (OPTED_OUT,), GROUPS: ("c",)}, set(), id="opted-out"),
        pytest.param(
            {KEY: (OPTED_OUT,), KEY_PERMISSION: LiteLLM_ObjectPermissionTable(object_permission_id="p", mcp_servers=[])}
            | {GROUPS: ("c",)},
            {"c"},
            id="groups-that-name-no-server-are-not-an-opt-out",
        ),
    ],
)
async def test_each_level_read_for_a_key_reaches_the_rule(
    monkeypatch: pytest.MonkeyPatch, reads: Mapping[str, object], expected: set[str]
) -> None:
    _answer_reads(monkeypatch, reads)
    access: Final = await MCPRequestHandler.get_mcp_server_access(_caller())
    assert (set(access.server_ids), access.scope) == (expected, "scoped")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reads", "expected"),
    [
        pytest.param({USER: ("a",)}, {"a", "b"}, id="its-own-user-list-is-a-grant-not-a-limit"),
        pytest.param({ORG: None}, set(), id="org-unreadable"),
        pytest.param({KEY: (), TEAM: ("b",)}, {"b"}, id="it-cannot-name-servers-on-a-key"),
        pytest.param({KEY: (), ORG: ("c",)}, set(), id="an-org-list-grants-nothing"),
    ],
)
async def test_a_source_without_a_key_is_read_as_one(
    monkeypatch: pytest.MonkeyPatch, reads: Mapping[str, object], expected: set[str]
) -> None:
    _answer_reads(monkeypatch, reads, (REQUIRE_KEY,))
    access: Final = await MCPRequestHandler.get_mcp_server_access(_caller(), keyless_source=True)
    assert set(access.server_ids) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "reads", "expected"),
    [
        pytest.param(REQUIRE_KEY, {KEY: (), TEAM: ("b",)}, set(), id="a-key-must-name-servers"),
        pytest.param(REQUIRE_KEY, {KEY: (), TEAM: ("b",), GROUPS: ("c",)}, {"c"}, id="a-key-keeps-its-groups"),
        pytest.param(REQUIRE_END_USER, {}, set(), id="an-end-user-must-name-servers"),
        pytest.param(REQUIRE_END_USER, {END_USER: ("a",)}, {"a"}, id="an-end-user-that-names-one"),
    ],
)
async def test_a_setting_that_requires_a_list_reaches_the_rule(
    monkeypatch: pytest.MonkeyPatch, setting: str, reads: Mapping[str, object], expected: set[str]
) -> None:
    _answer_reads(monkeypatch, reads, (setting,))
    access: Final = await MCPRequestHandler.get_mcp_server_access(_caller())
    assert (set(access.server_ids), access.scope) == (expected, "scoped")


@pytest.mark.asyncio
async def test_a_required_end_user_list_does_not_bind_a_caller_without_an_end_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _answer_reads(monkeypatch, {}, (REQUIRE_END_USER,))
    access: Final = await MCPRequestHandler.get_mcp_server_access(_caller(end_user_id=None))
    assert set(access.server_ids) == {"a", "b"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("servers", "scope"), [pytest.param(None, "unscoped", id="silent"), pytest.param([], "scoped", id="stated-empty")]
)
async def test_a_key_that_states_an_empty_list_is_scoped(
    monkeypatch: pytest.MonkeyPatch, servers: list[str] | None, scope: str
) -> None:
    _answer_reads(monkeypatch, {KEY: ()})
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="p", mcp_servers=servers)
    access: Final = await MCPRequestHandler.get_mcp_server_access(_caller(object_permission=permission))
    assert access == MCPServerAccess(server_ids=(), scope=scope)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reads", "settings", "last", "skipped"),
    [
        pytest.param({KEY: (OPTED_OUT,)}, (), KEY, TEAM, id="opted-out"),
        pytest.param({}, (REQUIRE_END_USER,), END_USER, AGENT, id="end-user-without-a-required-list"),
    ],
)
async def test_nothing_more_is_read_once_the_answer_is_settled(
    monkeypatch: pytest.MonkeyPatch, reads: Mapping[str, object], settings: tuple[str, ...], last: str, skipped: str
) -> None:
    readers: Final = _answer_reads(monkeypatch, reads, settings)
    assert (await MCPRequestHandler.get_mcp_server_access(_caller())).server_ids == ()
    assert (readers[last].await_count, readers[skipped].await_count) == (1, 0)


def _answering(answer: object) -> AsyncMock:
    return AsyncMock(side_effect=answer) if isinstance(answer, Exception) else AsyncMock(return_value=answer)


def _answer_tool_reads(monkeypatch: pytest.MonkeyPatch, **reads: object) -> None:
    answers: Final = {
        "_team_tool_policy": (None, None),
        "_key_access_group_tools_for_server": KeyGroupTools(owned=None, owns_server=False, attached=None),
        "_key_direct_servers": frozenset(),
        "_end_user_tool_limit": None,
        "_user_tool_limit": None,
        "_agent_caller_tool_limits": (None, None),
        "_agent_tool_limit": None,
        "_get_org_object_permission": None,
    } | reads
    for name, answer in answers.items():
        monkeypatch.setattr(MCPRequestHandler, name, _answering(answer))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reads", "expected"),
    [
        pytest.param({"owns_server": False}, ["read"], id="a-group-it-does-not-own-binds-a-key-without-a-grant"),
        pytest.param({"owns_server": True}, None, id="a-group-it-owns-is-a-grant"),
    ],
)
async def test_owning_a_group_that_grants_the_server_lifts_the_limit_of_the_others(
    monkeypatch: pytest.MonkeyPatch, reads: Mapping[str, bool], expected: list[str] | None
) -> None:
    group_tools: Final = KeyGroupTools(owned=None, attached=("read",), **reads)
    _answer_tool_reads(monkeypatch, _key_access_group_tools_for_server=group_tools)
    assert await MCPRequestHandler.get_allowed_tools_for_server("server", _caller()) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fault", "keyless", "expected"),
    [
        pytest.param(RuntimeError("down"), False, None, id="a-key-keeps-its-tools"),
        pytest.param(RuntimeError("down"), True, [], id="a-source-without-a-key-gets-none"),
        pytest.param(UnloadableEntitlementError("org", "p"), False, [], id="a-named-list-that-cannot-be-read"),
    ],
)
async def test_an_org_that_cannot_be_read_decides_tools_per_caller(
    monkeypatch: pytest.MonkeyPatch, fault: Exception, keyless: bool, expected: list[str] | None
) -> None:
    _answer_tool_reads(monkeypatch, _get_org_object_permission=fault)
    tools: Final = await MCPRequestHandler.get_allowed_tools_for_server("server", _caller(), keyless_source=keyless)
    assert tools == expected
