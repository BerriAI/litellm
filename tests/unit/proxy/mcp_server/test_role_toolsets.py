import asyncio
from collections.abc import Sequence
from datetime import datetime
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import HTTPException
from hypothesis import given
from hypothesis import strategies as st

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.mcp_server.role_toolsets import check_role_toolset, servers_open_to_roles
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool

pytestmark = pytest.mark.usefixtures("row_stores")

HOLDER: Final = UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER)
ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
URL: Final = "https://example.com/mcp"

SAVED: Final = tuple(
    LiteLLM_MCPServerTable(server_id=server_id, url=URL, transport=transport, approval_status=approval)
    for server_id, transport, approval in (
        ("remote", "http", "active"),
        ("older", "sse", None),
        ("program", "stdio", "active"),
        ("pending", "http", "pending_review"),
        ("rejected", "http", "rejected"),
        ("draft", "http", "draft"),
    )
)
CONFIGURED: Final = {
    server.server_id: server
    for server in (
        MCPServer(server_id="filed", name="filed", url=URL, transport="http", access_groups=["from-config"]),
        MCPServer(server_id="filed-program", name="filed-program", transport="stdio", command="run"),
        MCPServer(
            server_id="filed-m2m",
            name="filed-m2m",
            url=URL,
            transport="http",
            auth_type="oauth2",
            oauth2_flow="client_credentials",
            client_id="id",
            client_secret="value",
        ),
    )
}
OPEN_TO_ROLES: Final = frozenset({"remote", "older", "filed"})
EVERY_ID: Final = (*(server.server_id for server in SAVED), *CONFIGURED, "gone")


class _Table:
    """One table of the database. It answers every query with all its rows."""

    def __init__(self, rows: Sequence[object] = ()) -> None:
        self.rows = rows
        self.reads: list[object] = []

    async def find_many(self, where: object = None) -> Sequence[object]:
        self.reads.append(where)
        return self.rows


async def _no_accounts(query: str, *args: object) -> list[object]:
    return []


def _database(*toolset: MCPToolsetTool, servers: Sequence[object] = SAVED) -> SimpleNamespace:
    """A Prisma client that only has a writer, holding these servers and one toolset with these tools."""
    return SimpleNamespace(
        writer_db=SimpleNamespace(
            query_raw=_no_accounts,
            litellm_mcpservertable=_Table(servers),
            litellm_mcptoolsettable=_Table((SimpleNamespace(model_dump=_toolset(toolset).model_dump),)),
        )
    )


def _server_reads(database: SimpleNamespace) -> list[object]:
    return database.writer_db.litellm_mcpservertable.reads


@pytest.fixture(autouse=True)
def _configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", dict(CONFIGURED))


def _tool(server_id: str, tool_name: str = "search") -> MCPToolsetTool:
    return {"server_id": server_id, "tool_name": tool_name}


def _toolset(tools: Sequence[MCPToolsetTool]) -> MCPToolset:
    return MCPToolset(toolset_id="t", toolset_name="t", tools=list(tools), created_at=datetime(2026, 1, 1))


@pytest.mark.parametrize("server_id", EVERY_ID)
async def test_a_role_adds_only_tools_of_servers_it_may_hand_out(server_id: str) -> None:
    check: Final = check_role_toolset(_database(), HOLDER, name=None, tools=[_tool(server_id)])
    if server_id in OPEN_TO_ROLES:
        assert await check is None
        return
    with pytest.raises(HTTPException) as refused:
        await check

    assert (refused.value.status_code, refused.value.detail) == (
        403,
        {"error": f"Only a proxy admin can add a tool of MCP server '{server_id}' to a toolset."},
    )


async def test_a_role_is_offered_exactly_the_servers_whose_tools_it_may_save() -> None:
    offered: Final = await servers_open_to_roles(_database(), EVERY_ID)

    assert sorted(offered) == sorted(OPEN_TO_ROLES)


async def test_a_role_is_told_only_about_the_servers_it_asks_about() -> None:
    assert await servers_open_to_roles(_database(), ("older", "gone", "older")) == ("older",)


async def test_a_role_is_not_offered_a_server_that_has_accounts() -> None:
    database: Final = _database()

    async def remote_has_accounts(query: str, *args: object) -> list[object]:
        return [{"server_id": "remote"}]

    database.writer_db.query_raw = remote_has_accounts

    assert sorted(await servers_open_to_roles(database, EVERY_ID)) == ["filed", "older"]


@pytest.mark.parametrize("name", ["from-config", "from-database"])
async def test_a_role_may_not_take_the_name_of_an_access_group(name: str) -> None:
    grouped: Final = LiteLLM_MCPServerTable(server_id="other", transport="http", mcp_access_groups=["from-database"])
    with pytest.raises(HTTPException) as refused:
        await check_role_toolset(_database(servers=(grouped,)), HOLDER, name=name, tools=None)

    assert (refused.value.status_code, refused.value.detail) == (
        409,
        {"error": "An MCP access group already uses this name."},
    )


@pytest.mark.parametrize("tools", [None, [], [_tool("program")]], ids=["name-only", "emptied", "as-read"])
async def test_the_stored_name_sent_back_is_not_a_change(tools: list[MCPToolsetTool] | None) -> None:
    grouped: Final = LiteLLM_MCPServerTable(server_id="other", transport="http", mcp_access_groups=["t"])
    database: Final = _database(_tool("program"), servers=(grouped,))
    check: Final = await check_role_toolset(database, HOLDER, name="t", tools=tools, toolset_id="t")
    assert check is not None
    check(_toolset([_tool("program")]))
    with pytest.raises(HTTPException) as refused:
        check(_toolset([_tool("program")]).model_copy(update={"toolset_name": "renamed"}))

    assert (refused.value.status_code, _server_reads(database)) == (409, [])


async def test_a_new_name_of_an_access_group_is_refused_on_an_edit() -> None:
    grouped: Final = LiteLLM_MCPServerTable(server_id="other", transport="http", mcp_access_groups=["group"])
    with pytest.raises(HTTPException) as refused:
        await check_role_toolset(_database(servers=(grouped,)), HOLDER, name="group", tools=None, toolset_id="t")

    assert refused.value.status_code == 409


async def test_a_proxy_admin_is_not_checked_and_nothing_is_read() -> None:
    database: Final = _database()
    check: Final = await check_role_toolset(
        database, ADMIN, name="from-config", tools=[_tool("program")], toolset_id="t"
    )

    assert (check, _server_reads(database)) == (None, [])


async def test_an_edit_that_adds_no_tool_reads_no_server() -> None:
    database: Final = _database(_tool("program"), _tool("gone"))
    await check_role_toolset(database, HOLDER, name=None, tools=[_tool("gone"), _tool("program")], toolset_id="t")
    await check_role_toolset(database, HOLDER, name=None, tools=[], toolset_id="t")

    assert _server_reads(database) == []


async def test_an_entry_removed_meanwhile_is_not_written_back() -> None:
    check: Final = await check_role_toolset(
        _database(_tool("program")), HOLDER, name=None, tools=[_tool("program")], toolset_id="t"
    )
    assert check is not None
    check(_toolset([_tool("program")]))
    with pytest.raises(HTTPException) as refused:
        check(_toolset([]))

    assert refused.value.status_code == 409


ENTRIES: Final = st.lists(
    st.builds(_tool, st.sampled_from(EVERY_ID), st.sampled_from(("read", "write"))),
    max_size=5,
    unique_by=lambda tool: (tool["server_id"], tool["tool_name"]),
)


def _write(
    stored: list[MCPToolsetTool], sent: list[MCPToolsetTool], at_write: list[MCPToolsetTool], creating: bool
) -> int | None:
    """The status a role's write is refused with, or None when it goes through."""
    try:
        check: Final = asyncio.run(
            check_role_toolset(_database(*stored), HOLDER, name=None, tools=sent, toolset_id=None if creating else "t")
        )
        if check is not None:
            check(_toolset(at_write))
    except HTTPException as refused:
        return refused.status_code
    return None


@given(stored=ENTRIES, sent=ENTRIES, at_write=ENTRIES, creating=st.booleans())
def test_no_role_write_adds_an_entry_for_a_closed_server(
    stored: list[MCPToolsetTool], sent: list[MCPToolsetTool], at_write: list[MCPToolsetTool], creating: bool
) -> None:
    refused: Final = _write(stored, sent, at_write, creating)

    added: Final = [tool for tool in sent if creating or tool not in stored]
    closed: Final = any(tool["server_id"] not in OPEN_TO_ROLES for tool in added)
    removed: Final = not creating and any(tool in stored and tool not in at_write for tool in sent)
    if refused is None:
        replaced: Final = [] if creating else at_write
        assert all(tool["server_id"] in OPEN_TO_ROLES for tool in sent if tool not in replaced)
    else:
        assert (refused == 403 and closed) or (refused == 409 and removed)
