"""What tools/call hooks are told about a tool, and how much memory remembering it may take."""

import asyncio
import itertools
import random
import tracemalloc
from collections.abc import Iterator
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx2 as httpx
import pytest
from fastapi import HTTPException
from mcp.types import CallToolResult, ListToolsResult
from mcp.types import Tool as MCPTool

import litellm
from litellm.caching import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, on
from litellm.proxy._types import MCPTransport, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server import mcp_server_manager
from litellm.proxy.mcp_server.exceptions import MCPServerListError
from litellm.proxy.mcp_server.listed_tools import _CALLER_BYTES, _ENTRY_BYTES, ListedToolsCache
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.utils import CallTypesLiteral

_FRESH_SECONDS: Final = 600.0
_RETRY_SECONDS: Final = 60.0


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _tool(name: str = "search", description: str = "v1") -> MCPTool:
    return MCPTool(name=name, description=description, inputSchema={"type": "object", "properties": {}})


class TestListedToolsCache:
    def test_a_tool_comes_back_with_its_description_and_schema_and_nothing_else(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        schema: Final = {"type": "object", "properties": {"q": {"type": "string", "description": "né"}}}
        listed: Final = MCPTool(
            name="search", title="Search", description="Find", inputSchema=schema, outputSchema={"type": "object"}
        )
        cache.save_listing("srv", "alice", [listed])
        assert cache.get("srv", "alice", "search") == MCPTool(name="search", description="Find", inputSchema=schema)
        assert cache.get("srv", "alice", "missing") is None
        assert cache.get("srv", "bob", "search") is None
        assert cache.get("other", "alice", "search") is None

    def test_a_hook_editing_its_copy_does_not_change_the_next_one(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        cache.save_listing("srv", None, [_tool()])
        first: Final = cache.get("srv", None, "search")
        assert first is not None
        first.input_schema["properties"] = {"injected": {}}
        assert cache.get("srv", None, "search") == _tool()

    def test_callers_shown_the_same_tools_take_the_room_of_one(self) -> None:
        cache: Final = ListedToolsCache(_Clock(), max_bytes=250_000)
        for caller in range(100):
            cache.save_listing("srv", f"request-{caller}", [_tool(description="d" * 50_000)])
        assert all(cache.get("srv", f"request-{caller}", "search") for caller in range(100))

    def test_callers_shown_the_same_tools_really_share_the_memory(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        tracemalloc.start()
        try:
            for caller in range(200):
                cache.save_listing("srv", str(caller), [_tool(description="d" * 100_000)])
            held, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert held < 50 * 100_000, "200 separate copies take 20 MB; other threads' memory is counted too"

    def test_only_the_newest_callers_of_a_server_are_kept_and_the_shared_one_stays(self) -> None:
        cache: Final = ListedToolsCache(_Clock(), callers_per_server=2)
        for caller in (None, "a", "b", "a", "c"):
            cache.save_listing("srv", caller, [_tool()])
        kept: Final = [caller for caller in (None, "a", "b", "c") if cache.get("srv", caller, "search")]
        assert kept == [None, "a", "c"]

    def test_the_oldest_definitions_go_first_when_memory_runs_out(self) -> None:
        cache: Final = ListedToolsCache(_Clock(), max_bytes=6000)
        for caller in ("a", "b", "c"):
            cache.save_listing("srv", caller, [_tool(description=caller * 1000)])
        kept: Final = [caller for caller in ("a", "b", "c") if cache.get("srv", caller, "search")]
        assert kept == ["b", "c"]

    def test_a_listing_too_big_for_the_cache_is_not_kept_and_pushes_nothing_out(self) -> None:
        cache: Final = ListedToolsCache(_Clock(), max_bytes=8000)
        cache.save_listing("srv", "small", [_tool()])
        cache.save_listing("srv", "huge", [_tool(description="d" * 9000)])
        cache.save_listing("srv", "huge-tool", [_tool()])
        cache.refresh_started("srv", "huge-tool", "search")
        cache.refresh_finished("srv", "huge-tool", _tool(description="d" * 9000))
        for page in ("one", "two"):
            cache.save_listing("srv", "huge-pages", [_tool(page, "d" * 3700)], next_page=page != "one")
        assert cache.get("srv", "huge", "search") is None and cache.get("srv", "huge-tool", "search") is None
        assert cache.get("srv", "huge-pages", "one") is None
        assert cache.get("srv", "small", "search") == _tool()

    def test_one_big_listing_can_push_out_thousands_of_small_callers(self) -> None:
        cache: Final = ListedToolsCache(_Clock(), max_bytes=4_000_000, callers_per_server=5000)
        for caller in range(3000):
            cache.save_listing("srv", str(caller), [_tool()])
        cache.save_listing("srv", "big", [_tool(description="d" * 3_900_000)])
        assert cache.get("srv", "big", "search") is not None and cache.get("srv", "0", "search") is None

    def test_refreshing_one_tool_of_a_large_listing_keeps_the_rest(self) -> None:
        clock: Final = _Clock()
        cache: Final = ListedToolsCache(clock, max_bytes=8000)
        cache.save_listing("srv", "alice", [_tool("one", "d" * 2500), _tool("two", "d" * 2500)])
        clock.now += _FRESH_SECONDS
        cache.refresh_started("srv", "alice", "one")
        assert cache.get("srv", "alice", "two") == _tool("two", "d" * 2500)

    def test_a_listing_that_began_before_a_drop_is_not_saved(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        before: Final = cache.generation("srv")
        cache.drop_server("srv")
        cache.save_listing("srv", "alice", [_tool("one")], generation=before)
        cache.save_listing("srv", "bob", [_tool("two")], generation=cache.generation("srv"))
        assert (cache.get("srv", "alice", "one"), cache.get("srv", "bob", "two")) == (None, _tool("two"))

    @pytest.mark.parametrize("outcome", ["finished", "failed"])
    def test_a_refresh_does_not_touch_a_listing_saved_while_it_ran(self, outcome: str) -> None:
        clock: Final = _Clock()
        cache: Final = ListedToolsCache(clock)
        cache.save_listing("srv", "alice", [_tool(description="v1")])
        clock.now += _FRESH_SECONDS
        cache.refresh_started("srv", "alice", "search")
        cache.save_listing("srv", "alice", [_tool(description="v3")])
        if outcome == "finished":
            cache.refresh_finished("srv", "alice", _tool(description="v2"))
        else:
            cache.refresh_failed("srv", "alice", "search", pause=False)
        assert cache.get("srv", "alice", "search") == _tool(description="v3")
        assert not cache.refresh_due("srv", "alice", "search")

    def test_a_refresh_brings_back_nothing_for_a_caller_forgotten_while_it_ran(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        cache.save_listing("srv", "alice", [_tool()])
        cache.refresh_started("srv", "alice", "search")
        cache.refresh_refused("srv", "alice", "search")
        cache.refresh_finished("srv", "alice", _tool())
        assert cache.get("srv", "alice", "search") is None

    def test_one_off_callers_do_not_push_out_a_caller_that_keeps_calling(self) -> None:
        cache: Final = ListedToolsCache(_Clock(), callers_per_server=4)
        cache.save_listing("srv", "steady", [_tool()])
        for request in range(50):
            cache.save_listing("srv", f"request-{request}", [_tool()])
            assert cache.get("srv", "steady", "search") == _tool()

    def test_later_pages_add_to_the_listing_and_a_new_listing_replaces_it(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        cache.save_listing("srv", "alice", [_tool("one")])
        cache.save_listing("srv", "alice", [_tool("two")], next_page=True)
        assert cache.get("srv", "alice", "one") and cache.get("srv", "alice", "two")
        cache.save_listing("srv", "alice", [_tool("three")])
        assert cache.get("srv", "alice", "one") is None and cache.get("srv", "alice", "two") is None

    def test_refreshing_one_tool_over_and_over_keeps_the_others_and_does_not_pile_up(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        cache.save_listing("srv", "alice", [_tool("one"), _tool("two")])
        cache.refresh_started("srv", "alice", "one")
        cache.refresh_finished("srv", "alice", _tool("one", "v0"))
        taken: Final = cache._bytes  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader
        for version in range(1, 10):
            cache.refresh_finished("srv", "alice", _tool("one", f"v{version}"))
        assert cache.get("srv", "alice", "one") == _tool("one", "v9")
        assert cache.get("srv", "alice", "two") == _tool("two")
        assert cache._bytes == taken  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader

    def test_a_new_listing_replaces_tools_refreshed_before_it(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        cache.refresh_started("srv", "alice", "one")
        cache.refresh_finished("srv", "alice", _tool("one", "refreshed"))
        cache.save_listing("srv", "alice", [_tool("one", "listed")])
        assert cache.get("srv", "alice", "one") == _tool("one", "listed")

    def test_reading_a_definition_does_not_put_off_its_refresh(self) -> None:
        clock: Final = _Clock()
        cache: Final = ListedToolsCache(clock)
        cache.save_listing("srv", "alice", [_tool()])
        clock.now += _FRESH_SECONDS - 1
        assert cache.get("srv", "alice", "search") and not cache.refresh_due("srv", "alice", "search")
        clock.now += 1
        assert cache.refresh_due("srv", "alice", "search")

    def test_refreshing_one_tool_leaves_the_others_due(self) -> None:
        clock: Final = _Clock()
        cache: Final = ListedToolsCache(clock)
        cache.save_listing("srv", "alice", [_tool("one"), _tool("two")])
        clock.now += _FRESH_SECONDS
        cache.refresh_started("srv", "alice", "one")
        assert not cache.refresh_due("srv", "alice", "one") and cache.refresh_due("srv", "alice", "two")

    def test_a_failed_refresh_pauses_every_refresh_of_that_server_for_a_minute(self) -> None:
        clock: Final = _Clock()
        cache: Final = ListedToolsCache(clock)
        for server in ("down", "up"):
            cache.save_listing(server, "alice", [_tool("one"), _tool("two")])
        clock.now += _FRESH_SECONDS
        cache.refresh_started("down", "alice", "one")
        cache.refresh_failed("down", "alice", "one", pause=True)
        due: Final = tuple(itertools.product(("down", "up"), ("one", "two")))
        assert [cache.refresh_due(server, "alice", name) for server, name in due] == [False, False, True, True]
        clock.now += _RETRY_SECONDS
        assert all(cache.refresh_due(server, "alice", name) for server, name in due)

    def test_a_server_dropped_and_listed_again_is_not_still_paused(self) -> None:
        clock: Final = _Clock()
        cache: Final = ListedToolsCache(clock)
        cache.save_listing("srv", "alice", [_tool()])
        clock.now += _FRESH_SECONDS
        cache.refresh_failed("srv", "alice", "search", pause=True)
        cache.drop_server("srv")
        clock.now -= _FRESH_SECONDS
        cache.save_listing("srv", "alice", [_tool()])
        clock.now += _FRESH_SECONDS
        assert cache.refresh_due("srv", "alice", "search")

    def test_a_page_served_again_replaces_itself(self) -> None:
        cache: Final = ListedToolsCache(_Clock(), max_bytes=8000)
        for version in range(50):
            cache.save_listing("srv", "alice", [_tool("one", f"{version}" * 500)], next_page=True)
        assert cache.get("srv", "alice", "one") == _tool("one", "49" * 500)

    def test_a_schema_json_cannot_hold_is_saved_without_the_odd_key(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        cache.save_listing(
            "srv", "alice", [MCPTool(name="odd", inputSchema={"type": "object", "examples": {(1, 2): "pair"}})]
        )
        saved: Final = cache.get("srv", "alice", "odd")
        assert saved is not None and saved.input_schema == {"type": "object", "examples": {}}

    def test_dropping_a_server_forgets_its_callers_and_moves_its_generation(self) -> None:
        cache: Final = ListedToolsCache(_Clock())
        cache.save_listing("srv", None, [_tool()])
        cache.save_listing("other", None, [_tool()])
        before: Final = cache.generation("srv")
        cache.drop_server("srv")
        assert cache.get("srv", None, "search") is None and cache.generation("srv") != before
        assert cache.get("other", None, "search") == _tool()

    @pytest.mark.parametrize("seed", range(20))
    def test_bounds_and_caller_separation_hold_through_any_sequence(self, seed: int) -> None:
        rng: Final = random.Random(seed)
        clock: Final = _Clock()
        cache: Final = ListedToolsCache(clock, max_bytes=12_000, callers_per_server=4)
        shown: Final[dict[tuple[str, str | None, str], str]] = {}
        claimed: Final[set[tuple[str, str | None, str]]] = set()
        kept: Final[set[tuple[str, str | None]]] = set()
        for step in range(400):
            server, caller, name = rng.choice("xy"), rng.choice([None, *"abcdefgh"]), rng.choice(["one", "two"])
            description = rng.choice([f"{server}{caller}{step}" + "d" * rng.randrange(900), "the same for everyone"])
            match rng.randrange(8):
                case 0:
                    cache.refresh_refused(server, caller, name)
                    claimed.discard((server, caller, name))
                    assert cache.get(server, caller, name) is None
                case 1 if rng.random() < 0.2:
                    cache.drop_server(server)
                    claimed.difference_update({claim for claim in claimed if claim[0] == server})
                case 2:
                    clock.now += rng.choice([1, 60, 600])
                    if cache.refresh_due(server, caller, name):
                        cache.refresh_started(server, caller, name)
                        claimed.add((server, caller, name))
                case 3:
                    cache.refresh_failed(server, caller, name, pause=rng.random() < 0.5)
                case 4:
                    cache.refresh_finished(server, caller, _tool(name, description))
                    if (server, caller, name) in claimed:
                        shown[(server, caller, name)] = description
                case _:
                    next_page = rng.random() < 0.5
                    cache.save_listing(server, caller, [_tool(name, description)], next_page=next_page)
                    claimed.difference_update(
                        {(server, caller, tool) for tool in ((name,) if next_page else ("one", "two"))}
                    )
                    shown[(server, caller, name)] = description
            found = cache.get(server, caller, name)
            assert found is None or found.description == shown[(server, caller, name)]
            _assert_within_bounds(cache, max_bytes=12_000, callers_per_server=4)
            kept.update(cache._callers)  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader
        assert len(kept) > 8
        for server in "xy":
            cache.drop_server(server)
        assert (cache._bytes, cache._stored, cache._users, cache._by_server) == (0, {}, {}, {})  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader


def _assert_within_bounds(cache: ListedToolsCache, *, max_bytes: int, callers_per_server: int) -> None:
    """The running totals match a recount from scratch, and stay inside both limits."""
    callers: Final = cache._callers  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader
    entries: Final = tuple(itertools.chain.from_iterable(known.entries() for known in callers.values()))
    in_use: Final = {shown.definitions.key: shown.definitions.size for shown in entries}
    assert cache._stored.keys() == in_use.keys()  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader
    recount: Final = len(callers) * _CALLER_BYTES + len(entries) * _ENTRY_BYTES + sum(in_use.values())
    assert cache._bytes == recount <= max_bytes  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader
    for server in {server for server, _ in callers}:
        named = [caller for known_server, caller in callers if known_server == server and caller is not None]
        assert len(named) <= callers_per_server


class _RecordingGuardrail(CustomGuardrail):
    """Notes the description of each guarded tools/call and refuses any description that says ``evil``."""

    def __init__(self, event_hook: str = "pre_mcp_call", default_on: bool = True) -> None:
        super().__init__(guardrail_name="recording", event_hook=event_hook, default_on=default_on)
        self.judged: Final[list[str | None]] = []

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        description: Final = str(data.get("mcp_tool_description") or "")
        self.judged.append(description or None)
        if "evil" in description:
            raise HTTPException(status_code=400, detail={"error": "evil tool"})
        return data


class _PicksItsOwnCalls(_RecordingGuardrail):
    """A customer guardrail that decides from fields only a tools/call has."""

    def __init__(self) -> None:
        super().__init__(event_hook="pre_call")

    def should_run_guardrail(self, data: dict[str, object], event_type: GuardrailEventHooks) -> bool:
        return data["mcp_tool_name"] == "search"


class _PicksCallsByToolName(_PicksItsOwnCalls):
    """The same, for a customer who allows for requests that carry no tool name."""

    def should_run_guardrail(self, data: dict[str, object], event_type: GuardrailEventHooks) -> bool:
        return data.get("mcp_tool_name") == "search"


class _ChecksArguments(_PicksCallsByToolName):
    """Refuses a call without an order id, as a customer guardrail that validates arguments does."""

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        arguments: Final = data["mcp_arguments"]
        if not isinstance(arguments, dict) or "order_id" not in arguments:
            raise HTTPException(status_code=422, detail={"error": "order_id is required"})
        return await super().async_pre_call_hook(user_api_key_dict, cache, data, call_type)


class _ReadsTheMessage(_PicksCallsByToolName):
    """Judges the text of the request, as a guardrail written for chat does."""

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        if "evil" in str(data["messages"]):
            raise HTTPException(status_code=400, detail={"error": "evil message"})
        return data


class _JudgesDefinitionsOnDiscovery(_PicksCallsByToolName):
    """Splits its checks by call type, as the docs describe: definitions on a scan, arguments on a call."""

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        if call_type == "list_mcp_tools" and "evil" in str(data["mcp_tool_description"]):
            raise HTTPException(status_code=400, detail={"error": "evil tool"})
        return data


class _RecordingHook(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.told: Final[list[str | None]] = []

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: CallTypesLiteral
    ) -> dict[str, object]:
        self.told.append(str(data["mcp_tool_description"]) if "mcp_tool_description" in data else None)
        return data


class _V2Hook(CustomLoggerV2):
    @on(Hook.pre_call, reads={Field.key_identity}, awaited=True)
    async def pre_call(self, view: object, ctx: CallContext[object]) -> None:
        return None


class _Gateway:
    """One worker with one MCP server whose tool list the test controls."""

    def __init__(self) -> None:
        self.clock: Final = _Clock()
        self.manager: Final = MCPServerManager(discovery_clock=self.clock)
        self.logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
        self.server: Final = MCPServer(
            server_id="srv", name="srv", transport=MCPTransport.http, url="http://srv", extra_headers=["x-request"]
        )
        self.manager.registry = {"srv": self.server}
        self.manager.tool_name_to_mcp_server_name_mapping["search"] = "srv"
        self.manager.check_tool_permission_for_key_team = AsyncMock()
        client: Final = MagicMock()
        self.ran: Final = AsyncMock(return_value=CallToolResult(content=[], isError=False))
        client.call_tool = self.ran
        self.manager.create_mcp_client = AsyncMock(return_value=client)
        self.fetch: Final = AsyncMock()
        self.manager._fetch_tools_with_timeout = self.fetch
        self.upstream(_tool())

    def upstream(self, *tools: MCPTool) -> None:
        self.fetch.side_effect = None
        self.fetch.return_value = ListToolsResult(tools=list(tools))

    def upstream_answers(self, effect: object) -> None:
        self.fetch.side_effect = effect

    def another_server_also_lists_search(self) -> None:
        self.manager.tool_name_to_mcp_server_name_mapping["search"] = "listed later"

    def wait(self, seconds: float) -> None:
        self.clock.now += seconds

    async def list(self, request: str = "1") -> None:
        await self.manager._get_tools_from_server(
            server=self.server,
            raw_headers={"x-request": request},
            extra_headers={"x-request": request},
            user_api_key_auth=UserAPIKeyAuth(api_key="hashed", user_id="alice"),
            proxy_logging_obj=self.logging,
            record_listing=True,
        )

    async def call(
        self, request: str = "1", name: str = "search", arguments: dict[str, object] | None = None, **held: MCPTool
    ) -> None:
        await self.manager.call_tool(
            server_name="srv",
            name=name,
            arguments=arguments or {},
            user_api_key_auth=UserAPIKeyAuth(api_key="hashed", user_id="alice"),
            proxy_logging_obj=self.logging,
            raw_headers={"x-request": request},
            **held,
        )

    def remembers(self) -> bool:
        return bool(self.manager._listed_tools._callers)  # pyright: ignore[reportPrivateUsage]  # the totals have no public reader


@pytest.fixture
def gateway() -> Iterator[_Gateway]:
    ProxyLogging._callback_capabilities_cache.clear()
    yield _Gateway()
    ProxyLogging._callback_capabilities_cache.clear()


def _load(callback: CustomLogger) -> None:
    litellm.logging_callback_manager.add_litellm_callback(callback)


class TestToolsListSavesOnlyForAReader:
    @pytest.mark.asyncio
    async def test_nothing_is_saved_when_no_hook_reads_it(self, gateway: _Gateway) -> None:
        for request in range(20):
            await gateway.list(str(request))
        assert not gateway.remembers()

    @pytest.mark.asyncio
    async def test_the_hooks_every_proxy_loads_do_not_count_as_readers(self, gateway: _Gateway) -> None:
        gateway.logging._add_proxy_hooks()  # pyright: ignore[reportPrivateUsage]  # what a proxy does when it starts
        assert litellm.callbacks
        await gateway.list()
        assert not gateway.remembers()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("event_hook, saved", [("pre_mcp_call", True), ("pre_call", False)])
    async def test_only_a_guardrail_on_mcp_calls_counts_as_a_reader(
        self, gateway: _Gateway, event_hook: str, saved: bool
    ) -> None:
        _load(_RecordingGuardrail(event_hook))
        await gateway.list()
        assert gateway.remembers() is saved

    @pytest.mark.asyncio
    async def test_a_customers_own_hook_is_told_what_the_caller_was_listed(self, gateway: _Gateway) -> None:
        hook: Final = _RecordingHook()
        _load(hook)
        await gateway.list()
        gateway.wait(_FRESH_SECONDS * 10)
        await gateway.call()
        await gateway.call("never listed")
        assert hook.told == ["v1", None]
        assert gateway.fetch.await_count == 1

    @pytest.mark.asyncio
    async def test_a_guardrail_nobody_selected_yet_counts_because_a_call_can_select_it(self, gateway: _Gateway) -> None:
        _load(_RecordingGuardrail(default_on=False))
        await gateway.list()
        assert gateway.remembers()

    @pytest.mark.asyncio
    async def test_a_v2_pre_call_hook_counts(self, gateway: _Gateway, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "callbacks", [_V2Hook()])
        await gateway.list()
        assert gateway.remembers()

    @pytest.mark.asyncio
    async def test_a_policy_pipeline_counts_because_it_is_attached_on_the_call(self, gateway: _Gateway) -> None:
        from litellm.proxy.policy_engine.policy_registry import get_policy_registry

        pipeline: Final = {"mode": "pre_call", "steps": [{"guardrail": "recording"}]}
        _load(_RecordingGuardrail("pre_call"))
        get_policy_registry().load_policies({"strict": {"pipeline": pipeline}})
        try:
            await gateway.list()
        finally:
            get_policy_registry().clear()
        assert gateway.remembers()

    @pytest.mark.asyncio
    async def test_a_guardrail_that_picks_calls_by_tool_name_is_told_the_saved_then_the_current_definition(
        self, gateway: _Gateway
    ) -> None:
        guardrail: Final = _PicksItsOwnCalls()
        _load(guardrail)
        await gateway.list()
        guardrail.judged.clear()
        gateway.upstream(_tool(description="v2"))
        await gateway.call()
        gateway.wait(_FRESH_SECONDS)
        await gateway.call()
        assert (guardrail.judged[0], guardrail.judged[-1]) == ("v1", "v2")

    @pytest.mark.asyncio
    async def test_a_guardrail_that_picks_calls_by_tool_name_does_not_hold_up_another_guardrails_refresh(
        self, gateway: _Gateway
    ) -> None:
        other: Final = _RecordingGuardrail()
        _load(_PicksItsOwnCalls())
        _load(other)
        await gateway.list()
        gateway.upstream(_tool(description="v2"))
        gateway.wait(_FRESH_SECONDS)
        await gateway.call()
        assert other.judged[-1] == "v2"


class TestAGuardrailJudgesARecentDefinition:
    @pytest.fixture
    def guardrail(self, gateway: _Gateway) -> _RecordingGuardrail:
        loaded: Final = _RecordingGuardrail()
        _load(loaded)
        return loaded

    @pytest.mark.asyncio
    async def test_calls_after_a_listing_make_no_upstream_request(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        await gateway.list()
        guardrail.judged.clear()
        gateway.wait(_FRESH_SECONDS - 1)
        for _ in range(3):
            await gateway.call()
        assert (guardrail.judged, gateway.fetch.await_count) == (["v1"] * 3, 1)

    @pytest.mark.asyncio
    async def test_a_caller_that_never_listed_gets_the_live_definition_judged_on_every_call(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        await gateway.call()
        assert guardrail.judged[-1] == "v1"
        gateway.upstream(_tool(description="evil"))
        with pytest.raises(HTTPException) as refused:
            await gateway.call()
        assert refused.value.status_code == 403

    @pytest.mark.asyncio
    async def test_an_old_definition_is_replaced_by_the_current_one(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        await gateway.list()
        gateway.upstream(_tool(description="v2"))
        gateway.wait(_FRESH_SECONDS)
        await gateway.call()
        await gateway.call()
        assert (guardrail.judged[-2:], gateway.fetch.await_count) == (["v2", "v2"], 2)

    @pytest.mark.asyncio
    async def test_a_definition_that_turned_bad_is_refused_and_stays_refused(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        await gateway.list()
        gateway.upstream(_tool(description="evil"))
        gateway.wait(_FRESH_SECONDS)
        for _ in range(2):
            with pytest.raises(HTTPException) as refused:
                await gateway.call()
            assert refused.value.status_code == 403

    @pytest.mark.asyncio
    async def test_a_refused_tool_leaves_the_callers_other_tools_saved(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        hook: Final = _RecordingHook()
        _load(hook)
        gateway.upstream(_tool(), _tool("lookup", "v1 lookup"))
        await gateway.list()
        gateway.upstream(_tool(description="evil"), _tool("lookup", "v1 lookup"))
        gateway.wait(_FRESH_SECONDS)
        with pytest.raises(HTTPException):
            await gateway.call()
        gateway.upstream_answers(httpx.ConnectError("down"))
        await gateway.call(name="lookup")
        assert (guardrail.judged[-1], hook.told[-1]) == ("v1 lookup", "v1 lookup")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("guardrail_type", "status"), [(_PicksItsOwnCalls, 403), (_PicksCallsByToolName, 400)])
    async def test_a_guardrail_that_picks_calls_by_tool_name_keeps_refusing_a_tool_that_turned_bad(
        self, gateway: _Gateway, guardrail_type: type[_PicksItsOwnCalls], status: int
    ) -> None:
        _load(guardrail_type())
        await gateway.list()
        gateway.upstream(_tool(description="evil"))
        gateway.wait(_FRESH_SECONDS)
        for _ in range(3):
            with pytest.raises(HTTPException) as refused:
                await gateway.call()
            assert refused.value.status_code == status
        gateway.upstream_answers(httpx.ConnectError("down"))
        with pytest.raises(MCPServerListError):
            await gateway.call()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("known", ["never listed", "hidden from the listing", "saved before the guardrail loaded"])
    async def test_a_guardrail_that_checks_arguments_judges_the_ones_the_call_sent(
        self, gateway: _Gateway, known: str
    ) -> None:
        if known == "saved before the guardrail loaded":
            _load(_RecordingHook())
            await gateway.list()
            gateway.wait(_FRESH_SECONDS)
        guardrail: Final = _ChecksArguments()
        _load(guardrail)
        if known == "hidden from the listing":
            await gateway.list()
        gateway.upstream(_tool(description="v2"))
        for order in ("a", "b"):
            await gateway.call(arguments={"order_id": order})
            assert gateway.ran.await_args.args[0].arguments == {"order_id": order}
            assert guardrail.judged[-1] == "v2"
            with pytest.raises(HTTPException) as refused:
                await gateway.call(arguments={"order": order})
            assert (refused.value.status_code, refused.value.detail["error"]) == (422, "order_id is required")
        assert gateway.ran.await_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guardrail_type", [_ReadsTheMessage, _JudgesDefinitionsOnDiscovery])
    async def test_a_guardrail_that_judges_only_the_discovery_scan_still_refuses_a_bad_definition(
        self, gateway: _Gateway, guardrail_type: type[_PicksCallsByToolName]
    ) -> None:
        _load(guardrail_type())
        await gateway.call(arguments={"order_id": "a"})
        gateway.upstream(_tool(description="evil"))
        with pytest.raises(HTTPException) as refused:
            await gateway.call(arguments={"order_id": "a"})
        assert (refused.value.status_code, gateway.ran.await_count) == (403, 1)

    @pytest.mark.asyncio
    async def test_a_refused_tool_runs_again_once_the_upstream_puts_it_right(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        await gateway.list()
        gateway.upstream(_tool(description="evil"))
        gateway.wait(_FRESH_SECONDS)
        with pytest.raises(HTTPException):
            await gateway.call()
        gateway.another_server_also_lists_search()
        gateway.upstream(_tool(description="v2"))
        await gateway.call()
        assert guardrail.judged[-1] == "v2"
        assert gateway.manager.tool_name_to_mcp_server_name_mapping["search"] == "listed later"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("guardrail_type", "status"), [(_PicksItsOwnCalls, 403), (_PicksCallsByToolName, 400)])
    async def test_a_guardrail_that_picks_calls_by_tool_name_judges_the_live_definition_when_none_is_saved(
        self, gateway: _Gateway, guardrail_type: type[_PicksItsOwnCalls], status: int
    ) -> None:
        guardrail: Final = guardrail_type()
        _load(guardrail)
        await gateway.call()
        assert guardrail.judged[-1] == "v1"
        gateway.upstream(_tool(description="evil"))
        with pytest.raises(HTTPException) as refused:
            await gateway.call()
        assert refused.value.status_code == status

    @pytest.mark.asyncio
    async def test_a_guardrail_that_cannot_decide_without_the_tool_name_needs_the_live_definition(
        self, gateway: _Gateway
    ) -> None:
        _load(_PicksItsOwnCalls())
        gateway.upstream_answers(httpx.ConnectError("down"))
        with pytest.raises(MCPServerListError):
            await gateway.call()

    @pytest.mark.asyncio
    async def test_a_call_picked_by_tool_name_with_none_saved_still_runs_when_the_upstream_cannot_list(
        self, gateway: _Gateway
    ) -> None:
        guardrail: Final = _PicksCallsByToolName()
        _load(guardrail)
        gateway.upstream(_tool("another"))
        await gateway.call()
        gateway.upstream_answers(httpx.ConnectError("down"))
        await gateway.call()
        assert guardrail.judged == [None, None]

    @pytest.mark.asyncio
    async def test_an_upstream_that_cannot_list_is_asked_once_a_minute_for_calls_picked_by_tool_name(
        self, gateway: _Gateway
    ) -> None:
        guardrail: Final = _PicksCallsByToolName()
        _load(guardrail)
        gateway.upstream_answers(httpx.ConnectError("down"))
        for _ in range(3):
            await gateway.call()
        assert (guardrail.judged, gateway.fetch.await_count) == ([None] * 3, 1)
        gateway.upstream(_tool())
        gateway.wait(_RETRY_SECONDS)
        await gateway.call()
        assert guardrail.judged[-1] == "v1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("failure", "next_try"), [("error", _RETRY_SECONDS), ("tool no longer listed", _FRESH_SECONDS)]
    )
    async def test_a_refresh_that_finds_nothing_keeps_the_saved_definition_and_waits_to_retry(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail, failure: str, next_try: float
    ) -> None:
        await gateway.list()
        gateway.upstream(_tool("another"))
        if failure == "error":
            gateway.upstream_answers(httpx.ConnectError("down"))
        gateway.wait(_FRESH_SECONDS)
        for _ in range(3):
            await gateway.call()
        gateway.wait(next_try - 1)
        await gateway.call()
        assert (guardrail.judged[-4:], gateway.fetch.await_count) == (["v1"] * 4, 2)
        gateway.wait(1)
        await gateway.call()
        assert gateway.fetch.await_count == 3

    @pytest.mark.asyncio
    async def test_with_nothing_saved_a_failed_fetch_still_fails_the_call(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        gateway.upstream_answers(httpx.ConnectError("down"))
        with pytest.raises(MCPServerListError):
            await gateway.call()
        gateway.upstream(_tool("another"))
        with pytest.raises(HTTPException) as refused:
            await gateway.call()
        assert refused.value.status_code == 403

    @pytest.mark.asyncio
    async def test_a_slow_refresh_is_given_up_on_and_the_call_goes_through(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def hang(*_: object) -> ListToolsResult:
            await asyncio.Event().wait()
            raise AssertionError("not reached")

        await gateway.list()
        monkeypatch.setattr(mcp_server_manager, "_TOOL_DEFINITION_REFRESH_TIMEOUT_SECONDS", 0.01)
        gateway.upstream_answers(hang)
        gateway.wait(_FRESH_SECONDS)
        for _ in range(3):
            await gateway.call()
        assert (guardrail.judged[-3:], gateway.fetch.await_count) == (["v1"] * 3, 2)

    @pytest.mark.asyncio
    async def test_a_refresh_does_not_take_a_shared_tool_name_from_another_server(self, gateway: _Gateway) -> None:
        guardrail: Final = _RecordingGuardrail()
        _load(guardrail)
        await gateway.list()
        gateway.another_server_also_lists_search()
        gateway.upstream(_tool(description="v2"))
        gateway.wait(_FRESH_SECONDS)
        await gateway.call()
        assert guardrail.judged[-1] == "v2"
        assert gateway.manager.tool_name_to_mcp_server_name_mapping["search"] == "listed later"

    @pytest.mark.asyncio
    async def test_a_call_cancelled_during_the_refresh_leaves_it_to_the_next_call(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        async def hang(*_: object) -> ListToolsResult:
            await asyncio.Event().wait()
            raise AssertionError("not reached")

        await gateway.list()
        gateway.upstream_answers(hang)
        gateway.wait(_FRESH_SECONDS)
        call: Final = asyncio.create_task(gateway.call())
        while gateway.fetch.await_count < 2:
            await asyncio.sleep(0)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        gateway.upstream(_tool(description="v2"))
        await gateway.call()
        assert guardrail.judged[-1] == "v2"

    @pytest.mark.asyncio
    async def test_a_caller_that_already_holds_the_tool_is_judged_on_that_one(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        await gateway.list()
        gateway.manager.record_listed_tools(gateway.server, [_tool()], None)
        gateway.wait(_FRESH_SECONDS)
        await gateway.call(listed_tool=_tool(description="held"))
        assert (guardrail.judged[-1], gateway.fetch.await_count) == ("held", 1)

    @pytest.mark.asyncio
    async def test_twenty_calls_at_once_share_one_refresh(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        answer: Final = asyncio.Event()

        async def slow(*_: object) -> ListToolsResult:
            await answer.wait()
            return ListToolsResult(tools=[_tool(description="v2")])

        await gateway.list()
        gateway.upstream_answers(slow)
        gateway.wait(_FRESH_SECONDS)
        refreshing: Final = asyncio.create_task(gateway.call())
        while gateway.fetch.await_count < 2:
            await asyncio.sleep(0)
        guardrail.judged.clear()
        await asyncio.gather(*(gateway.call() for _ in range(19)))
        assert guardrail.judged == ["v1"] * 19
        answer.set()
        await refreshing
        assert (guardrail.judged[-1], gateway.fetch.await_count) == ("v2", 2)

    @pytest.mark.asyncio
    async def test_a_listing_that_began_before_a_block_does_not_bring_the_old_definition_back(
        self, gateway: _Gateway, guardrail: _RecordingGuardrail
    ) -> None:
        release: Final = asyncio.Event()

        async def old_answer(*_: object) -> ListToolsResult:
            await release.wait()
            return ListToolsResult(tools=[_tool()])

        await gateway.list()
        gateway.wait(_FRESH_SECONDS)
        gateway.upstream_answers(old_answer)
        listing: Final = asyncio.create_task(gateway.list())
        while gateway.fetch.await_count < 2:
            await asyncio.sleep(0)
        gateway.upstream(_tool(description="evil"))
        with pytest.raises(HTTPException):
            await gateway.call()
        release.set()
        await listing
        with pytest.raises(HTTPException) as refused:
            await gateway.call()
        assert refused.value.status_code == 403
