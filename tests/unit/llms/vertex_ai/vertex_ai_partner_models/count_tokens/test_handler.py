import asyncio
import itertools
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import (
    CountTokensEndpoints,
    count_input_tokens,
    count_tokens_headers,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
    ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
)

_HISTORY: Final = ({"role": "user", "content": "Hello"},)


@pytest.mark.parametrize(
    "request_data",
    [
        {"messages": [{"role": "assistant", "content": [{"type": "compaction", "content": "so far", "signature": "sig"}]}]},
        {"messages": list(_HISTORY), "compaction": {"type": "summarize"}},
    ],
    ids=["signed_compaction_block", "compaction_param"],
)
def test_count_tokens_on_a_compaction_request_sends_the_compact_beta(request_data: dict[str, object]) -> None:
    assert count_tokens_headers("token", request_data) == {
        "Authorization": "Bearer token",
        "anthropic-beta": "compact-2026-09-04",
    }


@pytest.mark.parametrize(
    "request_data",
    [
        {"messages": list(_HISTORY)},
        {"messages": [{"role": "assistant", "content": [{"type": "compaction", "content": "so far", "signature": ""}]}]},
    ],
    ids=["plain", "unsigned_compaction_block"],
)
def test_count_tokens_without_compaction_sends_no_beta(request_data: dict[str, object]) -> None:
    assert count_tokens_headers("token", request_data) == {"Authorization": "Bearer token"}


_TOOL_ADDITION: Final = {
    "role": "system",
    "content": [{"type": "tool_addition", "tool": {"type": "tool_reference", "name": "ping"}}],
}


@pytest.mark.parametrize(
    ("request_data", "expected_beta"),
    [
        ({"messages": [*_HISTORY, _TOOL_ADDITION]}, "mid-conversation-tool-changes-2026-07-01"),
        (
            {"messages": [*_HISTORY, _TOOL_ADDITION], "compaction": {"type": "summarize"}},
            "compact-2026-09-04,mid-conversation-tool-changes-2026-07-01",
        ),
    ],
    ids=["tool_addition", "tool_addition_with_compaction"],
)
def test_count_tokens_on_a_tool_change_request_sends_the_tool_change_beta(
    request_data: dict[str, object], expected_beta: str
) -> None:
    assert count_tokens_headers("token", request_data) == {
        "Authorization": "Bearer token",
        "anthropic-beta": expected_beta,
    }


@pytest.mark.parametrize(
    ("thinking", "expected_beta"),
    [
        ({"type": "adaptive", "display": "updates"}, ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER),
        (
            {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
            ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
        ),
    ],
    ids=["display_updates", "block_binding"],
)
def test_count_tokens_with_a_beta_thinking_field_sends_the_beta_vertex_inference_sends(
    thinking: dict[str, object], expected_beta: str
) -> None:
    assert count_tokens_headers("token", {"messages": list(_HISTORY), "thinking": thinking}) == {
        "Authorization": "Bearer token",
        "anthropic-beta": expected_beta,
    }



_SERVER_TOOL_TOKENS: Final = {"claude-haiku-5-5": 1000, "claude-opus-5-5": 2000}
_DEFERRED_SERVER_TOOL_TOKENS: Final = {"claude-haiku-5-5": 600, "claude-opus-5-5": 700}
_WEB_SEARCH: Final = {"type": "web_search_20250305", "name": "web_search", "max_uses": 1}
_UNRELEASED_WEB_SEARCH: Final = {**_WEB_SEARCH, "type": "web_search_20990101"}
_DEFERRED_WEB_SEARCH: Final = {**_WEB_SEARCH, "defer_loading": True}
_TOOL_SEARCH: Final = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
_WEATHER: Final = {"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}
_PROMPT: Final = [{"role": "user", "content": "Say hi in one word."}]
_FAILED_INFERENCE_STATUSES: Final = {"fail": 503, "throttle": 429, "unauthorized": 401, "refuse": 400}
_BODY: Final = TypeAdapter(dict[str, JsonValue])
_TOOLS: Final = TypeAdapter(list[dict[str, JsonValue]])
_JSON_LIST: Final = TypeAdapter(list[JsonValue])
_VERTEX_ERROR: Final = TypeAdapter(dict[str, dict[str, str]])
_MESSAGES: Final = TypeAdapter(list[dict[str, JsonValue]])
_REPLAYED_SEARCH: Final = [
    {"role": "user", "content": "Who won the match last night?"},
    {
        "role": "assistant",
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {"query": "match result"}},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01",
                "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"},
            },
            {"type": "text", "text": "Search is unavailable right now."},
        ],
    },
    {"role": "user", "content": "Try again."},
]


def _is_server_tool(tool: Mapping[str, JsonValue]) -> bool:
    return str(tool.get("type", "")).startswith("web_search_")


def _is_deferred(tool: Mapping[str, JsonValue]) -> bool:
    return tool.get("defer_loading") is True


def _tool_tokens(model: str, tool: Mapping[str, JsonValue]) -> int:
    if _is_server_tool(tool):
        return (_DEFERRED_SERVER_TOOL_TOKENS if _is_deferred(tool) else _SERVER_TOOL_TOKENS)[model]
    return 0 if _is_deferred(tool) else len(json.dumps(tool))


def _input_tokens(model: str, body: Mapping[str, JsonValue]) -> int:
    return (
        len(json.dumps(body["messages"]))
        + sum(_tool_tokens(model, tool) for tool in _TOOLS.validate_python(body.get("tools", [])))
        + (len(json.dumps(body["tool_choice"])) if "tool_choice" in body else 0)
    )


def _blocks(message: Mapping[str, JsonValue]) -> list[JsonValue]:
    content: Final = message.get("content")
    return content if isinstance(content, list) else []


def _replayed_server_tool_names(body: Mapping[str, JsonValue]) -> frozenset[str]:
    blocks: Final = itertools.chain.from_iterable(map(_blocks, _MESSAGES.validate_python(body["messages"])))
    return frozenset(
        str(block.get("name")) for block in blocks if isinstance(block, dict) and block.get("type") == "server_tool_use"
    )


def _unknown_server_tool_refusal(body: Mapping[str, JsonValue]) -> str | None:
    tools: Final = _TOOLS.validate_python(body.get("tools", []))
    unknown: Final = next(
        (
            (index, tool["type"])
            for index, tool in enumerate(tools)
            if _is_server_tool(tool) and tool["type"] != _WEB_SEARCH["type"]
        ),
        None,
    )
    return None if unknown is None else f"tools.{unknown[0]}: Input tag '{unknown[1]}' does not match"


def _all_deferred_refusal(body: Mapping[str, JsonValue]) -> str | None:
    tools: Final = _TOOLS.validate_python(body.get("tools", []))
    if tools and all(map(_is_deferred, tools)):
        return "At least one tool must have defer_loading=false. All tools cannot be deferred."
    return None


def _count_refusal(body: Mapping[str, JsonValue]) -> str | None:
    if not all(isinstance(tool, dict) for tool in _JSON_LIST.validate_python(body.get("tools", []))):
        return "tools: Input should be a valid dictionary"
    tools: Final = _TOOLS.validate_python(body.get("tools", []))
    if _all_deferred_refusal(body) is not None:
        return _all_deferred_refusal(body)
    if any(map(_is_server_tool, tools)):
        return "Server tools are not supported in the count_tokens endpoint"
    client_tool_names: Final = frozenset(str(tool.get("name")) for tool in tools)
    if _replayed_server_tool_names(body) & client_tool_names:
        return "server_tool_use block references a tool that is not defined in tools as a server tool"
    tool_choice: Final = body.get("tool_choice")
    forced: Final = tool_choice.get("name") if isinstance(tool_choice, dict) else None
    if forced is not None and forced not in {tool.get("name") for tool in tools}:
        return f"tool_choice names unknown tool {forced}"
    return None


class FakeVertexClaude:
    def __init__(
        self,
        inference_faults: tuple[Literal["hold", "fail", "throttle", "unauthorized", "refuse"], ...] = (),
        denied_tokens: frozenset[str] = frozenset(),
        uncounted_hosts: frozenset[str] = frozenset(),
    ) -> None:
        self.inference_faults: Final = inference_faults
        self.denied_tokens: Final = denied_tokens
        self.uncounted_hosts: Final = uncounted_hosts
        self.held_inference_released: Final = asyncio.Event()
        self.inference_models: tuple[str, ...] = ()
        self.requested_urls: tuple[str, ...] = ()
        self.client: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(self._answer)))

    async def _answer(self, request: httpx.Request) -> httpx.Response:
        url: Final = str(request.url)
        body: Final = _BODY.validate_python(json.loads(request.content))
        self.requested_urls = (*self.requested_urls, url)
        if request.headers["authorization"].removeprefix("Bearer ") in self.denied_tokens:
            return httpx.Response(403, json={"error": {"message": "denied"}}, request=request)
        if url.endswith("/count-tokens:rawPredict") and request.url.host in self.uncounted_hosts:
            return httpx.Response(400, json={"error": {"message": "not servable in region"}}, request=request)
        if url.endswith("/count-tokens:rawPredict"):
            refusal: Final = _count_refusal(body)
            if refusal is not None:
                return httpx.Response(400, json={"error": {"message": refusal}}, request=request)
            return httpx.Response(200, json={"input_tokens": _input_tokens(str(body["model"]), body)}, request=request)
        model: Final = url.rsplit("/", 1)[-1].removesuffix(":rawPredict")
        fault: Final = dict(enumerate(self.inference_faults)).get(len(self.inference_models))
        self.inference_models = (*self.inference_models, model)
        if fault == "hold":
            await self.held_inference_released.wait()
        if fault in _FAILED_INFERENCE_STATUSES:
            return httpx.Response(
                _FAILED_INFERENCE_STATUSES[fault], json={"error": {"message": fault}}, request=request
            )
        inference_refusal: Final = _unknown_server_tool_refusal(body) or _all_deferred_refusal(body)
        if inference_refusal is not None:
            return httpx.Response(400, json={"error": {"message": inference_refusal}}, request=request)
        return httpx.Response(200, json={"usage": {"input_tokens": _input_tokens(model, body)}}, request=request)


@dataclass(frozen=True, slots=True)
class _Caches:
    measured: InMemoryCache = field(default_factory=InMemoryCache)
    probes: InMemoryCache = field(default_factory=InMemoryCache)


async def _count(
    vertex: FakeVertexClaude,
    model: str,
    body: Mapping[str, JsonValue],
    cache: _Caches,
    clock: Callable[[], float] = time.monotonic,
    access_token: str = "token",
    credentials: str | None = None,
    count_host: str = "vertex.test",
) -> int:
    return await count_input_tokens(
        client=vertex.client,
        endpoints=CountTokensEndpoints(
            count_url=f"https://{count_host}/v1/publishers/anthropic/models/count-tokens:rawPredict",
            inference_url=f"https://vertex.test/v1/publishers/anthropic/models/{model}:rawPredict",
        ),
        access_token=access_token,
        credentials=credentials,
        request_data={"model": model, **body},
        model=model,
        drop_params=None,
        server_tool_overheads=cache.measured,
        server_tool_probes=cache.probes,
        clock=clock,
    )


@pytest.mark.parametrize("model", sorted(_SERVER_TOOL_TOKENS))
@pytest.mark.parametrize(
    "body",
    [
        {"messages": _PROMPT, "tools": [_WEB_SEARCH]},
        {"messages": _PROMPT, "tools": [_WEATHER, _WEB_SEARCH], "tool_choice": {"type": "tool", "name": "web_search"}},
        {"system": "Be terse.", "messages": _PROMPT, "tools": [_WEB_SEARCH, _WEATHER], "tool_choice": {"type": "auto"}},
        {"messages": _REPLAYED_SEARCH, "tools": [_WEB_SEARCH]},
        {"messages": _PROMPT, "tools": [_WEATHER, _DEFERRED_WEB_SEARCH]},
        {
            "messages": _PROMPT,
            "tools": [_WEATHER, _DEFERRED_WEB_SEARCH],
            "tool_choice": {"type": "tool", "name": "web_search"},
        },
        {"messages": _PROMPT, "tools": [_TOOL_SEARCH, _DEFERRED_WEB_SEARCH, {**_WEATHER, "defer_loading": True}]},
    ],
    ids=[
        "web_search_only",
        "forced_web_search_beside_a_client_tool",
        "system_and_auto_choice",
        "replayed_search_turn",
        "deferred_web_search_beside_a_client_tool",
        "forced_deferred_web_search",
        "deferred_web_search_beside_tool_search",
    ],
)
async def test_count_with_the_web_search_server_tool_matches_what_vertex_inference_bills(
    model: str, body: dict[str, JsonValue]
) -> None:
    assert await _count(FakeVertexClaude(), model, body, _Caches()) == _input_tokens(model, body)


@pytest.mark.parametrize("model", sorted(_SERVER_TOOL_TOKENS))
@pytest.mark.parametrize(
    "tool_choice", [{}, {"tool_choice": {"type": "tool", "name": "web_search"}}], ids=["auto", "forced"]
)
async def test_web_search_deferred_inside_custom_counts_what_inference_bills_after_hoisting_it(
    model: str, tool_choice: dict[str, JsonValue]
) -> None:
    wrapped: Final = {"messages": _PROMPT, "tools": [_WEATHER, {**_WEB_SEARCH, "custom": {"defer_loading": True}}]}
    hoisted: Final = {"messages": _PROMPT, "tools": [_WEATHER, _DEFERRED_WEB_SEARCH]}
    assert await _count(FakeVertexClaude(), model, {**wrapped, **tool_choice}, _Caches()) == _input_tokens(
        model, {**hoisted, **tool_choice}
    )


async def test_web_search_overhead_is_probed_once_per_model() -> None:
    vertex: Final = FakeVertexClaude()
    cache: Final = _Caches()
    longer: Final = {"messages": [*_PROMPT, {"role": "assistant", "content": "Hi."}, *_PROMPT], "tools": [_WEB_SEARCH]}
    counts: Final = (
        await _count(vertex, "claude-haiku-5-5", {"messages": _PROMPT, "tools": [_WEB_SEARCH]}, cache),
        await _count(vertex, "claude-haiku-5-5", longer, cache),
        await _count(vertex, "claude-opus-5-5", longer, cache),
    )
    assert counts == (
        _input_tokens("claude-haiku-5-5", {"messages": _PROMPT, "tools": [_WEB_SEARCH]}),
        _input_tokens("claude-haiku-5-5", longer),
        _input_tokens("claude-opus-5-5", longer),
    )
    assert vertex.inference_models == ("claude-haiku-5-5", "claude-opus-5-5")


async def test_count_without_a_server_tool_bills_no_inference() -> None:
    vertex: Final = FakeVertexClaude()
    body: Final = {"messages": _PROMPT, "tools": [_WEATHER]}
    assert await _count(vertex, "claude-haiku-5-5", body, _Caches()) == _input_tokens("claude-haiku-5-5", body)
    assert vertex.inference_models == ()


async def _refusal(count: Awaitable[int]) -> tuple[int, str]:
    with pytest.raises(httpx.HTTPStatusError) as refused:
        await count
    return refused.value.response.status_code, _VERTEX_ERROR.validate_json(refused.value.response.text)["error"]["message"]


async def test_count_surfaces_the_vertex_refusal_of_a_malformed_tool_beside_web_search() -> None:
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH, "get_weather"]}
    status_code, message = await _refusal(_count(FakeVertexClaude(), "claude-haiku-5-5", body, _Caches()))
    assert (status_code, "valid dictionary" in message) == (400, True)


async def test_count_surfaces_the_vertex_refusal_of_only_deferred_tools_like_inference() -> None:
    body: Final = {"messages": _PROMPT, "tools": [{**_WEATHER, "defer_loading": True}, _DEFERRED_WEB_SEARCH]}
    status_code, message = await _refusal(_count(FakeVertexClaude(), "claude-haiku-5-5", body, _Caches()))
    assert (status_code, "cannot be deferred" in message) == (400, True)


async def test_a_web_search_tool_vertex_refuses_is_reported_at_the_index_each_caller_sent() -> None:
    vertex: Final = FakeVertexClaude()
    caches: Final = _Caches()
    refusals: Final = [
        await _refusal(_count(vertex, "claude-haiku-5-5", {"messages": _PROMPT, "tools": tools}, caches))
        for tools in ([_UNRELEASED_WEB_SEARCH], [_WEATHER, _UNRELEASED_WEB_SEARCH])
    ]
    assert [(status_code, message.split(":")[0]) for status_code, message in refusals] == [
        (400, "tools.0"),
        (400, "tools.1"),
    ]


async def test_a_measurement_made_at_one_tool_position_serves_counts_at_another() -> None:
    vertex: Final = FakeVertexClaude()
    caches: Final = _Caches()
    bodies: Final = [{"messages": _PROMPT, "tools": tools} for tools in ([_WEB_SEARCH], [_WEATHER, _WEB_SEARCH])]
    assert [await _count(vertex, "claude-haiku-5-5", body, caches) for body in bodies] == [
        _input_tokens("claude-haiku-5-5", body) for body in bodies
    ]
    assert vertex.inference_models == ("claude-haiku-5-5",)


async def test_a_web_search_tool_inference_refuses_costs_one_count_and_one_inference_call() -> None:
    vertex: Final = FakeVertexClaude()
    body: Final = {"messages": _PROMPT, "tools": [_UNRELEASED_WEB_SEARCH]}
    await _refusal(_count(vertex, "claude-haiku-5-5", body, _Caches()))
    assert [url.rsplit("/", 1)[-1] for url in vertex.requested_urls] == [
        "count-tokens:rawPredict",
        "claude-haiku-5-5:rawPredict",
    ]


async def test_a_count_vertex_refuses_bills_no_inference() -> None:
    vertex: Final = FakeVertexClaude(uncounted_hosts=frozenset({"vertex.test"}))
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    assert await _refusal(_count(vertex, "claude-haiku-5-5", body, _Caches())) == (400, "not servable in region")
    assert vertex.inference_models == ()


async def test_refused_web_search_versions_never_evict_a_finished_measurement() -> None:
    vertex: Final = FakeVertexClaude()
    caches: Final = _Caches(InMemoryCache(max_size_in_memory=1), InMemoryCache(max_size_in_memory=1))
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    expected: Final = _input_tokens("claude-haiku-5-5", body)
    first: Final = await _count(vertex, "claude-haiku-5-5", body, caches)
    refusals: Final = [
        await _refusal(
            _count(vertex, "claude-haiku-5-5", {"messages": _PROMPT, "tools": [tool]}, caches)
        )
        for tool in (_UNRELEASED_WEB_SEARCH, {**_WEB_SEARCH, "type": "web_search_20990102"})
    ]
    again: Final = await _count(vertex, "claude-haiku-5-5", body, caches)
    assert (first, [status for status, _ in refusals], again) == (expected, [400, 400], expected)
    assert len(vertex.inference_models) == 3


async def test_deferred_and_loaded_web_search_are_each_probed() -> None:
    vertex: Final = FakeVertexClaude()
    cache: Final = _Caches()
    loaded: Final = {"messages": _PROMPT, "tools": [_WEATHER, _WEB_SEARCH]}
    deferred: Final = {"messages": _PROMPT, "tools": [_WEATHER, _DEFERRED_WEB_SEARCH]}
    assert (
        await _count(vertex, "claude-haiku-5-5", loaded, cache),
        await _count(vertex, "claude-haiku-5-5", deferred, cache),
    ) == (_input_tokens("claude-haiku-5-5", loaded), _input_tokens("claude-haiku-5-5", deferred))
    assert vertex.inference_models == ("claude-haiku-5-5", "claude-haiku-5-5")


async def test_concurrent_cold_counts_share_one_probe() -> None:
    vertex: Final = FakeVertexClaude()
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    counts: Final = await asyncio.gather(*(_count(vertex, "claude-haiku-5-5", body, cache) for _ in range(3)))
    assert counts == [_input_tokens("claude-haiku-5-5", body)] * 3
    assert vertex.inference_models == ("claude-haiku-5-5",)


@pytest.mark.parametrize("fault", ["fail", "throttle", "unauthorized"])
async def test_a_probe_that_failed_for_a_passing_reason_is_run_again_on_the_next_count(
    fault: Literal["fail", "throttle", "unauthorized"],
) -> None:
    vertex: Final = FakeVertexClaude(inference_faults=(fault,))
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    assert await _refusal(_count(vertex, "claude-haiku-5-5", body, cache)) == (
        _FAILED_INFERENCE_STATUSES[fault],
        fault,
    )
    assert await _count(vertex, "claude-haiku-5-5", body, cache) == _input_tokens("claude-haiku-5-5", body)
    assert vertex.inference_models == ("claude-haiku-5-5", "claude-haiku-5-5")


async def test_a_probe_denied_to_one_credential_is_measured_again_for_a_count_with_another() -> None:
    vertex: Final = FakeVertexClaude(denied_tokens=frozenset({"revoked"}))
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    assert await _refusal(_count(vertex, "claude-haiku-5-5", body, cache, access_token="revoked", credentials="revoked.json")) == (403, "denied")
    assert await _count(vertex, "claude-haiku-5-5", body, cache) == _input_tokens("claude-haiku-5-5", body)


async def test_a_probe_refused_by_one_count_region_is_measured_again_for_a_deployment_counting_in_another() -> None:
    vertex: Final = FakeVertexClaude(uncounted_hosts=frozenset({"asia-northeast1.vertex.test"}))
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    assert await _refusal(_count(vertex, "claude-haiku-5-5", body, cache, count_host="asia-northeast1.vertex.test")) == (
        400,
        "not servable in region",
    )
    assert await _count(vertex, "claude-haiku-5-5", body, cache) == _input_tokens("claude-haiku-5-5", body)


async def test_a_measurement_made_with_one_credential_serves_counts_made_with_another() -> None:
    vertex: Final = FakeVertexClaude()
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    counts: Final = [
        await _count(vertex, "claude-haiku-5-5", body, cache, access_token=token, credentials=f"{token}.json")
        for token in ("first", "rotated")
    ]
    assert counts == [_input_tokens("claude-haiku-5-5", body)] * 2
    assert vertex.inference_models == ("claude-haiku-5-5",)


@pytest.mark.parametrize(("seconds_later", "probes"), [(299.0, 1), (300.0, 2)])
async def test_a_refused_probe_answers_every_count_for_five_minutes_before_it_is_run_again(
    seconds_later: float, probes: int
) -> None:
    vertex: Final = FakeVertexClaude(inference_faults=("refuse", "refuse"))
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    assert await _refusal(
        _count(vertex, "claude-haiku-5-5", body, cache, clock=lambda: 1000.0, access_token="minted-first")
    ) == (400, "refuse")
    assert await _refusal(
        _count(vertex, "claude-haiku-5-5", body, cache, clock=lambda: 1000.0 + seconds_later, access_token="minted-next")
    ) == (400, "refuse")
    assert len(vertex.inference_models) == probes


async def test_a_cancelled_count_leaves_the_shared_probe_running_for_the_others() -> None:
    vertex: Final = FakeVertexClaude(inference_faults=("hold",))
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    cancelled: Final = await _hold_a_probe(vertex, body, cache)
    waiting: Final = asyncio.create_task(_count(vertex, "claude-haiku-5-5", body, cache))
    await asyncio.sleep(0)
    cancelled.cancel()
    vertex.held_inference_released.set()
    assert await waiting == _input_tokens("claude-haiku-5-5", body)
    assert cancelled.cancelled()
    assert vertex.inference_models == ("claude-haiku-5-5",)


async def _hold_a_probe(
    vertex: FakeVertexClaude, body: Mapping[str, JsonValue], cache: _Caches
) -> asyncio.Task[int]:
    held: Final = asyncio.create_task(_count(vertex, "claude-haiku-5-5", body, cache))
    while not vertex.inference_models:
        await asyncio.sleep(0)
    return held


def test_a_probe_cancelled_with_its_event_loop_is_run_again() -> None:
    vertex: Final = FakeVertexClaude(inference_faults=("hold",))
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}
    asyncio.run(_hold_a_probe(vertex, body, cache))
    assert asyncio.run(_count(vertex, "claude-haiku-5-5", body, cache)) == _input_tokens("claude-haiku-5-5", body)
    assert vertex.inference_models == ("claude-haiku-5-5", "claude-haiku-5-5")


def test_a_count_on_another_event_loop_runs_its_own_probe() -> None:
    vertex: Final = FakeVertexClaude(inference_faults=("hold",))
    cache: Final = _Caches()
    body: Final = {"messages": _PROMPT, "tools": [_WEB_SEARCH]}

    async def count_beside_a_held_probe() -> int:
        await _hold_a_probe(vertex, body, cache)
        return await asyncio.to_thread(asyncio.run, _count(vertex, "claude-haiku-5-5", body, cache))

    assert asyncio.run(count_beside_a_held_probe()) == _input_tokens("claude-haiku-5-5", body)
    assert vertex.inference_models == ("claude-haiku-5-5", "claude-haiku-5-5")
