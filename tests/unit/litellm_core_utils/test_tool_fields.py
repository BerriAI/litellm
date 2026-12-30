import datetime
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from typing import Final

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import TypeAdapter

import litellm
from litellm import Router
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.tool_fields import (
    _warn_once_about_ignored_drop_params,
    DropPolicy,
    MalformedField,
    resolve_tool_fields,
    tool_params_without_hosted_mcp,
    tools_without_hosted_mcp,
    tools_without_mcp_servers,
)
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager, async_pre_call_deployment_hook, get_optional_params

_GOOD_TOOL: Final = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
_MALFORMED_TOOLS: Final = (
    5,
    "get_weather",
    ["get_weather"],
    {"type": "function"},
    [{"type": "function", "function": {"name": "get_weather", "parameters": "object"}}],
)


@pytest.fixture(autouse=True)
def _fresh_drop_list_warnings() -> Iterator[None]:
    _warn_once_about_ignored_drop_params.cache_clear()
    yield
    _warn_once_about_ignored_drop_params.cache_clear()


def _deployment(name: str, **params: object) -> Mapping[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": "openai/gpt-5.2", "api_key": "sk-test", "mock_response": f"served by {name}", **params},
    }


def _proxy_request(model: str, route: str = "acompletion", **fields: object) -> Mapping[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "weather in Paris?"}],
        "proxy_server_request": {"url": "/v1/chat/completions", "body": {"model": model, **fields}},
        "litellm_logging_obj": Logging(
            model=model,
            messages=[],
            stream=False,
            call_type=route,
            start_time=datetime.datetime.now(),
            litellm_call_id="call-1",
            function_id="fn-1",
        ),
        "num_retries": 0,
        **fields,
    }


@pytest.mark.parametrize("tools", _MALFORMED_TOOLS)
@pytest.mark.asyncio
async def test_malformed_tools_fall_back_to_a_deployment_that_drops_them(tools: object) -> None:
    router: Final = Router(
        model_list=[_deployment("primary"), _deployment("backup", additional_drop_params=["tools"])],
        fallbacks=[{"primary": ["backup"]}],
    )

    response: Final = await router.acompletion(**_proxy_request("primary", tools=tools))

    assert response.choices[0].message.content == "served by backup"


@pytest.mark.asyncio
async def test_fallback_on_unsupported_params_false_keeps_the_400() -> None:
    router: Final = Router(
        model_list=[_deployment("primary"), _deployment("backup", additional_drop_params=["tools"])],
        fallbacks=[{"primary": ["backup"]}],
        fallback_on_unsupported_params=False,
    )

    with pytest.raises(litellm.BadRequestError):
        await router.acompletion(**_proxy_request("primary", tools=5))


@pytest.mark.asyncio
async def test_a_rejected_request_cools_down_no_deployment() -> None:
    cools_on_any_400: Final = {"allowed_fails_policy": {"BadRequestErrorAllowedFails": 0}, "cooldown_time": 120}
    router: Final = Router(
        model_list=[
            {**_deployment("primary"), "model_info": {"id": "primary", **cools_on_any_400}},
            {**_deployment("backup"), "model_info": {"id": "backup", **cools_on_any_400}},
        ],
        fallbacks=[{"primary": ["backup"]}],
    )

    with pytest.raises(litellm.BadRequestError):
        await router.acompletion(**_proxy_request("primary", tools=5))

    primary: Final = await router.acompletion(**_proxy_request("primary"))
    backup: Final = await router.acompletion(**_proxy_request("backup"))
    assert (primary.choices[0].message.content, backup.choices[0].message.content) == (
        "served by primary",
        "served by backup",
    )


@pytest.mark.parametrize("tools", _MALFORMED_TOOLS)
@pytest.mark.parametrize(
    "deployment",
    [_deployment("keeps"), _deployment("keeps", tools=[_GOOD_TOOL])],
    ids=["plain", "with_configured_tools"],
)
@pytest.mark.asyncio
async def test_malformed_tools_answer_400_when_the_served_deployment_keeps_tools(
    tools: object, deployment: Mapping[str, object]
) -> None:
    router: Final = Router(model_list=[deployment])

    with pytest.raises(litellm.BadRequestError) as raised:
        await router.acompletion(**_proxy_request("keeps", tools=tools))

    assert (raised.value.status_code, raised.value.param, raised.value.type) == (
        400,
        "tools",
        "invalid_request_error",
    )


@pytest.mark.parametrize("field", ["tools", "additional_drop_params"])
@pytest.mark.asyncio
async def test_a_request_drop_params_false_overrides_a_deployment_that_drops(field: str) -> None:
    router: Final = Router(model_list=[_deployment("drops", drop_params=True)])

    with pytest.raises(litellm.BadRequestError) as raised:
        await router.acompletion(**_proxy_request("drops", drop_params=False, **{field: 5}))

    assert raised.value.param == field


_MALFORMED_DROP_PARAM_NAMES: Final = (
    7,
    True,
    "temperature",
    {"temperature": True},
    ["temperature", 5],
    ["temperature", None],
)
_CALLS: Final = pytest.mark.parametrize("call", ["acompletion", "aembedding"])


def _embedding_deployment(name: str, **params: object) -> Mapping[str, object]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": "openai/text-embedding-3-large",
            "api_key": "sk-test",
            "mock_response": [0.1, 0.2],
            **params,
        },
    }


def _router(call: str, served: str, *fallbacks: str, **deployment_params: Mapping[str, object]) -> Router:
    build: Final = _embedding_deployment if call == "aembedding" else _deployment
    return Router(
        model_list=[
            {**build(name, **deployment_params.get(name, {})), "model_info": {"id": name}}
            for name in (served, *fallbacks)
        ],
        fallbacks=[{served: list(fallbacks)}] if fallbacks else [],
    )


def _proxy_embedding_request(model: str, **fields: object) -> Mapping[str, object]:
    chat_request: Final = _proxy_request(model, "aembedding", input=["weather in Paris?"], **fields)
    return {key: value for key, value in chat_request.items() if key != "messages"}


async def _served_by(router: Router, call: str, model: str, **fields: object) -> object:
    response: Final = (
        await router.aembedding(**_proxy_embedding_request(model, **fields))
        if call == "aembedding"
        else await router.acompletion(**_proxy_request(model, **fields))
    )
    return response._hidden_params["model_id"]


@pytest.mark.parametrize("additional_drop_params", _MALFORMED_DROP_PARAM_NAMES)
@_CALLS
@pytest.mark.asyncio
async def test_malformed_additional_drop_params_answer_400_naming_the_field(
    call: str, additional_drop_params: object
) -> None:
    router: Final = _router(call, "keeps")

    with pytest.raises(litellm.BadRequestError) as raised:
        await _served_by(router, call, "keeps", additional_drop_params=additional_drop_params)

    assert (raised.value.status_code, raised.value.param, raised.value.type) == (
        400,
        "additional_drop_params",
        "invalid_request_error",
    )
    assert "additional_drop_params must be a list of parameter names" in raised.value.message


@pytest.mark.parametrize("additional_drop_params", _MALFORMED_DROP_PARAM_NAMES)
@_CALLS
@pytest.mark.asyncio
async def test_drop_params_drops_malformed_additional_drop_params_and_serves_the_call(
    call: str, additional_drop_params: object
) -> None:
    router: Final = _router(call, "drops")

    served_by: Final = await _served_by(
        router, call, "drops", drop_params=True, additional_drop_params=additional_drop_params
    )

    assert served_by == "drops"


@pytest.mark.parametrize("additional_drop_params", _MALFORMED_DROP_PARAM_NAMES)
@_CALLS
@pytest.mark.asyncio
async def test_malformed_additional_drop_params_fall_back_to_a_deployment_that_drops_them(
    call: str, additional_drop_params: object
) -> None:
    router: Final = _router(call, "primary", "backup", backup={"drop_params": True})

    served_by: Final = await _served_by(router, call, "primary", additional_drop_params=additional_drop_params)

    assert served_by == "backup"


@pytest.mark.parametrize("additional_drop_params", _MALFORMED_DROP_PARAM_NAMES)
@_CALLS
@pytest.mark.asyncio
async def test_a_deployment_configured_with_a_malformed_drop_list_serves_requests_that_send_none(
    call: str, additional_drop_params: object
) -> None:
    router: Final = _router(call, "configured", configured={"additional_drop_params": additional_drop_params})

    served_by: Final = await _served_by(router, call, "configured")

    assert served_by == "configured"


@pytest.mark.parametrize(
    ("additional_drop_params", "request_fields"),
    [
        (["temperature"], _proxy_request("keeps")),
        ([], _proxy_request("keeps")),
        (None, _proxy_request("keeps")),
        (["temperature"], _proxy_embedding_request("keeps")),
        (7, {key: value for key, value in _proxy_request("sdk").items() if key != "proxy_server_request"}),
    ],
    ids=["names", "empty", "null", "embedding_names", "sdk_call"],
)
@pytest.mark.asyncio
async def test_additional_drop_params_the_check_accepts_reach_the_deployment_untouched(
    additional_drop_params: object, request_fields: Mapping[str, object]
) -> None:
    route: Final = "aembedding" if "input" in request_fields else "acompletion"

    sent: Final = await async_pre_call_deployment_hook(
        {**request_fields, "additional_drop_params": additional_drop_params}, route
    )

    assert sent["additional_drop_params"] is additional_drop_params


async def _sent_and_drop_list_warnings(kwargs: Mapping[str, object]) -> tuple[Mapping[str, object], tuple[str, ...]]:
    records: Final = _Records()
    verbose_logger.addHandler(records)
    try:
        sent: Final = await async_pre_call_deployment_hook(dict(kwargs), "acompletion")
    finally:
        verbose_logger.removeHandler(records)
    return sent, tuple(message for message in records.messages if "additional_drop_params" in message)


def _ignored_warning(shown: str) -> str:
    return (
        f"Ignoring {shown} in the additional_drop_params for model=configured, "
        "which takes a list of parameter names."
    )


@pytest.mark.parametrize(
    ("configured", "shown"),
    [
        (["temperature", 5], "5"),
        (["temperature", None], "None"),
        (("temperature", 5), "5"),
        ([5, "temperature", None], "5, None"),
    ],
    ids=["int_entry", "null_entry", "tuple", "several_entries"],
)
@pytest.mark.asyncio
async def test_a_configured_drop_list_passes_on_only_its_parameter_names_and_warns_about_the_rest(
    configured: object, shown: str
) -> None:
    sent, warnings = await _sent_and_drop_list_warnings(
        {**_proxy_request("configured"), "additional_drop_params": configured}
    )

    assert sent.get("additional_drop_params") == ["temperature"]
    assert warnings == (_ignored_warning(shown),)


@pytest.mark.parametrize(
    ("configured", "shown"), [(7, "7"), (True, "True"), (0.5, "0.5")], ids=["int", "bool", "float"]
)
@pytest.mark.asyncio
async def test_a_configured_drop_list_that_is_a_number_is_left_out_with_a_warning(
    configured: object, shown: str
) -> None:
    sent, warnings = await _sent_and_drop_list_warnings(
        {**_proxy_request("configured"), "additional_drop_params": configured}
    )

    assert "additional_drop_params" not in sent
    assert warnings == (_ignored_warning(shown),)


@pytest.mark.parametrize("configured", ["negative_prompt", {"temperature": True}], ids=["string", "object"])
@pytest.mark.asyncio
async def test_a_configured_string_or_object_drop_list_reaches_the_call_as_configured(configured: object) -> None:
    sent, warnings = await _sent_and_drop_list_warnings(
        {**_proxy_request("configured"), "additional_drop_params": configured}
    )

    assert (sent["additional_drop_params"], warnings) == (configured, ())


@pytest.mark.asyncio
async def test_a_configured_drop_list_warns_once_per_model_and_value() -> None:
    def configured(value: object) -> Mapping[str, object]:
        return {**_proxy_request("configured"), "additional_drop_params": value}

    first: Final = await _sent_and_drop_list_warnings(configured(["temperature", 5]))
    repeat: Final = await _sent_and_drop_list_warnings(configured(["temperature", 5]))
    other: Final = await _sent_and_drop_list_warnings(configured(["temperature", None]))

    assert (first[1], repeat[1], other[1]) == ((_ignored_warning("5"),), (), (_ignored_warning("None"),))
    assert repeat[0]["additional_drop_params"] == ["temperature"]


@pytest.mark.asyncio
async def test_a_large_ignored_drop_list_entry_shows_at_most_200_characters() -> None:
    _, warnings = await _sent_and_drop_list_warnings(
        {**_proxy_request("configured"), "additional_drop_params": ["temperature", "x" * 5000, 5]}
    )

    (warning,) = warnings
    assert len(warning) < 400
    assert "Ignoring 5" in warning


@pytest.mark.asyncio
async def test_a_client_drop_list_naming_itself_still_answers_400() -> None:
    router: Final = Router(model_list=[_deployment("keeps")])

    with pytest.raises(litellm.BadRequestError) as raised:
        await router.acompletion(**_proxy_request("keeps", additional_drop_params=["additional_drop_params", 5]))

    assert (raised.value.status_code, raised.value.param) == (400, "additional_drop_params")


@pytest.mark.asyncio
async def test_a_call_holding_a_configured_list_in_place_of_the_client_one_is_read_as_configured() -> None:
    client_request: Final = _proxy_request("configured", additional_drop_params=["temperature"])

    sent, warnings = await _sent_and_drop_list_warnings(
        {**client_request, "additional_drop_params": ["temperature", 5]}
    )

    assert sent["additional_drop_params"] == ["temperature"]
    assert warnings == (_ignored_warning("5"),)


@pytest.mark.parametrize(
    "kwargs",
    [
        {**_proxy_request("configured"), "additional_drop_params": ["temperature"]},
        {**_proxy_request("configured"), "additional_drop_params": ("temperature",)},
        {**_proxy_request("configured"), "additional_drop_params": None},
        _proxy_request("configured"),
        _proxy_request("configured", drop_params=True, additional_drop_params=["temperature", 5]),
    ],
    ids=["names", "tuple_of_names", "null", "unset", "client_sent_and_dropped"],
)
@pytest.mark.asyncio
async def test_a_drop_list_the_proxy_leaves_as_configured_or_sent_logs_no_warning(kwargs: Mapping[str, object]) -> None:
    _, warnings = await _sent_and_drop_list_warnings(kwargs)

    assert warnings == ()


_UPSTREAM_BODY: Final = TypeAdapter(dict[str, object])
_UPSTREAM_REPLIES: Final[Mapping[str, Mapping[str, object]]] = {
    "acompletion": {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-5.2",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    },
    "aembedding": {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "text-embedding-3-large",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    },
}


class _Upstream:
    def __init__(self, call: str) -> None:
        self.reply: Final = _UPSTREAM_REPLIES[call]
        self.bodies: Final[list[dict[str, object]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(_UPSTREAM_BODY.validate_json(request.content))
        return httpx.Response(200, json=self.reply)

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(api_key="<API_KEY>", http_client=httpx.AsyncClient(transport=httpx.MockTransport(self)))


def _upstream_router(call: str, additional_drop_params: object) -> Router:
    model: Final = "openai/text-embedding-3-large" if call == "aembedding" else "openai/gpt-5.2"
    return Router(
        model_list=[
            {
                "model_name": "configured",
                "litellm_params": {
                    "model": model,
                    "api_key": "<API_KEY>",
                    "additional_drop_params": additional_drop_params,
                },
            }
        ]
    )


async def _call_upstream(router: Router, call: str, upstream: _Upstream, **fields: object) -> None:
    if call == "aembedding":
        await router.aembedding(**_proxy_embedding_request("configured", **fields), client=upstream.client())
        return
    await router.acompletion(**_proxy_request("configured", **fields), client=upstream.client())


_DROPPED_BY_CALL: Final[Mapping[str, tuple[str, object]]] = {
    "acompletion": ("temperature", 0.2),
    "aembedding": ("dimensions", 256),
}


@pytest.mark.parametrize(
    "configured",
    [lambda name: [name, 5], lambda name: [name, None], lambda name: (name, 5)],
    ids=["int_entry", "null_entry", "tuple"],
)
@_CALLS
@pytest.mark.asyncio
async def test_a_router_call_drops_the_parameter_a_configured_list_with_a_non_name_entry_names(
    call: str, configured: Callable[[str], object]
) -> None:
    name, value = _DROPPED_BY_CALL[call]
    upstream: Final = _Upstream(call)

    await _call_upstream(_upstream_router(call, configured(name)), call, upstream, **{name: value})

    (body,) = upstream.bodies
    assert name not in body


@pytest.mark.asyncio
async def test_a_client_drop_list_replaces_a_configured_list_with_a_non_name_entry() -> None:
    upstream: Final = _Upstream("acompletion")

    await _call_upstream(
        _upstream_router("acompletion", ["temperature", 5]),
        "acompletion",
        upstream,
        temperature=0.2,
        top_p=0.5,
        additional_drop_params=["top_p"],
    )

    (body,) = upstream.bodies
    assert ("temperature" in body, "top_p" in body) == (True, False)


@pytest.mark.asyncio
async def test_a_malformed_client_drop_list_answers_400_over_a_configured_list_with_a_non_name_entry() -> None:
    upstream: Final = _Upstream("acompletion")

    with pytest.raises(litellm.BadRequestError) as raised:
        await _call_upstream(
            _upstream_router("acompletion", ["temperature", 5]),
            "acompletion",
            upstream,
            temperature=0.2,
            additional_drop_params=["top_p", 5],
        )

    assert (raised.value.status_code, raised.value.param) == (400, "additional_drop_params")
    assert upstream.bodies == []


class _FailingUpstream(_Upstream):
    def __init__(self) -> None:
        super().__init__("acompletion")
        self.failing: bool = False  # rebind-ok: the test switches the scripted upstream between phases

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.failing:
            return httpx.Response(500, json={"error": {"message": "upstream down", "type": "server_error"}})
        return super().__call__(request)


@pytest.mark.parametrize(
    "malformed", [{"tools": 5}, {"additional_drop_params": "temperature"}], ids=["tools", "drop_list"]
)
@pytest.mark.asyncio
async def test_rejected_requests_add_no_failures_toward_a_later_cooldown(malformed: Mapping[str, object]) -> None:
    upstream: Final = _FailingUpstream()
    router: Final = Router(
        model_list=[
            {"model_name": "group", "litellm_params": {"model": "openai/gpt-5.2", "api_key": "<API_KEY>"}, "model_info": {"id": name}}
            for name in ("a", "b")
        ],
    )

    async def answered_by(**fields: object) -> object:
        response: Final = await router.acompletion(**_proxy_request("group", **fields), client=upstream.client())
        return response._hidden_params["model_id"]

    for _ in range(12):
        with pytest.raises(litellm.BadRequestError):
            await answered_by(**malformed)
    upstream.failing = True
    for _ in range(2):
        with pytest.raises(litellm.InternalServerError):
            await answered_by()
    upstream.failing = False
    served: Final = {await answered_by() for _ in range(24)}

    assert served == {"a", "b"}


_KEPT_UNDER_DROP_PARAMS_BY_CALL: Final[Mapping[str, tuple[str, object]]] = {
    "acompletion": ("seed", 7),
    "aembedding": ("dimensions", 256),
}


@pytest.mark.parametrize(
    "sent", [lambda name: [name, 5], lambda name: [5, name, None]], ids=["int_entry", "names_between_non_names"]
)
@_CALLS
@pytest.mark.asyncio
async def test_drop_params_keeps_the_names_of_a_client_drop_list_with_a_non_name_entry(
    call: str, sent: Callable[[str], object]
) -> None:
    name, value = _KEPT_UNDER_DROP_PARAMS_BY_CALL[call]
    upstream: Final = _Upstream(call)

    await _call_upstream(
        _upstream_router(call, None), call, upstream, drop_params=True, additional_drop_params=sent(name), **{name: value}
    )

    (body,) = upstream.bodies
    assert name not in body


_KEEPS_TOOLS: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())
_DROPS_TOOLS: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset({"tools"}))


@pytest.mark.parametrize(
    ("policies", "tools_sent_on"),
    [((_DROPS_TOOLS, _DROPS_TOOLS), [_GOOD_TOOL]), ((_DROPS_TOOLS, _KEEPS_TOOLS), [_GOOD_TOOL, 5])],
    ids=["every_candidate_drops", "one_candidate_keeps"],
)
def test_a_counted_request_drops_a_bad_tool_entry_only_when_every_candidate_deployment_drops_tools(
    policies: tuple[DropPolicy, ...], tools_sent_on: list[object]
) -> None:
    resolved: Final = resolve_tool_fields({"tools": [_GOOD_TOOL, 5]}, lambda: policies)

    assert not isinstance(resolved, MalformedField)
    assert resolved["tools"] == tools_sent_on


def test_a_counted_request_rejects_a_bad_tool_entry_no_candidate_deployment_drops() -> None:
    resolved: Final = resolve_tool_fields({"tools": [_GOOD_TOOL, 5]}, lambda: (_KEEPS_TOOLS, _KEEPS_TOOLS))

    assert isinstance(resolved, MalformedField)
    assert resolved.field == "tools"


@pytest.mark.parametrize(
    "route", ["acompletion", "aresponses", "anthropic_messages", "agenerate_content", "acreate_interaction"]
)
@pytest.mark.asyncio
async def test_drop_params_drops_every_malformed_tool_field(route: str) -> None:
    request: Final = _proxy_request(
        "drops", route, drop_params=True, tools=5, tool_choice="auto", web_search_options="high"
    )

    sent: Final = await async_pre_call_deployment_hook(dict(request), route)

    assert {"tools", "tool_choice", "web_search_options"}.isdisjoint(sent)
    assert sent["messages"] == request["messages"]


@pytest.mark.asyncio
async def test_additional_drop_params_drops_only_the_malformed_tool_entries() -> None:
    request: Final = _proxy_request("drops", additional_drop_params=["tools"], tools=[_GOOD_TOOL, "get_weather"])

    sent: Final = await async_pre_call_deployment_hook(dict(request), "acompletion")

    assert sent["tools"] == [_GOOD_TOOL]


@pytest.mark.asyncio
async def test_an_sdk_call_keeps_the_tools_it_passed() -> None:
    tools: Final = (_GOOD_TOOL,)
    request: Final = {
        key: value for key, value in _proxy_request("sdk", tools=tools).items() if key != "proxy_server_request"
    }

    sent: Final = await async_pre_call_deployment_hook(dict(request), "acompletion")

    assert sent["tools"] is tools


@pytest.mark.parametrize("schema", ["", [], False, 0, {}, '{"type": "object"}'])
@pytest.mark.parametrize(
    "tool",
    [
        lambda schema: {"type": "function", "function": {"name": "get_weather", "parameters": schema}},
        lambda schema: {"type": "function", "name": "get_weather", "parameters": schema},
        lambda schema: {"name": "get_weather", "input_schema": schema},
    ],
    ids=["chat", "responses", "messages"],
)
@pytest.mark.asyncio
async def test_empty_and_json_string_schemas_reach_the_deployment(
    tool: Callable[[object], Mapping[str, object]], schema: object
) -> None:
    tools: Final = [tool(schema)]

    sent: Final = await async_pre_call_deployment_hook(dict(_proxy_request("keeps", tools=tools)), "acompletion")

    assert sent["tools"] is tools


@pytest.mark.parametrize("tools", [(_GOOD_TOOL,), [{"type": "web_search", "function": None}]], ids=["tuple", "null"])
@pytest.mark.asyncio
async def test_tools_core_accepts_reach_the_deployment(tools: object) -> None:
    sent: Final = await async_pre_call_deployment_hook(dict(_proxy_request("keeps", tools=tools)), "acompletion")

    assert sent["tools"] is tools


def test_a_hosted_mcp_error_names_every_server_and_marks_an_unlabeled_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        tools_without_hosted_mcp(
            tools=[
                {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
                {"type": "mcp", "server_url": "https://mcp.example.com/mcp"},
            ],
            model="gemini-3.8-flash",
            route="gemini",
            drop_params=False,
        )
    assert "the hosted MCP tool `deepwiki`, `unlabeled` " in str(raised.value)


_HOSTED_MCP_TOOL: Final = {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}


def test_dropping_a_hosted_mcp_tool_keeps_the_other_tool_params_and_leaves_the_caller_dict_alone() -> None:
    tool_choice: Final = {"type": "function", "function": {"name": "get_weather"}}
    sent: Final = {
        "tools": [_HOSTED_MCP_TOOL, _GOOD_TOOL],
        "tool_choice": tool_choice,
        "parallel_tool_calls": False,
        "temperature": 0.2,
    }
    params: Final = tool_params_without_hosted_mcp(
        sent, model="deepseek-v4-flash", route="deepseek", drop_params=True, handling="drops"
    )

    assert params == {
        "tools": [_GOOD_TOOL],
        "tool_choice": tool_choice,
        "parallel_tool_calls": False,
        "temperature": 0.2,
    }
    assert sent["tools"] == [_HOSTED_MCP_TOOL, _GOOD_TOOL]


def test_dropping_every_hosted_mcp_tool_clears_the_tool_selection_params() -> None:
    params: Final = tool_params_without_hosted_mcp(
        {"tools": [_HOSTED_MCP_TOOL], "tool_choice": "required", "parallel_tool_calls": True, "temperature": 0.2},
        model="deepseek-v4-flash",
        route="deepseek",
        drop_params=True,
        handling="drops",
    )

    assert params == {"temperature": 0.2}


_FORCED_DEEPWIKI: Final = {"type": "function", "function": {"name": "deepwiki"}}


_LEGACY_FUNCTION_CASES: Final = pytest.mark.parametrize(
    "functions",
    [None, [{"name": "get_weather", "parameters": {"type": "object"}}], ["deepwiki"]],
    ids=["tools_kept", "legacy_functions_kept", "malformed_legacy_function_kept"],
)


@pytest.mark.parametrize(
    "tool_choice",
    [_FORCED_DEEPWIKI, {"type": "mcp", "server_label": "deepwiki"}],
    ids=["function_choice", "responses_mcp_choice"],
)
@_LEGACY_FUNCTION_CASES
def test_dropping_a_hosted_mcp_tool_clears_a_tool_choice_that_forces_it(
    functions: object, tool_choice: Mapping[str, object]
) -> None:
    sent_tools: Final = [_HOSTED_MCP_TOOL, _GOOD_TOOL] if functions is None else [_HOSTED_MCP_TOOL]
    legacy: Final = {} if functions is None else {"functions": functions}
    params: Final = tool_params_without_hosted_mcp(
        {"tools": sent_tools, "tool_choice": tool_choice, "parallel_tool_calls": False, **legacy},
        model="deepseek-v4-flash",
        route="deepseek",
        drop_params=True,
        handling="drops",
    )

    assert "tool_choice" not in params
    assert params == {
        **({"tools": [_GOOD_TOOL]} if functions is None else {}),
        "parallel_tool_calls": False,
        **legacy,
    }


@pytest.mark.parametrize(
    ("tool_choice", "cause"),
    [
        ({"type": "mcp", "server_label": "unsent"}, "This request sends no hosted MCP tool with server_label `unsent`."),
        ({"type": "mcp"}, "This tool_choice names no server_label, so no hosted MCP tool drops with it."),
    ],
    ids=["mcp_choice_for_an_unsent_server", "unlabeled_mcp_choice"],
)
@_LEGACY_FUNCTION_CASES
def test_an_mcp_tool_choice_naming_no_dropped_server_is_refused_like_a_real_time_call(
    functions: object, tool_choice: Mapping[str, object], cause: str
) -> None:
    sent_tools: Final = [_HOSTED_MCP_TOOL, _GOOD_TOOL] if functions is None else [_HOSTED_MCP_TOOL]
    legacy: Final = {} if functions is None else {"functions": functions}

    with pytest.raises(litellm.BadRequestError, match=r"tool_choice type 'mcp' forces an OpenAI hosted tool") as exc:
        tool_params_without_hosted_mcp(
            {"tools": sent_tools, "tool_choice": tool_choice, "parallel_tool_calls": False, **legacy},
            model="deepseek-v4-flash",
            route="deepseek",
            drop_params=True,
            handling="drops",
        )

    assert exc.value.status_code == 400
    assert cause in exc.value.message
    assert "drop_params does not drop it" not in exc.value.message


@pytest.mark.parametrize(
    ("tools", "functions"),
    [
        ([_HOSTED_MCP_TOOL, {"type": "function", "function": {"name": "deepwiki"}}], None),
        ([_HOSTED_MCP_TOOL], [{"name": "deepwiki", "parameters": {"type": "object"}}]),
    ],
    ids=["kept_tool", "legacy_function"],
)
def test_a_tool_choice_naming_a_kept_function_survives_a_dropped_mcp_tool_with_the_same_label(
    tools: list[object], functions: object
) -> None:
    legacy: Final = {} if functions is None else {"functions": functions}
    params: Final = tool_params_without_hosted_mcp(
        {"tools": tools, "tool_choice": _FORCED_DEEPWIKI, **legacy},
        model="deepseek-v4-flash",
        route="deepseek",
        drop_params=True,
        handling="drops",
    )

    assert params["tool_choice"] == _FORCED_DEEPWIKI


def test_a_hosted_mcp_error_takes_the_callers_remedy_in_place_of_the_gateway_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    remedy: Final = "Remove the tool from the row."

    with pytest.raises(litellm.UnsupportedParamsError) as default_error:
        tool_params_without_hosted_mcp(
            {"tools": [_HOSTED_MCP_TOOL]}, model="gemini-3.8-flash", route="gemini", drop_params=False, handling="drops"
        )
    with pytest.raises(litellm.UnsupportedParamsError) as remedied_error:
        tool_params_without_hosted_mcp(
            {"tools": [_HOSTED_MCP_TOOL]},
            model="gemini-3.8-flash",
            route="gemini",
            drop_params=False,
            handling="drops",
            remedy=remedy,
        )

    assert "litellm_proxy/mcp/<server name>" in default_error.value.message
    assert "drop_params" in default_error.value.message
    assert remedied_error.value.message.endswith(remedy)
    assert "litellm_proxy/mcp" not in remedied_error.value.message
    assert remedied_error.value.message.removesuffix(remedy) in default_error.value.message


_SWEPT_ROUTES: Final = (
    *((provider, "compress" if provider is LlmProviders.SCALEDOWN else "some-model") for provider in LlmProviders),
    (LlmProviders.VERTEX_AI, "claude-sonnet-5"),
    (LlmProviders.VERTEX_AI, "gemini-3.8-flash"),
    (LlmProviders.BEDROCK, "invoke/anthropic.claude-sonnet-5"),
    (LlmProviders.BEDROCK, "claude_platform/claude-sonnet-5"),
    (LlmProviders.AZURE_AI, "claude-sonnet-5"),
    (LlmProviders.DATABRICKS, "databricks-claude-sonnet-5"),
)
_CONFIGURED_ROUTES: Final = tuple(
    (provider, model, config)
    for provider, model in _SWEPT_ROUTES
    if (config := ProviderConfigManager.get_provider_chat_config(model=model, provider=provider)) is not None
)
_DROPPING_ROUTES: Final = tuple(
    (provider, model) for provider, model, config in _CONFIGURED_ROUTES if config.hosted_mcp_tool_handling(model) == "drops"
)


def _sent_tool_params(provider: LlmProviders, model: str, **params: object) -> str:
    return json.dumps(
        get_optional_params(
            model=model,
            custom_llm_provider=provider.value,
            tools=[_HOSTED_MCP_TOOL, _GOOD_TOOL],
            drop_params=True,
            messages=[{"role": "user", "content": "weather in Paris?"}],
            **params,
        ),
        default=str,
    )


@pytest.mark.parametrize(
    ("provider", "model"),
    [(provider, model) for provider, model, _ in _CONFIGURED_ROUTES],
    ids=[f"{provider.value}-{model}" for provider, model, _ in _CONFIGURED_ROUTES],
)
def test_a_route_reports_dropping_hosted_mcp_tools_exactly_when_its_transformation_drops_them(
    provider: LlmProviders, model: str
) -> None:
    config: Final = ProviderConfigManager.get_provider_chat_config(model=model, provider=provider)
    assert config is not None
    sent: Final = _sent_tool_params(provider, model)

    assert ("deepwiki" not in sent and "get_weather" in sent) == (config.hosted_mcp_tool_handling(model) == "drops")


@pytest.mark.parametrize(
    ("provider", "model"),
    _DROPPING_ROUTES,
    ids=[f"{provider.value}-{model}" for provider, model in _DROPPING_ROUTES],
)
def test_a_route_that_drops_hosted_mcp_tools_drops_a_forced_mcp_choice_with_its_tool(
    provider: LlmProviders, model: str
) -> None:
    sent: Final = _sent_tool_params(provider, model, tool_choice={"type": "mcp", "server_label": "deepwiki"})

    assert "deepwiki" not in sent
    assert "get_weather" in sent


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: Final[list[str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.mark.parametrize(
    "drop",
    [
        lambda model: tools_without_hosted_mcp(
            [{"type": "mcp", "server_label": "wiki\r\nFORGED", "server_url": "https://mcp.example.com/mcp"}],
            model=model,
            route="deepseek",
            drop_params=True,
        ),
        lambda model: tools_without_mcp_servers(
            [{"type": "url", "name": "wiki\r\nFORGED", "url": "https://mcp.example.com/mcp"}],
            tools=[],
            model=model,
            route="bedrock",
            drop_params=True,
        ),
    ],
    ids=["hosted_mcp_tool", "mcp_servers"],
)
def test_a_drop_warning_stays_on_one_log_line(drop: Callable[[str], object]) -> None:
    records: Final = _Records()
    verbose_logger.addHandler(records)
    try:
        drop("deepseek-v4-flash\nFORGED level=CRITICAL")
    finally:
        verbose_logger.removeHandler(records)

    assert len(records.messages) == 1
    assert "\n" not in records.messages[0] and "\r" not in records.messages[0]
    assert "FORGED level=CRITICAL" in records.messages[0]


_ALLOWED_DEEPWIKI: Final = {"type": "mcp", "server_label": "deepwiki"}
_ALLOWED_WEATHER: Final = {
    "responses": {"type": "function", "name": "get_weather"},
    "chat": {"type": "function", "function": {"name": "get_weather"}},
}


def _allowed_tools_choice(layout: str, entries: list[Mapping[str, object]]) -> Mapping[str, object]:
    if layout == "responses":
        return {"type": "allowed_tools", "mode": "required", "tools": entries}
    return {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": entries}}


@pytest.mark.parametrize("layout", ["responses", "chat"])
def test_dropping_a_hosted_mcp_tool_removes_it_from_an_allowed_tools_choice(layout: str) -> None:
    weather: Final = _ALLOWED_WEATHER[layout]
    params: Final = tool_params_without_hosted_mcp(
        {
            "tools": [_HOSTED_MCP_TOOL, _GOOD_TOOL],
            "tool_choice": _allowed_tools_choice(layout, [_ALLOWED_DEEPWIKI, weather]),
            "parallel_tool_calls": False,
        },
        model="deepseek-v4-flash",
        route="deepseek",
        drop_params=True,
        handling="drops",
    )

    assert params == {
        "tools": [_GOOD_TOOL],
        "tool_choice": _allowed_tools_choice(layout, [weather]),
        "parallel_tool_calls": False,
    }


@pytest.mark.parametrize("layout", ["responses", "chat"])
def test_an_allowed_tools_choice_naming_only_dropped_mcp_tools_drops_the_choice_and_keeps_the_function_tools(
    layout: str,
) -> None:
    params: Final = tool_params_without_hosted_mcp(
        {
            "tools": [_HOSTED_MCP_TOOL, _GOOD_TOOL],
            "tool_choice": _allowed_tools_choice(layout, [_ALLOWED_DEEPWIKI]),
            "parallel_tool_calls": False,
            "temperature": 0.2,
        },
        model="deepseek-v4-flash",
        route="deepseek",
        drop_params=True,
        handling="drops",
    )

    assert params == {"tools": [_GOOD_TOOL], "parallel_tool_calls": False, "temperature": 0.2}


@pytest.mark.parametrize("layout", ["responses", "chat"])
def test_an_allowed_tools_choice_naming_only_dropped_mcp_tools_leaves_no_tool_params_when_no_tool_is_left(
    layout: str,
) -> None:
    params: Final = tool_params_without_hosted_mcp(
        {
            "tools": [_HOSTED_MCP_TOOL],
            "tool_choice": _allowed_tools_choice(layout, [_ALLOWED_DEEPWIKI]),
            "parallel_tool_calls": False,
            "temperature": 0.2,
        },
        model="deepseek-v4-flash",
        route="deepseek",
        drop_params=True,
        handling="drops",
    )

    assert params == {"temperature": 0.2}


@pytest.mark.parametrize("layout", ["responses", "chat"])
def test_an_allowed_tools_choice_without_mcp_entries_survives_a_dropped_mcp_tool(layout: str) -> None:
    tool_choice: Final = _allowed_tools_choice(layout, [_ALLOWED_WEATHER[layout]])
    params: Final = tool_params_without_hosted_mcp(
        {"tools": [_HOSTED_MCP_TOOL, _GOOD_TOOL], "tool_choice": tool_choice},
        model="deepseek-v4-flash",
        route="deepseek",
        drop_params=True,
        handling="drops",
    )

    assert params == {"tools": [_GOOD_TOOL], "tool_choice": tool_choice}


_PROMPT_TEXT: Final = "a name tag for jane@example.com"
_PROMPT_ROUTES: Final = pytest.mark.parametrize(
    "route", ["aimage_edit", "avideo_generation", "avideo_edit", "avideo_extension", "avideo_remix"]
)


def _prompt_route_request(route: str, **fields: object) -> dict[str, object]:
    return {
        "model": "sora-2",
        "prompt": "a sunset",
        "proxy_server_request": {"url": "/v1/videos", "body": {"model": "sora-2", "prompt": "a sunset", **fields}},
        "litellm_logging_obj": Logging(
            model="sora-2",
            messages=[],
            stream=False,
            call_type=route,
            start_time=datetime.datetime.now(),
            litellm_call_id="call-1",
            function_id="fn-1",
        ),
        **fields,
    }


@_PROMPT_ROUTES
@pytest.mark.parametrize(
    ("fields", "misplaced"),
    [
        pytest.param({"prompt[]": _PROMPT_TEXT}, "prompt[]", id="prompt_array"),
        pytest.param({"prompt[0]": _PROMPT_TEXT}, "prompt[0]", id="prompt_index"),
        pytest.param({"messages": _PROMPT_TEXT}, "messages", id="messages"),
        pytest.param({"messages[][content]": _PROMPT_TEXT}, "messages[][content]", id="messages_array"),
        pytest.param({"extra_body": {"messages": _PROMPT_TEXT}}, "messages", id="extra_body_messages"),
        pytest.param({"extra_body": {"prompt[]": _PROMPT_TEXT}}, "prompt[]", id="extra_body_prompt_array"),
    ],
)
@pytest.mark.asyncio
async def test_prompt_text_outside_prompt_answers_400_naming_the_field(
    route: str, fields: Mapping[str, object], misplaced: str
) -> None:
    """regression: input guardrails on these routes read only `prompt`, so prompt text under another field reached the provider unguarded."""
    with pytest.raises(litellm.MalformedRequestFieldError) as raised:
        await async_pre_call_deployment_hook(_prompt_route_request(route, **fields), route)

    assert (raised.value.status_code, raised.value.param, raised.value.type) == (400, misplaced, "invalid_request_error")


@_PROMPT_ROUTES
@pytest.mark.asyncio
async def test_drop_params_drops_prompt_text_outside_prompt_and_keeps_the_rest(route: str) -> None:
    sent: Final = _prompt_route_request(
        route,
        drop_params=True,
        **{"prompt[]": _PROMPT_TEXT, "messages": _PROMPT_TEXT, "extra_body": {"messages": _PROMPT_TEXT, "seed": 7}},
    )

    resolved: Final = await async_pre_call_deployment_hook(sent, route)

    assert "prompt[]" not in resolved and "messages" not in resolved
    assert (resolved["prompt"], resolved["extra_body"]) == ("a sunset", {"seed": 7})


@pytest.mark.asyncio
async def test_additional_drop_params_naming_the_field_drops_it() -> None:
    resolved: Final = await async_pre_call_deployment_hook(
        _prompt_route_request("aimage_edit", additional_drop_params=["messages"], messages=_PROMPT_TEXT), "aimage_edit"
    )

    assert "messages" not in resolved
    assert resolved["prompt"] == "a sunset"


@_PROMPT_ROUTES
@pytest.mark.asyncio
async def test_fields_that_only_look_like_prompt_reach_the_provider_untouched(route: str) -> None:
    fields: Final = {
        "prompt_strength": "0.4",
        "negative_prompt": "blurry",
        "imageConfig[aspectRatio]": "9:16",
        "extra_body": {"prompt": "a sunset", "seed": 7},
    }

    resolved: Final = await async_pre_call_deployment_hook(_prompt_route_request(route, **fields), route)

    assert {name: resolved[name] for name in (*fields, "prompt")} == {**fields, "prompt": "a sunset"}


@pytest.mark.parametrize("route", ["acompletion", "aimage_generation"])
@pytest.mark.asyncio
async def test_routes_that_read_messages_keep_them(route: str) -> None:
    resolved: Final = await async_pre_call_deployment_hook(
        _prompt_route_request(route, messages=[{"role": "user", "content": _PROMPT_TEXT}]), route
    )

    assert resolved["messages"] == [{"role": "user", "content": _PROMPT_TEXT}]
