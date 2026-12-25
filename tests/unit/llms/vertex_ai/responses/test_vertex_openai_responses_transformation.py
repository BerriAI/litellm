import json
from datetime import datetime
from typing import Final
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import pytest
import respx
from google.oauth2.credentials import Credentials
from pydantic import TypeAdapter
from pytest_mock import MockerFixture

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

MODELS: Final = (
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6-astra",
    "gpt-6.2-sol",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
)
ENDPOINT: Final = (
    "https://aiplatform.googleapis.com/v1/projects/unit-project/locations/global/publishers/openai/v1/responses"
)
US_ENDPOINT: Final = (
    "https://aiplatform.us.rep.googleapis.com/v1/projects/unit-project/locations/us/publishers/openai/v1/responses"
)
GATEWAY_ENDPOINT: Final = ENDPOINT.replace("https://aiplatform.googleapis.com", "https://vertex-gateway.example")
FIELDS: Final = TypeAdapter(dict[str, object])
RATE: Final = TypeAdapter(float)
FUNCTION_TOOL: Final = {
    "type": "function",
    "name": "get_time",
    "description": "Get the time.",
    "parameters": {"type": "object", "properties": {}},
}
pytestmark: Final = pytest.mark.usefixtures("local_model_cost_map")


def _usage(
    input_tokens: int, cached_tokens: int = 0, ttl_30m_writes: int = 0, ttl_12h_writes: int = 0
) -> dict[str, object]:
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {
            "cached_tokens": cached_tokens,
            "cache_write_tokens": ttl_30m_writes + ttl_12h_writes,
            "cache_write_tokens_details": {"ttl_30m_tokens": ttl_30m_writes, "ttl_12h_tokens": ttl_12h_writes},
        },
        "output_tokens": 7,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens + 7,
        "extra_properties": {"google": {"traffic_type": "ON_DEMAND"}},
    }


def _response(model: str, usage: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "id": "resp_unit",
        "object": "response",
        "created_at": 1_700_000_000,
        "model": model,
        "status": "completed",
        "output": [
            {
                "id": "msg_unit",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello", "annotations": []}],
            }
        ],
        "usage": usage or _usage(11),
        "parallel_tool_calls": True,
        "tools": [],
        "tool_choice": "auto",
        "store": True,
    }


def _event_stream(model: str) -> str:
    events: Final = (
        {"type": "response.created", "response": {**_response(model), "status": "in_progress", "output": []}},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_unit",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello",
        },
        {"type": "response.completed", "response": _response(model)},
    )
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def _sent(route: respx.Route) -> dict[str, object]:
    return FIELDS.validate_json(route.calls.last.request.content)


@pytest.fixture(autouse=True)
def google_credentials(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.delenv("VERTEXAI_CREDENTIALS", raising=False)
    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    credentials: Final = mocker.Mock(
        spec=Credentials, token="unit-token", expired=False, quota_project_id=None, requires_scopes=False
    )
    mocker.patch("google.auth.default", return_value=(credentials, "unit-project"))
    return credentials


@pytest.mark.parametrize("model", MODELS)
def test_every_listed_model_sends_a_bare_model_to_the_openai_publisher_endpoint(
    model: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response(model)))
    response: Final = litellm.responses(
        model=f"vertex_ai/openai/{model}", input="Say hello", vertex_project="unit-project", num_retries=0
    )
    assert route.calls.last.request.headers["authorization"] == "Bearer unit-token"
    assert _sent(route)["model"] == model
    assert response.output_text == "Hello"


@pytest.mark.parametrize(
    "model",
    ("1234567890", "gpt-neox-chat", "gpt-2-qa-r3", "gpt-4-turbo", "gpt-6.9-nova", "gpt-oss-120b-maas", "gpt-oss-40b-maas"),
)
def test_endpoint_ids_and_gpt_oss_models_keep_their_chat_completions_route(
    model: str, respx_mock: respx.MockRouter
) -> None:
    responses_route: Final = respx_mock.post(url__regex=r".*/responses$").mock(
        return_value=httpx.Response(200, json=_response(model))
    )
    chat_route: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-unit",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": model,
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )
    )
    response: Final = litellm.completion(
        model=f"vertex_ai/openai/{model}",
        messages=[{"role": "user", "content": "Say hello"}],
        vertex_project="unit-project",
        vertex_location="us-central1",
        num_retries=0,
    )
    assert (chat_route.call_count, responses_route.call_count) == (1, 0)
    assert response.choices[0].message.content == "Hello"


@pytest.mark.parametrize(
    ("model", "mode", "serves_responses"), (("gpt-6.9-nova", "chat", False), ("o9", "responses", True))
)
def test_a_cost_map_mode_decides_the_route_before_the_model_name(
    model: str, mode: str, serves_responses: bool, respx_mock: respx.MockRouter
) -> None:
    litellm.register_model({f"vertex_ai/openai/{model}": {"litellm_provider": "vertex_ai", "mode": mode}})
    responses_route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response(model)))
    chat_route: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-unit",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": model,
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )
    )
    _ = litellm.completion(
        model=f"vertex_ai/openai/{model}",
        messages=[{"role": "user", "content": "Say hello"}],
        vertex_project="unit-project",
        num_retries=0,
    )
    assert (responses_route.called, chat_route.called) == (serves_responses, not serves_responses)


@pytest.mark.parametrize(
    ("location", "endpoint"),
    ((None, ENDPOINT), ("global", ENDPOINT), ("us", US_ENDPOINT)),
    ids=("unset", "global", "us"),
)
def test_global_and_us_locations_reach_their_own_endpoint(
    location: str | None, endpoint: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(endpoint).mock(return_value=httpx.Response(200, json=_response("gpt-6-luna")))
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6-luna",
        input="Say hello",
        vertex_project="unit-project",
        vertex_location=location,
        num_retries=0,
    )
    assert route.called


@pytest.mark.parametrize(
    ("env_location", "endpoint"),
    (("us", US_ENDPOINT), ("global", ENDPOINT), ("us-central1", US_ENDPOINT), ("europe-west4", ENDPOINT)),
)
def test_a_vertexai_location_env_var_moves_the_request_only_to_a_location_the_publisher_serves(
    env_location: str, endpoint: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERTEXAI_LOCATION", env_location)
    route: Final = respx_mock.post(endpoint).mock(return_value=httpx.Response(200, json=_response("gpt-6-luna")))
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6-luna", input="Say hello", vertex_project="unit-project", num_retries=0
    )
    assert route.called


@pytest.mark.parametrize("location", ("us-central1", "us-east5"))
def test_a_us_region_is_served_from_the_us_multi_region(location: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(US_ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6-luna")))
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6-luna",
        input="Say hello",
        vertex_project="unit-project",
        vertex_location=location,
        num_retries=0,
    )
    assert route.called


@pytest.mark.parametrize("location", ("europe-west4", "eu", "asia-northeast1"))
def test_a_location_vertex_does_not_serve_answers_400_unless_dropped_to_global(
    location: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6-luna")))
    with pytest.raises(litellm.UnsupportedParamsError, match="global and us"):
        litellm.responses(
            model="vertex_ai/openai/gpt-6-luna",
            input="Say hello",
            vertex_project="unit-project",
            vertex_location=location,
            num_retries=0,
        )
    assert not route.called
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6-luna",
        input="Say hello",
        vertex_project="unit-project",
        vertex_location=location,
        drop_params=True,
        num_retries=0,
    )
    assert route.called


@pytest.mark.parametrize(
    ("api_base", "gateway"),
    [
        ("https://vertex-gateway.example", "https://vertex-gateway.example"),
        ("https://vertex-gateway.example/v1/", "https://vertex-gateway.example"),
        ("https://vertex-gateway.example/google-vertex/v1", "https://vertex-gateway.example/google-vertex"),
        ("https://vertex-gateway.example/google-vertex?tenant=a", "https://vertex-gateway.example/google-vertex"),
        (GATEWAY_ENDPOINT.removesuffix("/responses"), "https://vertex-gateway.example"),
        (GATEWAY_ENDPOINT, "https://vertex-gateway.example"),
        (ENDPOINT.removesuffix("/publishers/openai/v1/responses"), "https://aiplatform.googleapis.com"),
    ],
)
def test_a_custom_api_base_reaches_the_openai_publisher_responses_path(
    api_base: str, gateway: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(ENDPOINT.replace("https://aiplatform.googleapis.com", gateway)).mock(
        return_value=httpx.Response(200, json=_response("gpt-6.2-sol"))
    )
    response: Final = litellm.responses(
        model="vertex_ai/openai/gpt-6.2-sol",
        input="Say hello",
        vertex_project="unit-project",
        api_base=api_base,
        num_retries=0,
    )
    assert route.calls.last.request.url.query.decode() == urlparse(api_base).query
    assert response.output_text == "Hello"


def test_a_us_api_base_with_a_project_and_location_keeps_them(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(US_ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol")))
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6.2-sol",
        input="Say hello",
        vertex_project="unit-project",
        vertex_location="us",
        api_base=US_ENDPOINT.removesuffix("/publishers/openai/v1/responses"),
        num_retries=0,
    )
    assert route.called


@pytest.mark.parametrize(("location", "endpoint"), ((None, ENDPOINT), ("us", US_ENDPOINT)), ids=("global", "us"))
def test_compact_reaches_the_publisher_compact_path_with_a_bare_model(
    location: str | None, endpoint: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(f"{endpoint}/compact").mock(
        return_value=httpx.Response(
            200, json={"id": "resp_compacted", "object": "response.compaction", "created_at": 1, "output": []}
        )
    )
    response: Final = litellm.compact_responses(  # pyright: ignore[reportUnknownMemberType]  # SDK kwargs are untyped
        model="vertex_ai/openai/gpt-6.2-sol",
        input="Summarize our chat.",
        vertex_project="unit-project",
        vertex_location=location,
    )
    assert _sent(route)["model"] == "gpt-6.2-sol"
    assert response.object == "response.compaction"


@pytest.mark.parametrize("location", ("europe-west4", "asia-northeast1"))
def test_compact_refuses_a_location_vertex_does_not_serve_unless_dropped_to_global(
    location: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(f"{ENDPOINT}/compact").mock(
        return_value=httpx.Response(
            200, json={"id": "resp_compacted", "object": "response.compaction", "created_at": 1, "output": []}
        )
    )
    with pytest.raises(litellm.UnsupportedParamsError, match="global and us"):
        litellm.compact_responses(  # pyright: ignore[reportUnknownMemberType]  # SDK kwargs are untyped
            model="vertex_ai/openai/gpt-6.2-sol",
            input="Summarize our chat.",
            vertex_project="unit-project",
            vertex_location=location,
        )
    assert not route.called
    response: Final = litellm.compact_responses(  # pyright: ignore[reportUnknownMemberType]  # SDK kwargs are untyped
        model="vertex_ai/openai/gpt-6.2-sol",
        input="Summarize our chat.",
        vertex_project="unit-project",
        vertex_location=location,
        drop_params=True,
    )
    assert route.called
    assert response.object == "response.compaction"


@pytest.mark.parametrize(("location", "endpoint"), ((None, ENDPOINT), ("us", US_ENDPOINT)), ids=("global", "us"))
def test_get_and_delete_address_the_stored_response_under_the_publisher_path(
    location: str | None, endpoint: str, respx_mock: respx.MockRouter
) -> None:
    get_route: Final = respx_mock.get(f"{endpoint}/resp_unit").mock(
        return_value=httpx.Response(200, json=_response("gpt-6.2-sol"))
    )
    delete_route: Final = respx_mock.delete(f"{endpoint}/resp_unit").mock(
        return_value=httpx.Response(200, json={"id": "resp_unit", "object": "response", "deleted": True})
    )
    stored: Final = {
        "custom_llm_provider": "vertex_ai",
        "model": "vertex_ai/openai/gpt-6.2-sol",
        "vertex_project": "unit-project",
        "vertex_location": location,
    }
    fetched: Final = litellm.get_responses(response_id="resp_unit", **stored)
    deleted: Final = litellm.delete_responses(response_id="resp_unit", **stored)
    assert (get_route.call_count, delete_route.call_count) == (1, 1)
    assert fetched.output_text == "Hello"
    assert deleted.deleted is True


@pytest.mark.asyncio
async def test_a_router_fetches_a_stored_response_from_the_deployment_location(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.get(f"{US_ENDPOINT}/resp_unit").mock(
        return_value=httpx.Response(200, json=_response("gpt-6.2-sol"))
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "sol",
                "litellm_params": {
                    "model": "vertex_ai/openai/gpt-6.2-sol",
                    "vertex_project": "unit-project",
                    "vertex_location": "us",
                },
            }
        ],
        num_retries=0,
    )
    response: Final = await router.aget_responses(response_id="resp_unit", model="sol")
    assert route.called
    assert response.output_text == "Hello"


def test_muse_still_refuses_stored_response_lookups_before_contacting_vertex(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.route(host__regex=r".*googleapis\.com").mock(return_value=httpx.Response(200))
    with pytest.raises(litellm.BadRequestError, match="GET responses is not supported for vertex_ai"):
        litellm.get_responses(
            response_id="resp_unit",
            custom_llm_provider="vertex_ai",
            model="vertex_ai/meta/muse-wonder-1.0",
            vertex_project="unit-project",
        )
    assert not route.called


def test_every_param_reaches_vertex_as_the_caller_sent_it(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol")))
    sent: Final = {
        "store": True,
        "previous_response_id": "resp_earlier",
        "truncation": "auto",
        "tool_choice": "required",
        "tools": [FUNCTION_TOOL, {"type": "web_search"}],
        "prompt_cache_key": "unit-session",
        "prompt_cache_retention": "24h",
        "service_tier": "flex",
        "background": True,
        "text": {"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}, "strict": True}},
    }
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6.2-sol", input="Say hello", vertex_project="unit-project", num_retries=0, **sent
    )
    body: Final = _sent(route)
    assert {key: body.get(key) for key in sent} == sent


def test_store_stays_unset_when_the_caller_leaves_it_out(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6-luna")))
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6-luna", input="Say hello", vertex_project="unit-project", num_retries=0
    )
    assert "store" not in _sent(route)


@pytest.mark.parametrize(
    "hosted_tool",
    (
        {"type": "web_search"},
        {"type": "web_search_preview_2025_03_11"},
        {"type": "code_interpreter", "container": {"type": "auto"}},
        {"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example", "require_approval": "never"},
        {"type": "image_generation"},
        {"type": "computer_use_preview", "display_width": 1024, "display_height": 768, "environment": "browser"},
    ),
    ids=("web_search", "dated_web_search_preview", "code_interpreter", "remote_mcp", "image_generation", "computer_use"),
)
def test_drop_params_omits_hosted_tools_and_background_and_keeps_the_rest(
    hosted_tool: dict[str, object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol")))

    def send(tools: list[dict[str, object]], tool_choice: object) -> dict[str, object]:
        _ = litellm.responses(
            model="vertex_ai/openai/gpt-6.2-sol",
            input="Say hello",
            vertex_project="unit-project",
            tools=tools,
            tool_choice=tool_choice,
            background=True,
            drop_params=True,
            num_retries=0,
        )
        return _sent(route)

    mixed: Final = send([hosted_tool, FUNCTION_TOOL], "required")
    alone: Final = send([hosted_tool], "required")
    naming_hosted: Final = send([hosted_tool, FUNCTION_TOOL], {"type": hosted_tool["type"]})
    assert (mixed["tools"], mixed["tool_choice"]) == ([FUNCTION_TOOL], "required")
    assert "background" not in mixed
    assert ("tools" in alone, "tool_choice" in alone) == (False, False)
    assert (naming_hosted["tools"], "tool_choice" in naming_hosted) == ([FUNCTION_TOOL], False)


def test_the_routed_model_wins_over_a_model_in_extra_body(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol")))
    _ = litellm.responses(
        model="vertex_ai/openai/gpt-6.2-sol",
        input="Say hello",
        vertex_project="unit-project",
        extra_body={"model": "gpt-6-luna", "metadata": {"k": "v"}},
        num_retries=0,
    )
    body: Final = _sent(route)
    assert (body["model"], body["metadata"]) == ("gpt-6.2-sol", {"k": "v"})


@pytest.mark.asyncio
async def test_async_streaming_preserves_output_and_completed_usage(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(ENDPOINT).mock(
        return_value=httpx.Response(
            200, text=_event_stream("gpt-6-luna"), headers={"content-type": "text/event-stream"}
        )
    )
    client: Final = AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport())
    try:
        stream: Final = await litellm.aresponses(
            model="vertex_ai/openai/gpt-6-luna",
            input="Say hello",
            vertex_project="unit-project",
            stream=True,
            num_retries=0,
            client=client,
        )
        chunks: Final = tuple([chunk async for chunk in stream])
    finally:
        await client.close()
    deltas: Final = tuple(chunk.delta for chunk in chunks if chunk.type == "response.output_text.delta")
    completed: Final = tuple(chunk for chunk in chunks if chunk.type == "response.completed")
    assert deltas == ("Hello",)
    assert completed[0].response.usage.total_tokens == 18


@pytest.mark.asyncio
async def test_websocket_mode_streams_a_turn_over_the_vertex_http_endpoint(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(
        return_value=httpx.Response(
            200, text=_event_stream("gpt-6-luna"), headers={"content-type": "text/event-stream"}
        )
    )
    websocket: Final = Mock(send_text=AsyncMock(), receive_text=AsyncMock(side_effect=ConnectionError))
    client: Final = AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport())
    try:
        await litellm._aresponses_websocket(
            model="vertex_ai/openai/gpt-6-luna",
            websocket=websocket,
            vertex_project="unit-project",
            first_message=json.dumps({"type": "response.create", "input": "Say hello"}),
            client=client,
        )
    finally:
        await client.close()
    sent: Final = tuple(FIELDS.validate_json(call.args[0]) for call in websocket.send_text.await_args_list)
    assert _sent(route)["model"] == "gpt-6-luna"
    assert [event["type"] for event in sent] == [
        "response.created",
        "response.output_text.delta",
        "response.completed",
    ]


def test_chat_completions_bridge_translates_reasoning_verbosity_and_structured_output(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol")))
    response: Final = litellm.completion(
        model="vertex_ai/openai/gpt-6.2-sol",
        messages=[{"role": "user", "content": "Say hello"}],
        vertex_project="unit-project",
        reasoning_effort="high",
        verbosity="low",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}, "strict": True},
        },
        max_completion_tokens=64,
        num_retries=0,
    )
    body: Final = _sent(route)
    text: Final = FIELDS.validate_python(body["text"])
    assert (body["model"], body["max_output_tokens"]) == ("gpt-6.2-sol", 64)
    assert FIELDS.validate_python(body["reasoning"])["effort"] == "high"
    assert (text["verbosity"], FIELDS.validate_python(text["format"])["type"]) == ("low", "json_schema")
    assert response.choices[0].message.content == "Hello"


@pytest.mark.parametrize("param", [{"stop": ["END"]}, {"seed": 7}, {"n": 2}, {"logprobs": True}])
def test_chat_completions_bridge_refuses_params_the_responses_api_cannot_take(
    param: dict[str, object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol")))
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.completion(
            model="vertex_ai/openai/gpt-6.2-sol",
            messages=[{"role": "user", "content": "Say hello"}],
            vertex_project="unit-project",
            num_retries=0,
            **param,
        )
    assert not route.called


def test_chat_params_list_what_the_responses_bridge_translates() -> None:
    supported: Final = frozenset(
        litellm.get_supported_openai_params(model="openai/gpt-6.2-sol", custom_llm_provider="vertex_ai") or ()
    )
    assert {"reasoning_effort", "verbosity", "response_format", "tools", "parallel_tool_calls"} <= supported
    assert {"max_completion_tokens", "stream_options", "prompt_cache_key", "store"} <= supported
    assert not {"n", "seed", "stop", "logprobs", "functions", "web_search_options"} & supported


@pytest.mark.parametrize("prefix", ["vertex", "vertex_ai"])
def test_chat_completions_bridge_authenticates_with_the_deployment_credentials_and_location(
    prefix: str, respx_mock: respx.MockRouter, mocker: MockerFixture
) -> None:
    credential_type: Final = mocker.patch("google.auth.identity_pool.Credentials")
    credential_type.from_info.return_value = mocker.Mock(
        spec=Credentials, token=f"{prefix}-token", expired=False, quota_project_id=None, requires_scopes=False
    )
    route: Final = respx_mock.post(US_ENDPOINT.replace("unit-project", f"{prefix}-project")).mock(
        return_value=httpx.Response(200, json=_response("gpt-6-luna"))
    )
    response: Final = litellm.completion(
        model="vertex_ai/openai/gpt-6-luna",
        messages=[{"role": "user", "content": "Say hello"}],
        num_retries=0,
        **{
            f"{prefix}_project": f"{prefix}-project",
            f"{prefix}_location": "us",
            f"{prefix}_credentials": {
                "type": "external_account",
                "audience": f"{prefix}-audience",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": "https://sts.googleapis.com/v1/token",
                "credential_source": {"file": "/unit/subject.token"},
            },
        },
    )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {prefix}-token"
    assert not {"vertex_project", "vertex_credentials", "vertex_location"} & _sent(route).keys()
    assert response.choices[0].message.content == "Hello"


def test_messages_reach_the_openai_publisher_responses_endpoint(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol")))
    response: Final = litellm.anthropic.messages.create(
        model="vertex_ai/openai/gpt-6.2-sol",
        messages=[{"role": "user", "content": "Say hello"}],
        max_tokens=64,
        vertex_project="unit-project",
    )
    assert _sent(route)["model"] == "gpt-6.2-sol"
    assert FIELDS.validate_python(response)["content"] == [{"type": "text", "text": "Hello"}]


def _row(model: str) -> dict[str, object]:
    return FIELDS.validate_python(litellm.model_cost[f"vertex_ai/openai/{model}"])


def _billed(respx_mock: respx.MockRouter, model: str, usage: dict[str, object], **kwargs: object) -> float:
    respx_mock.post(url__regex=r".*/publishers/openai/v1/responses$").mock(
        return_value=httpx.Response(200, json=_response(model, usage))
    )
    response: Final = litellm.responses(
        model=f"vertex_ai/openai/{model}", input="Say hello", vertex_project="unit-project", num_retries=0, **kwargs
    )
    return RATE.validate_python(response.hidden_params["response_cost"])


@pytest.mark.parametrize("model", MODELS)
def test_responses_bill_uncached_cached_and_output_tokens_at_the_row_rates(
    model: str, respx_mock: respx.MockRouter
) -> None:
    row: Final = _row(model)
    expected: Final = (
        36 * RATE.validate_python(row["input_cost_per_token"])
        + 11 * RATE.validate_python(row["cache_read_input_token_cost"])
        + 7 * RATE.validate_python(row["output_cost_per_token"])
    )
    assert _billed(respx_mock, model, _usage(47, cached_tokens=11)) == pytest.approx(expected)


@pytest.mark.parametrize(("input_tokens", "suffix"), ((272_000, ""), (272_001, "_above_272k_tokens")))
def test_a_prompt_over_272k_tokens_bills_every_token_at_the_long_context_rates(
    input_tokens: int, suffix: str, respx_mock: respx.MockRouter
) -> None:
    row: Final = _row("gpt-6.2-sol")
    expected: Final = (
        (input_tokens - 11) * RATE.validate_python(row[f"input_cost_per_token{suffix}"])
        + 11 * RATE.validate_python(row[f"cache_read_input_token_cost{suffix}"])
        + 7 * RATE.validate_python(row[f"output_cost_per_token{suffix}"])
    )
    assert _billed(respx_mock, "gpt-6.2-sol", _usage(input_tokens, cached_tokens=11)) == pytest.approx(expected)


@pytest.mark.parametrize(("ttl_30m_writes", "ttl_12h_writes"), ((13, 0), (0, 13), (5, 8)))
def test_cache_writes_bill_at_the_row_cache_write_rate(
    ttl_30m_writes: int, ttl_12h_writes: int, respx_mock: respx.MockRouter
) -> None:
    row: Final = _row("gpt-6-luna")
    expected: Final = (
        34 * RATE.validate_python(row["input_cost_per_token"])
        + 13 * RATE.validate_python(row["cache_creation_input_token_cost"])
        + 7 * RATE.validate_python(row["output_cost_per_token"])
    )
    usage: Final = _usage(47, ttl_30m_writes=ttl_30m_writes, ttl_12h_writes=ttl_12h_writes)
    assert _billed(respx_mock, "gpt-6-luna", usage) == pytest.approx(expected)


@pytest.mark.parametrize("input_tokens", (47, 272_001))
def test_the_us_location_bills_the_row_regional_multiplier_over_global(
    input_tokens: int, respx_mock: respx.MockRouter
) -> None:
    usage: Final = _usage(input_tokens, cached_tokens=11, ttl_30m_writes=5)
    global_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    us_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage, vertex_location="us")
    assert us_cost == pytest.approx(
        RATE.validate_python(_row("gpt-6.2-sol")["regional_endpoint_uplift_multiplier"]) * global_cost
    )
    assert us_cost > global_cost


def test_a_request_served_from_global_bills_at_global_rates_whatever_location_was_configured(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage: Final = _usage(47, cached_tokens=11)
    global_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    dropped_location: Final = _billed(respx_mock, "gpt-6.2-sol", usage, vertex_location="europe-west4", drop_params=True)
    monkeypatch.setenv("VERTEXAI_LOCATION", "europe-west4")
    env_location: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    assert (dropped_location, env_location) == (pytest.approx(global_cost), pytest.approx(global_cost))


@pytest.mark.parametrize("env_location", ("us", "us-central1"))
def test_a_vertexai_location_env_var_in_the_us_bills_the_regional_multiplier(
    env_location: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage: Final = _usage(47, cached_tokens=11)
    global_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    monkeypatch.setenv("VERTEXAI_LOCATION", env_location)
    env_us_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    assert env_us_cost == pytest.approx(
        RATE.validate_python(_row("gpt-6.2-sol")["regional_endpoint_uplift_multiplier"]) * global_cost
    )


@pytest.mark.asyncio
async def test_a_router_deployment_in_us_bills_the_regional_multiplier(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    usage: Final = _usage(47, cached_tokens=11)
    respx_mock.post(US_ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol", usage)))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "sol",
                "litellm_params": {
                    "model": "vertex_ai/openai/gpt-6.2-sol",
                    "vertex_project": "unit-project",
                    "vertex_location": "us",
                },
            }
        ],
        num_retries=0,
    )
    response: Final = await router.aresponses(model="sol", input="Say hello")
    global_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    assert RATE.validate_python(response.hidden_params["response_cost"]) == pytest.approx(
        RATE.validate_python(_row("gpt-6.2-sol")["regional_endpoint_uplift_multiplier"]) * global_cost
    )


@pytest.mark.parametrize(
    ("api_base_location", "vertex_location", "uplifted"),
    (("us", None, True), ("global", "us", False)),
    ids=("us-api-base", "global-api-base-with-us-location"),
)
def test_a_location_in_api_base_decides_the_billed_location(
    api_base_location: str, vertex_location: str | None, uplifted: bool, respx_mock: respx.MockRouter
) -> None:
    usage: Final = _usage(47, cached_tokens=11)
    global_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    host: Final = "aiplatform.us.rep.googleapis.com" if api_base_location == "us" else "aiplatform.googleapis.com"
    api_base_cost: Final = _billed(
        respx_mock,
        "gpt-6.2-sol",
        usage,
        api_base=f"https://{host}/v1/projects/unit-project/locations/{api_base_location}",
        vertex_location=vertex_location,
    )
    multiplier: Final = RATE.validate_python(_row("gpt-6.2-sol")["regional_endpoint_uplift_multiplier"])
    assert api_base_cost == pytest.approx(multiplier * global_cost if uplifted else global_cost)


@pytest.mark.parametrize(("env_location", "warns"), (("europe-west4", True), ("us-central1", False), ("us", False)))
def test_an_env_location_outside_the_publisher_regions_logs_that_global_serves_it(
    env_location: str,
    warns: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("VERTEXAI_LOCATION", env_location)
    respx_mock.post(url__regex=r".*/publishers/openai/v1/responses$").mock(
        return_value=httpx.Response(200, json=_response("gpt-6-luna"))
    )
    with caplog.at_level("WARNING", logger="LiteLLM"):
        _ = litellm.responses(
            model="vertex_ai/openai/gpt-6-luna", input="Say hello", vertex_project="unit-project", num_retries=0
        )
    logged: Final = any(f"VERTEXAI_LOCATION={env_location} is served from global" in r.getMessage() for r in caplog.records)
    assert logged is warns


@pytest.mark.parametrize(
    ("api_base_location", "env_location", "uplifted"),
    (("global", "us", False), ("us", None, True)),
    ids=("global-api-base-under-us-env", "us-api-base"),
)
def test_the_model_group_price_follows_the_location_api_base_names(
    api_base_location: str, env_location: str | None, uplifted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if env_location is not None:
        monkeypatch.setenv("VERTEXAI_LOCATION", env_location)
    host: Final = "aiplatform.us.rep.googleapis.com" if api_base_location == "us" else "aiplatform.googleapis.com"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "sol",
                "litellm_params": {
                    "model": "vertex_ai/openai/gpt-6.2-sol",
                    "vertex_project": "unit-project",
                    "api_base": f"https://{host}/v1/projects/unit-project/locations/{api_base_location}/publishers/openai/v1",
                },
            }
        ]
    )
    info: Final = router.get_model_group_info(model_group="sol")
    assert info is not None and info.deployment_pricing
    row: Final = _row("gpt-6.2-sol")
    multiplier: Final = RATE.validate_python(row["regional_endpoint_uplift_multiplier"]) if uplifted else 1.0
    assert info.deployment_pricing[0].costs["input_cost_per_token"] == pytest.approx(
        multiplier * RATE.validate_python(row["input_cost_per_token"])
    )


def test_no_location_warning_when_api_base_names_where_the_call_goes(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("VERTEXAI_LOCATION", "europe-west4")
    respx_mock.post(US_ENDPOINT).mock(return_value=httpx.Response(200, json=_response("gpt-6-luna")))
    with caplog.at_level("WARNING", logger="LiteLLM"):
        _ = litellm.responses(
            model="vertex_ai/openai/gpt-6-luna",
            input="Say hello",
            vertex_project="unit-project",
            api_base="https://aiplatform.us.rep.googleapis.com/v1/projects/unit-project/locations/us",
            num_retries=0,
        )
    assert not any("VERTEXAI_LOCATION=europe-west4" in record.getMessage() for record in caplog.records)


async def _proxy_style_cost(endpoint: str, location: str) -> float:
    request: Final = (
        {"messages": [{"role": "user", "content": "Say hello"}]} if endpoint == "completion" else {"input": "Say hello"}
    )
    logging_obj, _ = litellm.utils.function_setup(
        original_function=f"a{endpoint}",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="sol",
        litellm_call_id=str(uuid4()),
        **request,
    )
    deployment: Final = {
        "model": "vertex_ai/openai/gpt-6.2-sol",
        "vertex_project": "unit-project",
        "vertex_location": location,
        "litellm_logging_obj": logging_obj,
        "num_retries": 0,
    }
    if endpoint == "responses":
        response: Final = await litellm.aresponses(**deployment, **request)
        return RATE.validate_python(response.hidden_params["response_cost"])
    if endpoint == "compact_responses":
        compacted: Final = await litellm.acompact_responses(  # pyright: ignore[reportUnknownMemberType]  # SDK kwargs are untyped
            **deployment, **request
        )
        return RATE.validate_python(compacted._hidden_params["response_cost"])
    completion: Final = await litellm.acompletion(**deployment, **request)
    return RATE.validate_python(completion._hidden_params["response_cost"])


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ("responses", "completion", "compact_responses"))
@pytest.mark.parametrize("env_location", (None, "global", "us", "us-central1"))
async def test_a_proxy_call_bills_the_deployment_location_whatever_vertexai_location_says(
    endpoint: str, env_location: str | None, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    usage: Final = _usage(47, cached_tokens=11)
    for url in (ENDPOINT, US_ENDPOINT, f"{ENDPOINT}/compact", f"{US_ENDPOINT}/compact"):
        respx_mock.post(url).mock(return_value=httpx.Response(200, json=_response("gpt-6.2-sol", usage)))
    if env_location is not None:
        monkeypatch.setenv("VERTEXAI_LOCATION", env_location)
    row: Final = _row("gpt-6.2-sol")
    global_rates: Final = (
        36 * RATE.validate_python(row["input_cost_per_token"])
        + 11 * RATE.validate_python(row["cache_read_input_token_cost"])
        + 7 * RATE.validate_python(row["output_cost_per_token"])
    )
    assert await _proxy_style_cost(endpoint, "global") == pytest.approx(global_rates)
    assert await _proxy_style_cost(endpoint, "us") == pytest.approx(
        RATE.validate_python(row["regional_endpoint_uplift_multiplier"]) * global_rates
    )


def test_a_bridged_chat_completion_bills_the_same_as_the_responses_call(respx_mock: respx.MockRouter) -> None:
    usage: Final = _usage(47, cached_tokens=11)
    responses_cost: Final = _billed(respx_mock, "gpt-6.2-sol", usage)
    response: Final = litellm.completion(
        model="vertex_ai/openai/gpt-6.2-sol",
        messages=[{"role": "user", "content": "Say hello"}],
        vertex_project="unit-project",
        num_retries=0,
    )
    assert RATE.validate_python(response._hidden_params["response_cost"]) == pytest.approx(responses_cost)
