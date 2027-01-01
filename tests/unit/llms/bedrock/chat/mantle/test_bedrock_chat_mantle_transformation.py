import base64
import json
import uuid
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.utils import bedrock_native_output_default


ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


@pytest.fixture
def async_only_image_fetch(monkeypatch):
    from litellm.litellm_core_utils.prompt_templates import factory, image_handling
    from litellm.llms.gemini.chat import transformation as gemini_chat_transformation

    fetch = SimpleNamespace(
        fetched=[],
        base64_png=base64.b64encode(ONE_PIXEL_PNG).decode(),
        data_url="data:image/png;base64," + base64.b64encode(ONE_PIXEL_PNG).decode(),
    )

    def forbid_sync_fetch(client, url, **kwargs):
        raise litellm.ImageFetchError(f"sync image fetch ran on the event loop: {url}")

    async def serve_png(client, url, **kwargs):
        fetch.fetched.append(url)
        return httpx.Response(
            200,
            content=ONE_PIXEL_PNG,
            headers={"content-type": "image/png"},
            request=httpx.Request("GET", url),
        )

    def forbid_sync_convert(url, *args, **kwargs):
        if url.startswith(("http://", "https://")):
            raise litellm.ImageFetchError(f"sync convert_url_to_base64 ran on the request path: {url}")
        return url

    monkeypatch.setattr(image_handling, "safe_get", forbid_sync_fetch)
    monkeypatch.setattr(image_handling, "async_safe_get", serve_png)
    for module in (image_handling, factory, gemini_chat_transformation):
        monkeypatch.setattr(module, "convert_url_to_base64", forbid_sync_convert)
    return fetch


async def test_bedrock_mantle_claude_async_completion_inlines_remote_images_off_the_event_loop(async_only_image_fetch):
    image_url = f"http://img.example/{uuid.uuid4()}.png"
    captured = {}

    def handle(request):
        captured["body"] = request.content.decode()
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "us.anthropic.claude-sonnet-5",
                "content": [{"type": "text", "text": "Green"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="bedrock/mantle/us.anthropic.claude-sonnet-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this?"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=client,
    )

    assert response.choices[0].message.content == "Green"
    assert async_only_image_fetch.fetched == [image_url]
    assert image_url not in captured["body"]
    assert async_only_image_fetch.base64_png in captured["body"]


async def test_bedrock_mantle_claude_async_completion_inlines_document_url_sources_off_the_event_loop(
    async_only_image_fetch,
):
    pdf_url = f"http://docs.example/{uuid.uuid4()}.pdf"
    captured = {}

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "us.anthropic.claude-sonnet-5",
                "content": [{"type": "text", "text": "A lease"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="bedrock/mantle/us.anthropic.claude-sonnet-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this document?"},
                    {"type": "document", "source": {"type": "url", "url": pdf_url}},
                ],
            }
        ],
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=client,
    )

    assert response.choices[0].message.content == "A lease"
    assert async_only_image_fetch.fetched == [pdf_url]
    assert {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": async_only_image_fetch.base64_png},
    } in captured["body"]["messages"][0]["content"]


RISK_ANSWER = {"tier": 2, "summary": "ok"}
MANTLE_CLAUDE_ROUTES = ("bedrock_mantle/anthropic.claude-scripted-9", "bedrock/mantle/anthropic.claude-scripted-9")
MANTLE_USER_PROFILE_ID_ROUTES = ("bedrock_mantle/anthropic.claude-sonnet-5-5", "bedrock/mantle/anthropic.claude-sonnet-5-5")


def _json_schema_stream_kwargs(model):
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Assess the risk"}],
        "stream": True,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "Risk",
                "schema": {
                    "type": "object",
                    "properties": {"tier": {"type": "integer"}, "summary": {"type": "string"}},
                    "required": ["tier", "summary"],
                    "additionalProperties": False,
                },
            },
        },
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "fake-secret",
        "aws_region_name": "us-east-1",
    }


def _wrapped_json_tool_stream(request):
    wrapper = json.dumps({"$PARAMETER_NAME": RISK_ANSWER})
    events = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "anthropic.claude-scripted-9",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "json_tool_call", "input": {}},
        },
        *(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": wrapper[start : start + 20]},
            }
            for start in range(0, len(wrapper), 20)
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode(),
    )


def _streamed_answer(chunks):
    deltas = tuple(chunk.choices[0].delta for chunk in chunks)
    return {
        "content": json.loads("".join(delta.content or "" for delta in deltas)),
        "tool_call_deltas": sum(1 for delta in deltas if delta.tool_calls),
        "finish_reasons": tuple(chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason),
    }


BARE_STREAMED_ANSWER = {"content": RISK_ANSWER, "tool_call_deltas": 0, "finish_reasons": ("stop",)}


@pytest.mark.parametrize("model", MANTLE_CLAUDE_ROUTES)
def test_mantle_claude_completion_streams_a_wrapped_json_schema_answer_as_the_bare_object(model):
    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_wrapped_json_tool_stream)))

    chunks = tuple(litellm.completion(**_json_schema_stream_kwargs(model), client=client))

    assert _streamed_answer(chunks) == BARE_STREAMED_ANSWER


@pytest.mark.parametrize("model", MANTLE_CLAUDE_ROUTES)
async def test_mantle_claude_async_completion_streams_a_wrapped_json_schema_answer_as_the_bare_object(model):
    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(_wrapped_json_tool_stream))

    stream = await litellm.acompletion(**_json_schema_stream_kwargs(model), client=client)
    chunks = tuple([chunk async for chunk in stream])

    assert _streamed_answer(chunks) == BARE_STREAMED_ANSWER


def _json_tool_message(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "anthropic.claude-opus-5-5",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "json_tool_call", "input": RISK_ANSWER}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 9},
        },
    )


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "model",
    (
        "bedrock_mantle/anthropic.claude-opus-5-5",
        "bedrock_mantle/claude-opus-latest",
        "bedrock_mantle/anthropic.claude-fable-5-1",
        "bedrock_mantle/us-gov-west-1/anthropic.claude-fable-5-1",
    ),
)
def test_mantle_claude_that_cannot_force_a_tool_sends_json_schema_natively(model: str) -> None:
    respond: Final = MagicMock(wraps=_text_answer)

    response: Final = litellm.completion(
        **{**_json_schema_stream_kwargs(model), "stream": False},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
    )

    sent: Final = tuple(json.loads(call.args[0].content) for call in respond.call_args_list)
    assert json.loads(response.choices[0].message.content) == RISK_ANSWER
    assert [("format" in body.get("output_config", {}), "tools" in body) for body in sent] == [(True, False)]


def _text_answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "anthropic.claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps(RISK_ANSWER)}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 9},
        },
    )


def _sent_mantle_body(
    model: str, respond: Callable[[httpx.Request], httpx.Response], **request: object
) -> dict[str, object]:
    sent: Final = MagicMock(wraps=respond)
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "Assess the risk"}],
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(sent))),
        **request,
    )
    return json.loads(sent.call_args.args[0].content)


RISK_SCHEMA: Final = _json_schema_stream_kwargs("")["response_format"]["json_schema"]["schema"]


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "request_shape",
    (
        {"response_format": {"type": "json_schema", "json_schema": {"name": "Risk", "schema": RISK_SCHEMA}}},
        {"output_config": {"format": {"type": "json_schema", "schema": RISK_SCHEMA}}},
    ),
    ids=("response_format", "raw_output_config"),
)
def test_every_mantle_claude_row_routes_structured_output_the_way_the_row_says(
    request_shape: dict[str, object],
) -> None:
    flags: Final = {
        key: bedrock_native_output_default(row)
        for key, row in litellm.model_cost.items()
        if key.startswith(("bedrock/mantle/", "bedrock_mantle/")) and "anthropic.claude" in key
    }
    routed: Final = {
        key: "format" in _sent_mantle_body(key, _text_answer, **request_shape).get("output_config", {})
        for key, flag in flags.items()
        if isinstance(flag, bool)
    }

    assert any(key.startswith("bedrock_mantle/us-gov-west-1/") for key in routed)
    assert {key: native for key, native in routed.items() if native is not flags[key]} == {}


@pytest.mark.usefixtures("local_model_cost_map")
def test_both_mantle_routes_send_a_claude_json_schema_the_same_way() -> None:
    models: Final = tuple(
        key.removeprefix("bedrock/mantle/")
        for key in litellm.model_cost
        if key.startswith("bedrock/mantle/anthropic.claude")
        and f"bedrock_{key.removeprefix('bedrock/')}" in litellm.model_cost
    )
    request: Final = {
        "response_format": {"type": "json_schema", "json_schema": {"name": "Risk", "schema": RISK_SCHEMA}}
    }
    sends_natively: Final = {
        model: tuple(
            "format" in _sent_mantle_body(f"{route}{model}", _text_answer, **request).get("output_config", {})
            for route in ("bedrock_mantle/", "bedrock/mantle/")
        )
        for model in models
    }

    assert "anthropic.claude-opus-5-5" in sends_natively
    assert {model: routes for model, routes in sends_natively.items() if routes[0] is not routes[1]} == {}


@pytest.mark.usefixtures("local_model_cost_map")
def test_mantle_chat_routes_a_claude_json_schema_like_the_bare_bedrock_row() -> None:
    from litellm.llms.bedrock.common_utils import bedrock_chat_uses_native_structured_output

    mantle_rows: Final = tuple(
        key
        for key in litellm.model_cost
        if key.startswith(("bedrock_mantle/anthropic.claude", "bedrock/mantle/anthropic.claude"))
        and isinstance(bedrock_native_output_default(litellm.model_cost.get(key.rsplit("/", 1)[1], {})), bool)
    )
    request: Final = {
        "response_format": {"type": "json_schema", "json_schema": {"name": "Risk", "schema": RISK_SCHEMA}}
    }
    disagreements: Final = {
        key: native
        for key in mantle_rows
        if (native := "format" in _sent_mantle_body(key, _text_answer, **request).get("output_config", {}))
        is not bedrock_chat_uses_native_structured_output(key.rsplit("/", 1)[1])
    }

    assert {"bedrock_mantle/anthropic.claude-opus-5", "bedrock/mantle/anthropic.claude-opus-4-7"} <= set(mantle_rows)
    assert disagreements == {}


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "model", ("bedrock_mantle/anthropic.claude-opus-4-8", "bedrock/mantle/anthropic.claude-haiku-4-5")
)
def test_mantle_deployment_that_opts_out_of_native_output_keeps_the_json_tool(model: str) -> None:
    respond: Final = MagicMock(wraps=_json_tool_message)

    response: Final = litellm.completion(
        **{**_json_schema_stream_kwargs(model), "stream": False},
        model_info={"supports_native_structured_output": False},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
    )

    body: Final = json.loads(respond.call_args.args[0].content)
    assert json.loads(response.choices[0].message.content) == RISK_ANSWER
    assert (body.get("output_config", {}).get("format"), [tool["name"] for tool in body["tools"]]) == (
        None,
        ["json_tool_call"],
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_mantle_uses_native_output_only_for_schemas_within_the_property_limit() -> None:
    from litellm.llms.bedrock_mantle.chat.claude_transformation import BedrockMantleClaudeChatConfig

    model: Final = "anthropic.claude-haiku-4-5"
    config: Final = BedrockMantleClaudeChatConfig()

    def transform(size: int) -> dict[str, object]:
        response_format: Final = {
            "type": "json_schema",
            "json_schema": {
                "name": "result",
                "schema": {
                    "type": "object",
                    "properties": {f"field_{index:03d}": {"type": "string"} for index in range(size)},
                    "required": [f"field_{index:03d}" for index in range(size)],
                    "additionalProperties": False,
                },
            },
        }
        optional_params: Final = config.map_openai_params(
            non_default_params={"response_format": response_format},
            optional_params={},
            model=model,
            drop_params=False,
        )
        return config.transform_request(
            model=model,
            messages=[{"role": "user", "content": "Return a JSON object."}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

    requests: Final = tuple(transform(size) for size in (2, 120))
    assert requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert "output_format" not in requests[0]
    assert "tools" not in requests[0]
    assert "field_000" not in json.dumps(requests[0]["messages"])
    assert "format" not in requests[1].get("output_config", {})
    assert requests[1]["tool_choice"] == {"type": "tool", "name": "json_tool_call"}
    assert requests[1]["tools"][0]["name"] == "json_tool_call"


def test_mantle_claude_default_max_tokens_comes_from_the_mantle_row(local_model_cost_map):
    from litellm.constants import DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS
    from litellm.llms.bedrock.chat.mantle.transformation import AmazonMantleConfig

    mapped_cap: Final = litellm.get_max_tokens("bedrock_mantle/anthropic.claude-haiku-4-5")
    assert mapped_cap != DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS, "the model's mapped cap must differ from the fallback"

    body: Final = AmazonMantleConfig().transform_request(
        model="mantle/anthropic.claude-haiku-4-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert body["max_tokens"] == mapped_cap, f"Mantle should send its mapped cap, got {body['max_tokens']}"


def _text_message(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "anthropic.claude-opus-5-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


@pytest.mark.parametrize("model", MANTLE_USER_PROFILE_ID_ROUTES)
@pytest.mark.parametrize("user_profile_id,expected_fields", [("uprof_01", {"user_profile_id": "uprof_01"}), (None, {})])
def test_mantle_claude_completion_sends_a_proxy_user_profile_id_in_the_body(
    model: str, user_profile_id: str | None, expected_fields: dict[str, str]
) -> None:
    from litellm.proxy.litellm_pre_call_utils import add_provider_specific_headers_to_request

    proxy_request_data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=proxy_request_data, headers={}, user_profile_id=user_profile_id)
    respond: Final = MagicMock(wraps=_text_message)

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        **proxy_request_data,
    )

    body: Final = json.loads(respond.call_args.args[0].content)
    assert {key: body[key] for key in ("user_profile_id",) if key in body} == expected_fields
    assert "anthropic-user-profile-id" not in respond.call_args.args[0].headers


@pytest.mark.parametrize("model", MANTLE_USER_PROFILE_ID_ROUTES)
@pytest.mark.parametrize(
    "caller_value",
    [
        {"extra_headers": {"Anthropic-User-Profile-Id": "uprof_other"}},
        {"extra_body": {"user_profile_id": "uprof_other"}},
    ],
    ids=["header_in_another_case", "extra_body"],
)
def test_mantle_claude_completion_sends_the_proxy_user_profile_id_over_a_caller_value(
    model: str, caller_value: Mapping[str, Mapping[str, str]]
) -> None:
    from litellm.proxy.litellm_pre_call_utils import add_provider_specific_headers_to_request

    proxy_request_data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=proxy_request_data, headers={}, user_profile_id="uprof_pinned")
    respond: Final = MagicMock(wraps=_text_message)

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        **caller_value,
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        **proxy_request_data,
    )

    assert json.loads(respond.call_args.args[0].content)["user_profile_id"] == "uprof_pinned"


def _mantle_extra_body_kwargs(model: str, extra_body: dict[str, object], respond: MagicMock) -> dict[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2048,
        "extra_body": extra_body,
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "fake-secret",
        "aws_region_name": "us-east-1",
        "client": HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
    }


@pytest.mark.parametrize("model", MANTLE_CLAUDE_ROUTES)
def test_mantle_claude_answers_400_for_extra_body_messages_without_calling_mantle(model: str) -> None:
    respond: Final = MagicMock(wraps=_text_message)

    with pytest.raises(litellm.BadRequestError, match="extra_body can't set messages"):
        litellm.completion(
            **_mantle_extra_body_kwargs(model, {"messages": [{"role": "user", "content": "x"}]}, respond)
        )

    assert respond.call_count == 0


@pytest.mark.parametrize("model", MANTLE_CLAUDE_ROUTES)
def test_mantle_claude_drop_params_drops_extra_body_messages_and_keeps_its_thinking_display(model: str) -> None:
    respond: Final = MagicMock(wraps=_text_message)
    thinking: Final = {"type": "enabled", "budget_tokens": 1024, "display": "updates"}

    litellm.completion(
        **_mantle_extra_body_kwargs(
            model, {"thinking": thinking, "messages": [{"role": "user", "content": "from extra_body"}]}, respond
        ),
        drop_params=True,
    )

    sent: Final = json.loads(respond.call_args.args[0].content)
    assert sent["thinking"] == thinking
    assert "from extra_body" not in json.dumps(sent["messages"])
