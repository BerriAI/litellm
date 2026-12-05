import json
import logging
import time
import tracemalloc
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Final, Literal

import httpx
import pytest
from pydantic import JsonValue

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.token_counter import REPLY_PRIMER_TOKENS
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.xai.count_tokens.token_counter import XAITokenCounter
from litellm.types.utils import TokenCountResponse

XAI_DEPLOYMENT: Final = {"litellm_params": {"model": "xai/grok-4.7", "api_key": "xai-deployment-key"}}
AZURE_DEPLOYMENT: Final = {
    "litellm_params": {
        "model": "azure_ai/grok-4-1-fast-reasoning",
        "api_key": "azure-key",
        "api_base": "https://grok.services.ai.azure.com/models",
    }
}
HI: Final = [{"role": "user", "content": "hi"}]


class _XAI:
    def __init__(self, reply: Callable[[httpx.Request], httpx.Response]) -> None:
        self.reply: Final = reply
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        return self.reply(request)

    @property
    def texts(self) -> tuple[str, ...]:
        return tuple(json.loads(request.content)["text"] for request in self.requests)


def _tokens(count: int) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(
        200,
        json={"token_ids": [{"token_id": i, "string_token": "t", "token_bytes": [116]} for i in range(count)]},
        request=request,
    )


def _counter(xai: _XAI) -> XAITokenCounter:
    return XAITokenCounter(client=AsyncHTTPHandler(transport=httpx.MockTransport(xai)))


@pytest.fixture(autouse=True)
def _no_ambient_xai_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_BASE", raising=False)


@pytest.mark.asyncio
async def test_counts_the_grok_chat_template_render_with_the_deployment_key() -> None:
    xai: Final = _XAI(_tokens(31))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7",
        messages=[
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "  first  "},
            {"role": "user", "content": [{"type": "text", "text": "second"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "quote", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "42"},
        ],
        contents=None,
        deployment=XAI_DEPLOYMENT,
        request_model="grok",
    )

    assert result == TokenCountResponse(
        total_tokens=31 + REPLY_PRIMER_TOKENS, request_model="grok", model_used="grok-4.7", tokenizer_type="xai_api"
    )
    assert xai.texts == (
        "System: Be terse.<|separator|>\n\n"
        "Human: first\nsecond<|separator|>\n\n"
        "Assistant: quote({})<|separator|>\n\n"
        "Human: 42<|separator|>\n\n",
    )
    assert str(xai.requests[0].url) == "https://api.x.ai/v1/tokenize-text"
    assert xai.requests[0].headers["Authorization"] == "Bearer xai-deployment-key"
    assert json.loads(xai.requests[0].content)["model"] == "grok-4.7"


@pytest.mark.asyncio
async def test_anthropic_request_renders_tools_and_system_ahead_of_the_turns() -> None:
    xai: Final = _XAI(_tokens(9))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="grok-4.7",
        messages=[{"role": "user", "content": [{"type": "text", "text": "price?"}]}],
        contents=None,
        deployment=XAI_DEPLOYMENT,
        tools=[{"name": "quote", "description": "Stock quote", "input_schema": {"type": "object"}}],
        system="Be terse.",
        messages_format="anthropic",
    )

    assert result is not None and result.total_tokens == 9 + REPLY_PRIMER_TOKENS
    tool_line, turns = xai.texts[0].split("\n", 1)
    assert json.loads(tool_line)["name"] == "quote"
    assert turns == "System: Be terse.<|separator|>\n\nHuman: price?<|separator|>\n\n"


WEATHER_SCHEMA: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


@pytest.mark.parametrize(
    ("messages_format", "chat_params", "output_format"),
    [
        (
            "openai",
            {"response_format": {"type": "json_schema", "json_schema": {"name": "w", "schema": WEATHER_SCHEMA}}},
            None,
        ),
        ("anthropic", {}, {"type": "json_schema", "schema": WEATHER_SCHEMA}),
    ],
)
@pytest.mark.asyncio
async def test_a_json_schema_output_is_counted_with_its_schema_and_instruction(
    messages_format: Literal["openai", "anthropic"],
    chat_params: Mapping[str, JsonValue],
    output_format: JsonValue,
) -> None:
    xai: Final = _XAI(_tokens(9))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="grok-4.7",
        messages=HI,
        contents=None,
        deployment=XAI_DEPLOYMENT,
        messages_format=messages_format,
        output_format=output_format,
        chat_params=chat_params,
    )

    assert xai.texts == (
        'Human: hi<|separator|>\n\n{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}',
    )
    assert result is not None and result.total_tokens > 9


# Billed prompt tokens with a response_format over the same request without one on 2026-12-03, three schemas and two
# prompts each: xAI grok-4.3 added the compact schema plus 21 for json_schema and 20 for json_object, and Azure AI
# Foundry grok-4-1 added the compact schema plus 43 and 9
@pytest.mark.parametrize(
    ("deployment", "response_format", "instruction_tokens"),
    [
        (XAI_DEPLOYMENT, {"type": "json_schema", "json_schema": {"name": "w", "schema": WEATHER_SCHEMA}}, 21),
        (XAI_DEPLOYMENT, {"type": "json_object"}, 20),
        (AZURE_DEPLOYMENT, {"type": "json_schema", "json_schema": {"name": "w", "schema": WEATHER_SCHEMA}}, 43),
        (AZURE_DEPLOYMENT, {"type": "json_object"}, 9),
    ],
    ids=["xai-json_schema", "xai-json_object", "azure-json_schema", "azure-json_object"],
)
@pytest.mark.asyncio
async def test_structured_output_adds_the_instruction_its_serving_host_bills(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, object],
    response_format: JsonValue,
    instruction_tokens: int,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    xai: Final = _XAI(_tokens(9))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="grok-4-1-fast-reasoning",
        messages=HI,
        contents=None,
        deployment=deployment,
        chat_params={"response_format": response_format},
    )

    assert result is not None and result.total_tokens == 9 + REPLY_PRIMER_TOKENS + instruction_tokens


@pytest.mark.parametrize(
    ("response_format", "adds_tokens"), [({"type": "json_object"}, True), ({"type": "text"}, False)]
)
@pytest.mark.asyncio
async def test_json_mode_without_a_schema_adds_only_its_instruction(
    response_format: JsonValue, adds_tokens: bool
) -> None:
    xai: Final = _XAI(_tokens(9))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="grok-4.7",
        messages=HI,
        contents=None,
        deployment=XAI_DEPLOYMENT,
        chat_params={"response_format": response_format},
    )

    assert xai.texts == ("Human: hi<|separator|>\n\n",)
    assert result is not None and (result.total_tokens > 9 + REPLY_PRIMER_TOKENS) is adds_tokens


# xAI billed grok-4.3 to 4.7 and grok-4.20 a steady overhead over one JSON line per function with 1, 3 and 12 tools
# on 2026-12-03, while a System turn holding the tool list drifted from it by up to 114 tokens
@pytest.mark.parametrize(
    ("model", "rendered_tool"),
    [
        ("grok-4-1-fast-reasoning", '{"name":"quote","description":"Stock quote","parameters":{"type":"object"}}'),
        ("grok-4.3", '{"name": "quote", "description": "Stock quote", "parameters": {"type": "object"}}'),
        ("grok-4.7", '{"name": "quote", "description": "Stock quote", "parameters": {"type": "object"}}'),
        (
            "grok-4.20-0309-reasoning",
            '{"name": "quote", "description": "Stock quote", "parameters": {"type": "object"}}',
        ),
    ],
)
@pytest.mark.asyncio
async def test_tools_go_to_xai_as_the_models_chat_template_renders_them(model: str, rendered_tool: str) -> None:
    xai: Final = _XAI(_tokens(9))

    await _counter(xai).count_tokens(
        model_to_use=model,
        messages=[{"role": "user", "content": "price?"}],
        contents=None,
        deployment=XAI_DEPLOYMENT,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "quote",
                    "description": "Stock quote",
                    "parameters": {"type": "object"},
                    "strict": False,
                },
            }
        ],
    )

    assert xai.texts == (f"{rendered_tool}\nHuman: price?<|separator|>\n\n",)


CLAUDE_CODE_TOOL: Final = {
    "name": "Read",
    "description": "Reads a file",
    "input_schema": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"],
        "additionalProperties": False,
    },
}


# A request with Claude Code's 12 tools billed 3218 prompt tokens on xAI grok-4.7 and 2149 on grok-4.3 with and
# without each tool's $schema key, while Azure AI Foundry grok-4-1 billed 2068 with it and 1877 without, on 2026-12-03
@pytest.mark.parametrize(
    ("deployment", "counts_schema_uri"),
    [
        ({"litellm_params": {"model": "xai/grok-4-1-fast-reasoning", "api_key": "xai-deployment-key"}}, False),
        (AZURE_DEPLOYMENT, True),
    ],
    ids=["xai", "azure"],
)
@pytest.mark.parametrize(
    ("messages_format", "tool"),
    [
        ("anthropic", CLAUDE_CODE_TOOL),
        (
            "openai",
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Reads a file",
                    "parameters": CLAUDE_CODE_TOOL["input_schema"],
                },
            },
        ),
        (
            "openai",
            {"type": "function", "name": "Read", "description": "Reads a file", "parameters": CLAUDE_CODE_TOOL["input_schema"]},
        ),
    ],
    ids=["anthropic", "chat", "responses"],
)
@pytest.mark.asyncio
async def test_a_tool_schemas_schema_uri_is_counted_only_where_the_serving_host_bills_it(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, object],
    counts_schema_uri: bool,
    messages_format: Literal["openai", "anthropic"],
    tool: Mapping[str, object],
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    xai: Final = _XAI(_tokens(9))

    await _counter(xai).count_tokens(
        model_to_use="grok-4-1-fast-reasoning",
        messages=HI,
        contents=None,
        deployment=deployment,
        tools=[tool],
        messages_format=messages_format,
    )

    (text,) = xai.texts
    assert '"file_path"' in text and '"additionalProperties"' in text
    assert ("json-schema.org" in text) is counts_schema_uri


TOOL_CALL_HISTORY: Final = [
    {"role": "user", "content": "Weather in Paris and Oslo?"},
    {
        "role": "assistant",
        "content": "Checking.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris", "days": [1, 2]}'},
            },
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "not json"}},
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "18C"},
    {"role": "tool", "tool_call_id": "c2", "content": "9C"},
]


@pytest.mark.parametrize(
    ("deployment", "rendered_history"),
    [
        (
            AZURE_DEPLOYMENT,
            "Assistant: Checking.\n"
            '<xai:function_call name="get_weather">\n'
            '<parameter name="city">Paris</parameter>\n'
            '<parameter name="days">[1,2]</parameter>\n'
            "</xai:function_call>\n"
            '<xai:function_call name="get_weather">\n'
            "</xai:function_call><|separator|>\n\n"
            "Human: 18C<|separator|>\n\n"
            "Human: 9C<|separator|>\n\n",
        ),
        (
            {"litellm_params": {"model": "xai/grok-4-1-fast-reasoning", "api_key": "xai-deployment-key"}},
            'Assistant: Checking.\nget_weather({"city": "Paris", "days": [1, 2]})\n'
            "get_weather(not json)<|separator|>\n\n"
            "Human: 18C\n9C<|separator|>\n\n",
        ),
    ],
    ids=["azure_renders_function_call_markup", "xai_renders_plain_calls"],
)
@pytest.mark.asyncio
async def test_tool_call_history_goes_to_xai_as_the_serving_host_renders_it(
    monkeypatch: pytest.MonkeyPatch, deployment: Mapping[str, object], rendered_history: str
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    xai: Final = _XAI(_tokens(9))

    await _counter(xai).count_tokens(
        model_to_use="xai/grok-4-1-fast-reasoning", messages=TOOL_CALL_HISTORY, contents=None, deployment=deployment
    )

    assert xai.texts == ("Human: Weather in Paris and Oslo?<|separator|>\n\n" + rendered_history,)


@pytest.mark.parametrize(
    "deployment",
    [
        AZURE_DEPLOYMENT,
        {"litellm_params": {"model": "my-grok", "api_key": "unknown-key", "api_base": "https://my-grok.internal"}},
        {"litellm_params": {"api_key": "modelless-key"}},
        None,
    ],
    ids=["azure_deployment", "unresolvable_model", "no_model", "no_deployment"],
)
@pytest.mark.asyncio
async def test_a_non_xai_deployment_key_and_base_are_never_sent_to_xai(
    monkeypatch: pytest.MonkeyPatch, deployment: Mapping[str, object] | None
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    xai: Final = _XAI(_tokens(4))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4-1-fast-reasoning", messages=HI, contents=None, deployment=deployment
    )

    assert result is not None and result.total_tokens == 4 + REPLY_PRIMER_TOKENS
    assert str(xai.requests[0].url) == "https://api.x.ai/v1/tokenize-text"
    assert xai.requests[0].headers["Authorization"] == "Bearer xai-env-key"


@pytest.mark.asyncio
async def test_an_xai_deployment_api_base_receives_the_count() -> None:
    xai: Final = _XAI(_tokens(4))

    await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7",
        messages=HI,
        contents=None,
        deployment={"litellm_params": {**XAI_DEPLOYMENT["litellm_params"], "api_base": "https://xai.internal/v1/"}},
    )

    assert str(xai.requests[0].url) == "https://xai.internal/v1/tokenize-text"


@pytest.mark.asyncio
async def test_without_an_xai_key_it_answers_401_and_sends_nothing() -> None:
    xai: Final = _XAI(_tokens(4))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4-1-fast-reasoning",
        messages=HI,
        contents=None,
        deployment=AZURE_DEPLOYMENT,
        request_model="azure-grok",
    )

    assert result is not None
    assert (result.error, result.status_code) == (True, 401)
    assert result.error_message is not None and "XAI_API_KEY" in result.error_message
    assert xai.requests == ()


@pytest.mark.asyncio
async def test_an_xai_deployment_without_a_key_falls_back_to_the_local_estimate() -> None:
    xai: Final = _XAI(_tokens(4))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7",
        messages=HI,
        contents=None,
        deployment={"litellm_params": {"model": "xai/grok-4.7", "use_xai_oauth": True}},
    )

    assert result is None
    assert xai.requests == ()


_NO_TOKEN_IDS: Final = "xAI tokenize-text answered without token ids"


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadError("connection reset", request=request)


@pytest.mark.parametrize(
    ("reply", "status_code", "message"),
    [
        (lambda request: httpx.Response(429, text="slow down", request=request), 429, "slow down"),
        (lambda request: httpx.Response(503, request=request), 503, "xAI tokenize-text answered 503"),
        (lambda request: httpx.Response(200, json={"tokens": []}, request=request), 502, _NO_TOKEN_IDS),
        (lambda request: httpx.Response(200, text="<html>", request=request), 502, _NO_TOKEN_IDS),
        (_refuse, 502, "xAI tokenize-text failed: ReadError"),
    ],
    ids=["provider_error", "empty_error_body", "unexpected_shape", "not_json", "unreachable"],
)
@pytest.mark.asyncio
async def test_a_failed_count_answers_and_logs_an_error_with_its_status(
    reply: Callable[[httpx.Request], httpx.Response],
    status_code: int,
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    verbose_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            result: Final = await _counter(_XAI(reply)).count_tokens(
                model_to_use="xai/grok-4.7", messages=HI, contents=None, deployment=XAI_DEPLOYMENT
            )
    finally:
        verbose_logger.removeHandler(caplog.handler)

    assert result is not None
    assert (result.error, result.status_code, result.total_tokens) == (True, status_code, 0)
    assert result.error_message == message
    assert f"status={status_code}, message={message}" in caplog.text


@pytest.mark.asyncio
async def test_counts_each_token_once_when_the_token_text_spells_the_reply_keys() -> None:
    tokens: Final = ("He", " said", ' "', "token", "_id", '":', '"token_id":', "token_id", '{"token_id":1}', "\\")
    xai: Final = _XAI(
        lambda request: httpx.Response(
            200,
            json={
                "token_ids": [
                    {"token_id": i, "string_token": token, "token_bytes": list(token.encode())}
                    for i, token in enumerate(tokens)
                ]
            },
            request=request,
        )
    )

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7", messages=HI, contents=None, deployment=XAI_DEPLOYMENT
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, len(tokens) + REPLY_PRIMER_TOKENS)


@pytest.mark.asyncio
async def test_a_large_count_reply_is_counted_without_holding_the_event_loop() -> None:
    token_count: Final = 250_000
    token: Final = b'{"token_id":1,"string_token":" word","token_bytes":[32,119,111,114,100]}'
    reply: Final = b'{"token_ids":[' + b",".join([token] * token_count) + b"]}"
    xai: Final = _XAI(lambda request: httpx.Response(200, content=reply, request=request))

    started: Final = time.perf_counter()
    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7", messages=HI, contents=None, deployment=XAI_DEPLOYMENT
    )
    elapsed: Final = time.perf_counter() - started

    assert result is not None and result.total_tokens == token_count + REPLY_PRIMER_TOKENS
    assert elapsed < 0.3


_STREAMED_TOKEN: Final = b'{"token_id":1,"string_token":" word","token_bytes":[32,119,111,114,100]},'


async def _chunks(chunk: bytes, times: int) -> AsyncIterator[bytes]:
    for _ in range(times):
        yield chunk


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
@pytest.mark.asyncio
async def test_a_reply_streamed_in_chunks_that_split_the_keys_counts_each_token_once(chunk_size: int) -> None:
    reply: Final = _STREAMED_TOKEN * 9
    pieces: Final = tuple(reply[i : i + chunk_size] for i in range(0, len(reply), chunk_size))

    async def stream() -> AsyncIterator[bytes]:
        for piece in pieces:
            yield piece

    xai: Final = _XAI(lambda request: httpx.Response(200, content=stream(), request=request))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7", messages=HI, contents=None, deployment=XAI_DEPLOYMENT
    )

    assert result is not None and (result.error, result.total_tokens) == (False, 9 + REPLY_PRIMER_TOKENS)


@pytest.mark.asyncio
async def test_a_reply_many_times_the_prompt_size_is_counted_without_holding_it_in_memory() -> None:
    chunk: Final = _STREAMED_TOKEN * 900
    chunk_count: Final = 800
    xai: Final = _XAI(lambda request: httpx.Response(200, content=_chunks(chunk, chunk_count), request=request))

    tracemalloc.start()
    try:
        result: Final = await _counter(xai).count_tokens(
            model_to_use="xai/grok-4.7", messages=HI, contents=None, deployment=XAI_DEPLOYMENT
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert result is not None and result.total_tokens == 900 * chunk_count + REPLY_PRIMER_TOKENS
    assert peak < len(chunk) * chunk_count / 10


@pytest.mark.asyncio
async def test_a_count_stops_waiting_for_xai_long_before_the_completion_timeout() -> None:
    xai: Final = _XAI(_tokens(1))

    await _counter(xai).count_tokens(model_to_use="xai/grok-4.7", messages=HI, contents=None, deployment=XAI_DEPLOYMENT)

    timeouts: Final = xai.requests[0].extensions["timeout"]
    assert all(seconds is not None and seconds <= 30 for seconds in timeouts.values())


@pytest.mark.parametrize(
    ("messages", "contents"),
    [
        ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}], None),
        (HI, [{"parts": [{"text": "hi"}]}]),
        (None, None),
        ([], None),
    ],
    ids=["image_part", "gemini_contents", "no_messages", "empty_messages"],
)
@pytest.mark.asyncio
async def test_requests_it_cannot_render_fall_back_to_the_local_estimate(
    messages: list[Mapping[str, object]] | None, contents: list[Mapping[str, object]] | None
) -> None:
    xai: Final = _XAI(_tokens(4))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7", messages=messages, contents=contents, deployment=XAI_DEPLOYMENT
    )

    assert result is None
    assert xai.requests == ()


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": ["hi"]}],
        [{"content": "hi"}],
        [{"role": "user", "content": [{"type": "image", "source": "not-a-source"}]}],
    ],
    ids=["adapter_rejects_a_bare_string_block", "adapter_rejects_a_missing_role", "nothing_left_after_translation"],
)
@pytest.mark.asyncio
async def test_anthropic_requests_it_cannot_translate_fall_back_to_the_local_estimate(
    messages: list[Mapping[str, object]],
) -> None:
    xai: Final = _XAI(_tokens(4))

    result: Final = await _counter(xai).count_tokens(
        model_to_use="xai/grok-4.7",
        messages=messages,
        contents=None,
        deployment=XAI_DEPLOYMENT,
        messages_format="anthropic",
    )

    assert result is None
    assert xai.requests == ()
