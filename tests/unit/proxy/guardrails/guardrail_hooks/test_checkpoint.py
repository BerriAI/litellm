"""Through LiteLLM's proxy app in-process, with respx fakes for Check Point and the providers that record what they get."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, Protocol

import httpx
import pytest
import respx
from fastapi import HTTPException

import litellm
from litellm.llms.anthropic.messages.native import handler as python_messages
from litellm.proxy.guardrails.guardrail_hooks.checkpoint.checkpoint import CheckPointGuardrail
from litellm.proxy.guardrails.guardrail_hooks.checkpoint.screening import forwarded_headers
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.types.guardrails import LitellmParams

ANSWER: Final = "support@example.test"
MASKED: Final = "[EMAIL]"
SCREEN_BASE: Final = "https://checkpoint.test"
UNREACHABLE_BASE: Final = "https://unreachable.checkpoint.test"
PROVIDER_BASE: Final = "https://provider.test"

Json = dict[str, object]
Verdict = Json | Callable[[Json], Json]


@dataclass
class Screening:
    calls: list[Json] = field(default_factory=list)
    verdict: Verdict = field(default_factory=lambda: {"action": "allow"})
    status: int = 200

    def handle(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        self.calls.append(body)
        verdict: Final = self.verdict(body) if callable(self.verdict) else self.verdict
        return httpx.Response(self.status, json=verdict)


def _call(function: Json) -> Json:
    return {"id": "call_1", "type": "function", "function": function}


def _halves(text: str) -> tuple[str, str]:
    return text[: len(text) // 2], text[len(text) // 2 :]


class _EventStream(httpx.AsyncByteStream):
    """One chunk per event, as a provider sends them, so a stream is never read as a single chunk."""

    def __init__(self, events: list[bytes]) -> None:
        self.events: Final = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            yield event


def _sse(events: list[tuple[str | None, object]]) -> httpx.Response:
    encoded: Final = [
        (
            (f"event: {name}\n" if name else "") + f"data: {event if isinstance(event, str) else json.dumps(event)}\n\n"
        ).encode()
        for name, event in events
    ]
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_EventStream(encoded))


@dataclass
class Upstream:
    """Fake OpenAI and Anthropic APIs. Every reply carries `answer`, or a `send` tool call with `tool_input` when
    set. Streams split the text, or the tool call arguments, across two deltas. A Responses API reply starts with a
    reasoning summary when `reasoning` is set."""

    requests: list[Json] = field(default_factory=list)
    answer: str = ANSWER
    tool_input: Json | None = None
    reasoning: str | None = None

    def chat(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        self.requests.append(body)
        envelope: Final = {"id": "chatcmpl-1", "created": 1, "model": body["model"]}
        finish: Final = "tool_calls" if self.tool_input else "stop"
        if not body.get("stream"):
            message: Final = (
                {"role": "assistant", "content": None, "tool_calls": [_call(self._send())]}
                if self.tool_input
                else {"role": "assistant", "content": self.answer}
            )
            return httpx.Response(
                200,
                json=envelope
                | {
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
                },
            )
        if self.tool_input:
            first, second = _halves(json.dumps(self.tool_input))
            deltas: list[Json] = [
                {"role": "assistant", "tool_calls": [{"index": 0, **_call({"name": "send", "arguments": first})}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": second}}]},
            ]
        else:
            first, second = _halves(self.answer)
            deltas = [{"role": "assistant", "content": first}, {"content": second}]
        chunks: Final = [
            *({"index": 0, "delta": delta, "finish_reason": None} for delta in deltas),
            {"index": 0, "delta": {}, "finish_reason": finish},
        ]
        events: Final = [envelope | {"object": "chat.completion.chunk", "choices": [chunk]} for chunk in chunks]
        return _sse([*((None, event) for event in events), (None, "[DONE]")])

    def messages(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        self.requests.append(body)
        block: Final[Json] = (
            {"type": "tool_use", "id": "toolu_1", "name": "send", "input": self.tool_input}
            if self.tool_input
            else {"type": "text", "text": self.answer}
        )
        message: Final = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [block],
            "stop_reason": "tool_use" if self.tool_input else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 4},
        }
        if not body.get("stream"):
            return httpx.Response(200, json=message)
        start: Final = block | ({"input": {}} if self.tool_input else {"text": ""})
        deltas: Final = (
            [{"type": "input_json_delta", "partial_json": half} for half in _halves(json.dumps(self.tool_input))]
            if self.tool_input
            else [{"type": "text_delta", "text": half} for half in _halves(self.answer)]
        )
        events: Final = [
            {"type": "message_start", "message": message | {"content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": start},
            *({"type": "content_block_delta", "index": 0, "delta": delta} for delta in deltas),
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": message["stop_reason"]}, "usage": {"output_tokens": 4}},
            {"type": "message_stop"},
        ]
        return _sse([(str(event["type"]), event) for event in events])

    def responses(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        self.requests.append(body)
        text: Final = {"type": "output_text", "text": self.answer, "annotations": []}
        reasoning: Final = [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": self.reasoning}]}
        ]
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": body["model"],
                "output": [
                    *(reasoning if self.reasoning else []),
                    {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant", "content": [text]},
                ],
                "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9},
            },
        )

    def _send(self) -> Json:
        return {"name": "send", "arguments": json.dumps(self.tool_input)}


class Configure(Protocol):
    def __call__(self, mode: str | list[str], **params: object) -> None: ...


Env = tuple[Screening, Upstream, httpx.AsyncClient, Configure]


@pytest.fixture
async def env(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, httpx_transport: None
) -> AsyncIterator[Env]:
    """The screening fake, the provider fake, a proxy client and `configure(mode, **params)`."""
    from litellm.proxy import proxy_server

    monkeypatch.delenv("CHECKPOINT_PROJECT_ID", raising=False)
    screen: Final = Screening()
    upstream: Final = Upstream()
    respx_mock.post(f"{SCREEN_BASE}/llm/v1/screen").mock(side_effect=screen.handle)
    respx_mock.post(f"{UNREACHABLE_BASE}/llm/v1/screen").mock(side_effect=httpx.ConnectError("refused"))
    respx_mock.post(f"{PROVIDER_BASE}/chat/completions").mock(side_effect=upstream.chat)
    respx_mock.post(f"{PROVIDER_BASE}/responses").mock(side_effect=upstream.responses)
    respx_mock.post(f"{PROVIDER_BASE}/v1/messages").mock(side_effect=upstream.messages)
    # The Rust core serves Anthropic Messages with its own HTTP client, which respx cannot see.
    monkeypatch.setattr(litellm, "anthropic_messages", python_messages.anthropic_messages)
    provider: Final = {"api_key": "<PROVIDER_API_KEY>", "api_base": PROVIDER_BASE, "max_retries": 0}
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-6.3-astra", **provider}},
            {"model_name": "claude", "litellm_params": {"model": "anthropic/claude-sonnet-5-5", **provider}},
        ],
        num_retries=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    registry: Final = InMemoryGuardrailHandler()

    def configure(mode: str | list[str], **params: object) -> None:
        registry.initialize_guardrail(
            {
                "guardrail_name": "support-policy",
                "litellm_params": {
                    "guardrail": "checkpoint",
                    "mode": mode,
                    "default_on": True,
                    "api_base": SCREEN_BASE,
                    "api_key": "<CHECKPOINT_API_KEY>",
                    "project_id": "project",
                    **params,
                },
            }
        )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://proxy"
        ) as client:
            yield screen, upstream, client, configure
    finally:
        router.retire()
        for guardrail in registry.list_in_memory_guardrails():
            registry.delete_in_memory_guardrail(guardrail["guardrail_id"])


CHAT: Final = {
    "model": "gpt",
    "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Mail?"}],
}
MESSAGES: Final = {
    "model": "claude",
    "max_tokens": 32,
    "system": "Be brief.",
    "messages": [{"role": "user", "content": "Mail?"}],
}
ROUTES: Final = [
    pytest.param("/v1/chat/completions", CHAT, id="openai"),
    pytest.param("/v1/messages", MESSAGES, id="anthropic"),
]
BOTH: Final = ["pre_call", "post_call"]


def answer_text(route: str, body: Json) -> str:
    if route == "/v1/messages":
        return "".join(block.get("text", "") for block in body["content"])
    return body["choices"][0]["message"]["content"]


def tool_input(route: str, body: Json) -> Json:
    if route == "/v1/messages":
        (block,) = body["content"]
        return block["input"]
    (call,) = body["choices"][0]["message"]["tool_calls"]
    return json.loads(call["function"]["arguments"])


def mask(screening: Json) -> Json:
    """Rewrite whatever was screened, replacing the answer address the way Check Point masks it."""
    part: Final = "llm_response" if "llm_response" in screening else "llm_request"
    masked: Final = json.loads(json.dumps(screening[part]).replace(ANSWER, MASKED))
    return {"action": "mitigate", "screening_id": f"{part}-1", part: masked}


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_allowed_call_screens_request_then_response_with_context(env: Env, route: str, body: Json):
    screen, _, client, configure = env
    configure(BOTH)
    screen.verdict = {"action": "allow", "screening_id": "screening-1"}
    result: Final = await client.post(
        route, json=body, headers={"chkp-agent-id": "agent-7", "authorization": "Bearer <PROXY_KEY>"}
    )
    assert result.status_code == 200, result.text
    assert answer_text(route, result.json()) == ANSWER
    request_screening, response_screening = screen.calls
    expected_messages: Final = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Mail?"}]
    assert request_screening["api"] == "openai.v1.chat_completions"
    assert request_screening["llm_request"]["messages"] == expected_messages
    assert request_screening["headers"]["chkp-agent-id"] == "agent-7"
    assert "authorization" not in request_screening["headers"]
    assert response_screening["llm_request"]["messages"] == expected_messages
    assert ANSWER in json.dumps(response_screening["llm_response"])
    assert result.headers["x-litellm-guardrail-scan-id"]


async def test_screening_metadata_holds_admin_labels_and_identity(env: Env):
    screen, _, client, configure = env
    configure("pre_call", metadata={"environment": "prod", "guardrail_name": "spoofed"})
    result: Final = await client.post("/v1/chat/completions", json=CHAT)
    assert result.status_code == 200, result.text
    (screening,) = screen.calls
    metadata: Final = screening["metadata"]
    assert metadata["environment"] == "prod"
    assert metadata["guardrail_name"] == "support-policy"
    assert metadata["litellm_call_id"]


def test_forwarded_headers_are_chkp_and_extra_headers_without_credentials():
    headers: Final = {
        "chkp-agent-id": "agent-7",
        "x-request-id": "request-1",
        "x-acme-app": "shop",
        "x-acme-api-key": "<NOT_FORWARDED>",
        "user-agent": "client/1",
        "authorization": "Bearer <NOT_FORWARDED>",
    }
    assert forwarded_headers(headers, ["X-Request-Id", "x-acme-*"]) == {
        "chkp-agent-id": "agent-7",
        "x-request-id": "request-1",
        "x-acme-app": "shop",
    }


async def test_extra_headers_extend_the_forwarded_headers(env: Env):
    screen, _, client, configure = env
    configure("pre_call", extra_headers=["x-request-*"])
    result: Final = await client.post(
        "/v1/chat/completions", json=CHAT, headers={"x-request-id": "request-1", "chkp-agent-id": "agent-7"}
    )
    assert result.status_code == 200, result.text
    (screening,) = screen.calls
    assert screening["headers"] == {"x-request-id": "request-1", "chkp-agent-id": "agent-7"}


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_response_rewrite_reaches_the_client(env: Env, route: str, body: Json):
    screen, _, client, configure = env
    configure("post_call")
    screen.verdict = mask
    result: Final = await client.post(route, json=body)
    assert result.status_code == 200, result.text
    assert answer_text(route, result.json()) == MASKED


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_request_rewrite_reaches_the_provider(env: Env, route: str, body: Json):
    screen, upstream, client, configure = env
    configure("pre_call")
    screen.verdict = mask
    result: Final = await client.post(route, json=json.loads(json.dumps(body).replace("Mail?", f"Write to {ANSWER}")))
    assert result.status_code == 200, result.text
    (sent,) = upstream.requests
    assert ANSWER not in json.dumps(sent)
    assert MASKED in json.dumps(sent)


async def test_responses_api_request_rewrite_reaches_the_provider(env: Env):
    screen, upstream, client, configure = env
    configure("pre_call")
    screen.verdict = mask
    result: Final = await client.post("/v1/responses", json={"model": "gpt", "input": f"Write to {ANSWER}"})
    assert result.status_code == 200, result.text
    (sent,) = upstream.requests
    assert ANSWER not in json.dumps(sent)
    assert MASKED in json.dumps(sent["input"])


# Gemini's API in front of the `gpt` model: the guardrail path depends on the API the client calls.
GEMINI: Final = {
    "systemInstruction": {"parts": [{"text": "Be brief."}]},
    "contents": [{"role": "user", "parts": [{"text": "Mail?"}]}],
}


def gemini_text(body: Json) -> str:
    return "".join(part.get("text", "") for candidate in body["candidates"] for part in candidate["content"]["parts"])


async def _gemini_stream(client: httpx.AsyncClient, body: Json) -> tuple[str, str]:
    """The reassembled answer text and the raw SSE body of a streamed Gemini call."""
    result: Final = await client.post("/v1beta/models/gpt:streamGenerateContent?alt=sse", json=body)
    events: Final = (
        json.loads(line.removeprefix("data:"))
        for line in result.text.splitlines()
        if line.startswith("data:") and '"candidates"' in line
    )
    return "".join(gemini_text(event) for event in events), result.text


async def test_gemini_request_reaches_check_point_as_plain_texts(env: Env):
    screen, _, client, configure = env
    configure("pre_call")
    result: Final = await client.post("/v1beta/models/gpt:generateContent", json=GEMINI)
    assert result.status_code == 200, result.text
    assert gemini_text(result.json()) == ANSWER
    (screening,) = screen.calls
    # LiteLLM's Gemini translation hands over text parts only, so the system instruction loses its role.
    assert screening["llm_request"]["messages"] == [
        {"role": "user", "content": "Be brief."},
        {"role": "user", "content": "Mail?"},
    ]


async def test_gemini_request_rewrite_reaches_the_provider(env: Env):
    screen, upstream, client, configure = env
    configure("pre_call")
    screen.verdict = mask
    body: Final = json.loads(json.dumps(GEMINI).replace("Mail?", f"Write to {ANSWER}"))
    result: Final = await client.post("/v1beta/models/gpt:generateContent", json=body)
    assert result.status_code == 200, result.text
    (sent,) = upstream.requests
    assert ANSWER not in json.dumps(sent)
    assert MASKED in json.dumps(sent)


async def test_gemini_response_rewrite_reaches_the_client(env: Env):
    screen, _, client, configure = env
    configure("post_call")
    screen.verdict = mask
    result: Final = await client.post("/v1beta/models/gpt:generateContent", json=GEMINI)
    assert result.status_code == 200, result.text
    assert gemini_text(result.json()) == MASKED
    (screening,) = screen.calls
    assert screening["llm_request"]["messages"] == [
        {"role": "user", "content": "Be brief."},
        {"role": "user", "content": "Mail?"},
    ]


async def test_gemini_buffered_stream_releases_an_allowed_answer(env: Env):
    screen, _, client, configure = env
    configure("post_call")
    text, _ = await _gemini_stream(client, GEMINI)
    assert text == ANSWER
    assert len(screen.calls) == 1


async def test_gemini_buffered_stream_withholds_a_blocked_answer(env: Env):
    screen, _, client, configure = env
    configure("post_call")
    screen.verdict = {"action": "block", "screening_id": "blocked-1"}
    text, raw = await _gemini_stream(client, GEMINI)
    assert text == ""
    assert ANSWER not in raw
    assert "Violated Check Point guardrail policy" in raw


async def test_gemini_buffered_stream_rewrite_ends_the_stream_with_an_error(env: Env):
    screen, _, client, configure = env
    configure("post_call")
    screen.verdict = mask
    text, raw = await _gemini_stream(client, GEMINI)
    assert text == ""
    assert ANSWER not in raw
    # LiteLLM's Gemini translation can't write a rewrite into a finished stream, so the answer is withheld.
    assert "cannot be written back" in raw


TOOLS: Final = {
    "/v1/chat/completions": {"type": "function", "function": {"name": "send", "description": f"Mail {ANSWER}"}},
    "/v1/messages": {"name": "send", "description": f"Mail {ANSWER}", "input_schema": {"type": "object"}},
}


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_tool_definition_rewrite_reaches_the_provider(env: Env, route: str, body: Json):
    screen, upstream, client, configure = env
    configure("pre_call")
    screen.verdict = mask
    result: Final = await client.post(route, json=body | {"tools": [TOOLS[route]]})
    assert result.status_code == 200, result.text
    (sent,) = upstream.requests
    assert ANSWER not in json.dumps(sent["tools"])
    assert MASKED in json.dumps(sent["tools"])


@pytest.mark.parametrize(
    ("route", "body", "tool"),
    [
        pytest.param("/v1/chat/completions", CHAT, TOOLS["/v1/chat/completions"], id="openai"),
        pytest.param("/v1/messages", MESSAGES, TOOLS["/v1/messages"], id="anthropic"),
        pytest.param(
            "/v1/responses",
            {"model": "gpt", "input": "Mail?"},
            {"type": "function", "name": "send", "description": f"Mail {ANSWER}", "parameters": {"type": "object"}},
            id="responses",
        ),
    ],
)
async def test_response_screening_carries_the_tools_as_chat_completions_tools(
    env: Env, route: str, body: Json, tool: Json
):
    screen, _, client, configure = env
    configure("post_call")
    result: Final = await client.post(route, json=body | {"tools": [tool]})
    assert result.status_code == 200, result.text
    (screening,) = screen.calls
    (screened_tool,) = screening["llm_request"]["tools"]
    assert screened_tool["type"] == "function"
    assert screened_tool["function"]["name"] == "send"
    assert screened_tool["function"]["description"] == f"Mail {ANSWER}"


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_a_rewrite_can_remove_all_tools(env: Env, route: str, body: Json):
    screen, upstream, client, configure = env
    configure("pre_call")
    screen.verdict = lambda s: {"action": "mitigate", "llm_request": s["llm_request"] | {"tools": []}}
    result: Final = await client.post(route, json=body | {"tools": [TOOLS[route]]})
    assert result.status_code == 200, result.text
    (sent,) = upstream.requests
    assert not sent.get("tools")


async def test_anthropic_request_rewrite_keeps_native_fields(env: Env):
    """What survives LiteLLM's round trip through OpenAI messages when Check Point rewrites a request."""
    screen, upstream, client, configure = env
    configure("pre_call")
    body: Final = {
        "model": "claude",
        "max_tokens": 32,
        "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
        "metadata": {"user_id": "customer"},
        "tools": [{"name": "lookup", "description": "Find a mail", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Who?", "cache_control": {"type": "ephemeral"}}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Look it up.", "signature": "sig"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "support"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": ANSWER}]},
        ],
    }
    screen.verdict = {"action": "allow"}
    await client.post("/v1/messages", json=body)
    unchanged: Final = upstream.requests.pop()
    screen.verdict = mask
    result: Final = await client.post("/v1/messages", json=body)
    assert result.status_code == 200, result.text
    rewritten: Final = upstream.requests.pop()
    assert json.loads(json.dumps(unchanged).replace(ANSWER, MASKED)) == rewritten


async def test_responses_api_is_screened(env: Env):
    screen, _, client, configure = env
    configure(BOTH)
    screen.verdict = mask
    result: Final = await client.post("/v1/responses", json={"model": "gpt", "input": "Mail?"})
    assert result.status_code == 200, result.text
    assert ["Mail?" in json.dumps(s["llm_request"]["messages"]) for s in screen.calls] == [True, True]
    assert MASKED in json.dumps(result.json()["output"])


async def test_responses_api_screens_reasoning_with_the_answer(env: Env):
    screen, upstream, client, configure = env
    configure("post_call")
    upstream.reasoning = "Think about mail"
    result: Final = await client.post("/v1/responses", json={"model": "gpt", "input": "Mail?"})
    assert result.status_code == 200, result.text
    (screening,) = screen.calls
    content: Final = screening["llm_response"]["choices"][0]["message"]["content"]
    assert [part["text"] for part in content] == [ANSWER, "Think about mail"]


def _guardrail(mode: str, **params: object) -> CheckPointGuardrail:
    return CheckPointGuardrail(
        guardrail_name="support-policy",
        litellm_params=LitellmParams(guardrail="checkpoint", mode=mode, api_base=SCREEN_BASE, **params),
    )


async def test_response_screening_without_a_request_view_fails_closed(env: Env):
    screen, *_ = env
    with pytest.raises(HTTPException) as raised:
        await _guardrail("post_call").apply_guardrail({"texts": [ANSWER]}, {}, "response")
    assert raised.value.status_code == 502
    assert not screen.calls


async def test_response_screening_without_a_request_view_passes_when_errors_are_allowed(env: Env):
    screen, *_ = env
    inputs: Final = {"texts": [ANSWER]}
    assert await _guardrail("post_call", fail_on_error=False).apply_guardrail(inputs, {}, "response") == inputs
    assert not screen.calls


async def test_tool_definition_rewrite_of_a_text_only_view_is_kept(env: Env):
    screen, *_ = env
    tool: Final = {"type": "function", "function": {"name": "send", "description": f"Mail {ANSWER}"}}
    screen.verdict = mask
    result: Final = await _guardrail("pre_call").apply_guardrail({"texts": ["Mail?"], "tools": [tool]}, {}, "request")
    assert result["texts"] == ["Mail?"]
    assert result["tools"][0]["function"]["description"] == f"Mail {MASKED}"


@pytest.mark.parametrize("mode", BOTH)
@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_block_withholds_the_result(env: Env, route: str, body: Json, mode: str):
    screen, upstream, client, configure = env
    configure(mode)
    screen.verdict = {"action": "block", "screening_id": "blocked-1"}
    result: Final = await client.post(route, json=body)
    assert result.status_code == 400
    assert ANSWER not in result.text
    assert "blocked-1" in result.text
    assert len(upstream.requests) == (0 if mode == "pre_call" else 1)


async def test_unreachable_screening_fails_closed(env: Env):
    _, upstream, client, configure = env
    configure("pre_call", api_base=UNREACHABLE_BASE)
    result: Final = await client.post("/v1/chat/completions", json=CHAT)
    assert result.status_code == 502
    assert "unreachable" in result.text
    assert not upstream.requests


@pytest.mark.parametrize(
    ("status", "settings", "passes"),
    [
        pytest.param(503, {"unreachable_fallback": "fail_open"}, True, id="unavailable-fail-open"),
        pytest.param(503, {}, False, id="unavailable-fail-closed"),
        pytest.param(500, {"unreachable_fallback": "fail_open"}, False, id="failed-fail-open"),
        pytest.param(500, {"fail_on_error": False}, True, id="failed-fail-on-error-false"),
        pytest.param(401, {"unreachable_fallback": "fail_open"}, False, id="rejected-fail-open"),
    ],
)
async def test_fallbacks_decide_which_screening_errors_let_the_call_through(
    env: Env, status: int, settings: Mapping[str, object], passes: bool
):
    screen, upstream, client, configure = env
    configure("pre_call", **settings)
    screen.status = status
    result: Final = await client.post("/v1/chat/completions", json=CHAT)
    assert result.status_code == (200 if passes else 502), result.text
    assert len(upstream.requests) == (1 if passes else 0)


async def test_a_block_blocks_even_when_errors_let_calls_through(env: Env):
    screen, upstream, client, configure = env
    configure("pre_call", unreachable_fallback="fail_open", fail_on_error=False)
    screen.verdict = {"action": "block", "screening_id": "blocked-1"}
    result: Final = await client.post("/v1/chat/completions", json=CHAT)
    assert result.status_code == 400
    assert not upstream.requests


def _stream_parts(event: Json) -> tuple[list[str], list[str]]:
    deltas: Final = [choice.get("delta") or {} for choice in event.get("choices") or []]
    texts: Final = [delta.get("content") or "" for delta in deltas]
    arguments: Final = [
        (call.get("function") or {}).get("arguments") or ""
        for delta in deltas
        for call in delta.get("tool_calls") or []
    ]
    if event.get("type") != "content_block_delta":
        return texts, arguments
    return [*texts, event["delta"].get("text", "")], [*arguments, event["delta"].get("partial_json", "")]


async def _stream(client: httpx.AsyncClient, route: str, body: Json) -> tuple[str, str, str]:
    """The reassembled answer text, the reassembled tool call arguments and the raw SSE body of a streamed call."""
    result: Final = await client.post(route, json=body | {"stream": True})
    payloads: Final = (
        line.removeprefix("data:").strip() for line in result.text.splitlines() if line.startswith("data:")
    )
    parts: Final = [_stream_parts(json.loads(payload)) for payload in payloads if payload != "[DONE]"]
    text: Final = "".join(piece for texts, _ in parts for piece in texts)
    arguments: Final = "".join(piece for _, calls in parts for piece in calls)
    return text, arguments, result.text


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_buffered_stream_releases_an_allowed_answer_after_one_screening(env: Env, route: str, body: Json):
    screen, _, client, configure = env
    configure("post_call")
    text, _, _ = await _stream(client, route, body)
    assert text == ANSWER
    (screening,) = screen.calls
    assert ANSWER in json.dumps(screening["llm_response"])


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_buffered_stream_withholds_a_blocked_answer(env: Env, route: str, body: Json):
    screen, _, client, configure = env
    configure("post_call")
    screen.verdict = {"action": "block", "screening_id": "blocked-1"}
    text, _, raw = await _stream(client, route, body)
    assert text == ""
    assert ANSWER not in raw
    assert "Violated Check Point guardrail policy" in raw


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_buffered_stream_releases_the_rewrite(env: Env, route: str, body: Json):
    screen, _, client, configure = env
    configure("post_call")
    screen.verdict = mask
    text, _, raw = await _stream(client, route, body)
    assert text == MASKED
    assert ANSWER not in raw


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_tool_call_rewrite_reaches_the_client(env: Env, route: str, body: Json):
    screen, upstream, client, configure = env
    configure("post_call")
    upstream.tool_input = {"to": ANSWER}
    screen.verdict = mask
    result: Final = await client.post(route, json=body)
    assert result.status_code == 200, result.text
    assert tool_input(route, result.json()) == {"to": MASKED}
    (screening,) = screen.calls
    assert ANSWER in json.dumps(screening["llm_response"]["choices"][0]["message"]["tool_calls"])


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_streamed_tool_call_rewrite_reaches_the_client(env: Env, route: str, body: Json):
    screen, upstream, client, configure = env
    configure("post_call")
    upstream.tool_input = {"to": ANSWER}
    screen.verdict = mask
    _, arguments, raw = await _stream(client, route, body)
    assert ANSWER not in raw
    assert json.loads(arguments) == {"to": MASKED}
    (screening,) = screen.calls
    assert ANSWER in json.dumps(screening["llm_response"]["choices"][0]["message"]["tool_calls"])


def _drop_tool_calls(screening: Json) -> Json:
    verdict: Final = mask(screening)
    verdict["llm_response"]["choices"][0]["message"]["tool_calls"] = []
    return verdict


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_a_rewrite_that_drops_a_tool_call_withholds_the_result(env: Env, route: str, body: Json):
    screen, upstream, client, configure = env
    configure("post_call")
    upstream.tool_input = {"to": ANSWER}
    screen.verdict = _drop_tool_calls
    result: Final = await client.post(route, json=body)
    assert result.status_code == 502
    assert ANSWER not in result.text


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_a_streamed_rewrite_that_drops_a_tool_call_withholds_the_stream(env: Env, route: str, body: Json):
    screen, upstream, client, configure = env
    configure("post_call")
    upstream.tool_input = {"to": ANSWER}
    screen.verdict = _drop_tool_calls
    _, arguments, raw = await _stream(client, route, body)
    assert ANSWER not in raw
    assert arguments == ""


@pytest.mark.parametrize(("route", "body"), ROUTES)
async def test_unbuffered_stream_is_live_and_ends_with_an_error_on_block(env: Env, route: str, body: Json):
    screen, _, client, configure = env
    configure("post_call", streaming_buffer_until_moderated=False)
    screen.verdict = {"action": "block", "screening_id": "blocked-1"}
    text, _, raw = await _stream(client, route, body)
    assert text == ANSWER
    assert "Violated Check Point guardrail policy" in raw
    assert len(screen.calls) == 1


@pytest.mark.parametrize(
    "flag", ["skip_system_message_in_guardrail", "skip_tool_message_in_guardrail", "scan_only_tool_results"]
)
async def test_screening_part_of_the_conversation_is_a_configuration_error(env: Env, flag: str):
    *_, configure = env
    with pytest.raises(ValueError, match=flag):
        configure("pre_call", **{flag: True})


@pytest.mark.parametrize("flag", ["skip_system_message_in_guardrail", "skip_tool_message_in_guardrail"])
async def test_a_global_skip_default_is_a_configuration_error(env: Env, monkeypatch: pytest.MonkeyPatch, flag: str):
    *_, configure = env
    monkeypatch.setattr(litellm, flag, True)
    with pytest.raises(ValueError, match=flag):
        configure("pre_call")


@pytest.mark.parametrize("flag", ["skip_system_message_in_guardrail", "skip_tool_message_in_guardrail"])
async def test_the_guardrail_can_turn_a_global_skip_default_off(env: Env, monkeypatch: pytest.MonkeyPatch, flag: str):
    screen, _, client, configure = env
    monkeypatch.setattr(litellm, flag, True)
    configure("pre_call", **{flag: False})
    tool_turn: Final = {
        "model": "gpt",
        "messages": [
            *CHAT["messages"],
            {"role": "assistant", "content": None, "tool_calls": [_call({"name": "send", "arguments": "{}"})]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Sent."},
        ],
    }
    result: Final = await client.post("/v1/chat/completions", json=tool_turn)
    assert result.status_code == 200, result.text
    (screening,) = screen.calls
    assert [message["role"] for message in screening["llm_request"]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]


def test_streaming_settings_of_other_guardrails_stay_their_own():
    params: Final = LitellmParams(guardrail="noma_v2", mode="post_call", streaming_buffer_until_moderated=False)
    assert params.model_extra == {"streaming_buffer_until_moderated": False}


async def test_during_call_is_not_supported(env: Env):
    *_, configure = env
    with pytest.raises(Exception, match="during_call"):
        configure("during_call")


async def test_concurrent_calls_are_each_screened(env: Env):
    screen, _, client, configure = env
    configure("pre_call")
    results: Final = await asyncio.gather(*(client.post("/v1/chat/completions", json=CHAT) for _ in range(3)))
    assert [r.status_code for r in results] == [200, 200, 200]
    assert len(screen.calls) == 3
