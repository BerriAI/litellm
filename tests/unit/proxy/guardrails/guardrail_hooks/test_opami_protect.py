import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from types import MappingProxyType
from typing import Final

import httpx
import pytest

import litellm
from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.opami_protect.opami_protect import OpamiProtectGuardrail
from litellm.proxy.utils import ProxyLogging
from litellm.types.llms.openai import OutputTextDeltaEvent, ResponsesAPIStreamEvents
from litellm.types.utils import ChatCompletionMessageToolCall, Choices, Function, Message, ModelResponse

NAMES: Final = MappingProxyType(
    {
        "Ana Silva": "PERSON",
        "Bruno Costa": "PERSON",
        'Rui "Ruca" Matos': "PERSON",
        "ana@example.com": "EMAIL",
    }
)


def _status_error(status: int, headers: Mapping[str, str]) -> httpx.HTTPStatusError:
    request: Final = httpx.Request("POST", "https://opami.test/v1/detect")
    response: Final = httpx.Response(status, headers=dict(headers), request=request)
    return httpx.HTTPStatusError("refused", request=request, response=response)


class FakeOpami:
    """Answers `/v1/detect` like the Opami API: one label per spelling, carried in the caller's table."""

    def __init__(self, names: Mapping[str, str] = NAMES, statuses: Sequence[int] = ()) -> None:
        self.names = {**names, **{json.dumps(name)[1:-1]: kind for name, kind in names.items()}}
        self.statuses = list(statuses)
        self.requests: list[dict] = []

    async def post(self, url: str, headers: dict, json: dict, timeout: object) -> httpx.Response:
        self.requests.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if self.statuses:
            raise _status_error(self.statuses.pop(0), {"Retry-After": "0"})
        if len(json["text"]) > 20_000:
            raise _status_error(413, {})
        table = [dict(entry) for entry in json.get("labels", {}).get("entries", [])]
        known = {entry["text"]: entry["placeholder"] for entry in table}
        spellings = sorted({*self.names, *known}, key=len, reverse=True)
        found: dict[str, str] = {}

        def label(match: re.Match) -> str:
            spelling = match.group(0)
            if spelling not in known:
                kind = self.names[spelling]
                taken = [int(e["placeholder"][:-1].rsplit("_", 1)[1]) for e in table if f"[{kind}_" in e["placeholder"]]
                known[spelling] = f"[{kind}_{max(taken, default=0) + 1}]"
                table.append({"placeholder": known[spelling], "text": spelling, "type": kind.lower()})
            found[known[spelling]] = spelling
            return known[spelling]

        hidden = re.sub("|".join(map(re.escape, spellings)), label, json["text"])
        body = {
            "placeholder_text": hidden,
            "placeholders": [{"placeholder": p, "text": t} for p, t in found.items()],
            "labels": {"language": None, "entries": table},
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    @property
    def texts(self) -> list[str]:
        return [request["json"]["text"] for request in self.requests]


def _guardrail(api: FakeOpami, **options: object) -> OpamiProtectGuardrail:
    return OpamiProtectGuardrail(
        **{
            "api_key": "<API_KEY>",
            "api_base": "https://opami.test",
            "async_handler": api,
            "guardrail_name": "opami-protect",
            "event_hook": ["pre_call", "post_call"],
            "default_on": True,
            **options,
        }
    )


class Proxy:
    """One request through LiteLLM's own proxy hooks, the way every route reaches a guardrail."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, guardrail: OpamiProtectGuardrail, route: str) -> None:
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        self.logging = ProxyLogging(user_api_key_cache=DualCache())
        self.auth = UserAPIKeyAuth(request_route=route)

    async def hide(self, data: dict, call_type: str = "acompletion") -> dict:
        return await self.logging.pre_call_hook(user_api_key_dict=self.auth, data=data, call_type=call_type)

    async def restore(self, data: dict, response: object) -> object:
        return await self.logging.post_call_success_hook(data=data, response=response, user_api_key_dict=self.auth)

    async def stream(self, data: dict, chunks: Sequence[object]) -> list:
        async def upstream() -> AsyncIterator[object]:
            for chunk in chunks:
                yield chunk

        return [
            chunk
            async for chunk in self.logging.async_post_call_streaming_iterator_hook(
                response=upstream(), user_api_key_dict=self.auth, request_data=data
            )
        ]


def _chat(*contents: str) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": content} for content in contents]}


def _reply(content: str | None = None, tool_arguments: str | None = None) -> ModelResponse:
    calls = (
        [ChatCompletionMessageToolCall(id="call_1", function=Function(name="send", arguments=tool_arguments))]
        if tool_arguments is not None
        else None
    )
    message = Message(role="assistant", content=content, tool_calls=calls)
    return ModelResponse(choices=[Choices(index=0, message=message)])


def _sse(event: dict) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def _sse_deltas(frames: Sequence[bytes], field: str) -> str:
    events = (
        json.loads(line[len("data:") :])
        for line in b"".join(frames).decode().split("\n")
        if line.startswith("data:")
    )
    return "".join(event["delta"].get(field, "") for event in events if event["type"] == "content_block_delta")


@pytest.mark.asyncio
async def test_tool_call_arguments_are_hidden_and_restored(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    data = _chat("Write to them")
    data["messages"].append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "send", "arguments": '{"to": "Ana Silva"}'}}
            ],
        }
    )

    sent = await proxy.hide(data)
    answer = await proxy.restore(data, _reply(tool_arguments='{"to": "[PERSON_1]"}'))

    assert sent["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"to": "[PERSON_1]"}'
    assert json.loads(answer.choices[0].message.tool_calls[0].function.arguments) == {"to": "Ana Silva"}


@pytest.mark.asyncio
async def test_a_request_over_the_api_limit_is_split_and_keeps_one_label_per_person(monkeypatch):
    api = FakeOpami()
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")
    long_text = "Ana Silva " + "word " * 6000 + "Ana Silva"

    sent = await proxy.hide(_chat(long_text))

    assert sent["messages"][0]["content"] == long_text.replace("Ana Silva", "[PERSON_1]")
    assert max(map(len, api.texts)) <= 18_000


@pytest.mark.asyncio
async def test_a_busy_api_is_retried(monkeypatch):
    api = FakeOpami(statuses=[429])
    proxy = Proxy(monkeypatch, _guardrail(api), "/v1/chat/completions")

    sent = await proxy.hide(_chat("Call Ana Silva"))

    assert sent["messages"][0]["content"] == "Call [PERSON_1]"
    assert len(api.requests) == 2


@pytest.mark.asyncio
async def test_a_messages_stream_is_restored(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/messages")
    data = {**_chat("Call Ana Silva"), "stream": True, "litellm_metadata": {}}
    await proxy.hide(data, "anthropic_messages")
    frames = [
        _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}})
        for part in ("Call [PER", "SON_1] now")
    ]

    out = await proxy.stream(data, [*frames, _sse({"type": "content_block_stop", "index": 0})])

    assert _sse_deltas(out, "text") == "Call Ana Silva now"


@pytest.mark.asyncio
async def test_a_responses_stream_is_restored(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/responses")
    data = {"model": "m", "input": "Call Ana Silva", "stream": True, "litellm_metadata": {}}
    await proxy.hide(data, "aresponses")
    events = [
        OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta=part,
        )
        for part in ("Call [PER", "SON_1] now")
    ]

    out = await proxy.stream(data, events)

    assert "".join(event.delta for event in out) == "Call Ana Silva now"


@pytest.mark.asyncio
async def test_the_answer_is_restored_in_a_copy(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    data = _chat("Call Ana Silva")
    await proxy.hide(data)
    reply = _reply("Calling [PERSON_1]")

    answer = await proxy.restore(data, reply)

    assert answer.choices[0].message.content == "Calling Ana Silva"
    assert reply.choices[0].message.content == "Calling [PERSON_1]", "LiteLLM caches the object it handed over"


@pytest.mark.asyncio
async def test_a_label_the_user_typed_stays_as_typed(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    data = _chat("Ana Silva asked what [PERSON_1] means")

    sent = await proxy.hide(data)
    answer = await proxy.restore(data, _reply("[PERSON_2] asked about [PERSON_1]"))

    assert sent["messages"][0]["content"] == "[PERSON_2] asked what [PERSON_1] means"
    assert answer.choices[0].message.content == "Ana Silva asked about [PERSON_1]"


@pytest.mark.asyncio
async def test_text_outside_the_messages_is_hidden(monkeypatch):
    proxy = Proxy(monkeypatch, _guardrail(FakeOpami()), "/v1/chat/completions")
    data = {
        **_chat("hello"),
        "user": "ana@example.com",
        "tools": [{"type": "function", "function": {"name": "send", "description": "Mails Bruno Costa"}}],
        "extra_body": {"messages": [{"role": "user", "content": "I am Ana Silva"}]},
    }

    sent = await proxy.hide(data)

    outbound = json.dumps({key: sent[key] for key in ("messages", "user", "tools", "extra_body")})
    assert not [name for name in NAMES if name in outbound]
