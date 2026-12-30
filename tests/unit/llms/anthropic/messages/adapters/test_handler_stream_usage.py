import json
from collections.abc import AsyncIterator, Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import Router

_XAI_CHAT_URL: Final = "https://api.x.ai/v1/chat/completions"
_PROVIDER_USAGE: Final = {"prompt_tokens": 1283, "completion_tokens": 268, "total_tokens": 1551}


def _chunk(**fields: object) -> str:
    return "data: " + json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", **fields})


def _provider_stream(request: httpx.Request) -> httpx.Response:
    stream_options: Final = json.loads(request.read()).get("stream_options")
    sends_usage: Final = isinstance(stream_options, dict) and stream_options.get("include_usage") is True
    frames: Final = (
        _chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": "27"}, "finish_reason": None}]),
        _chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        *((_chunk(choices=[], usage=_PROVIDER_USAGE),) if sends_usage else ()),
        "data: [DONE]",
    )
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="\n\n".join(frames) + "\n\n")


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


async def _streamed_usage(extra_body: Mapping[str, object]) -> Mapping[str, object]:
    return await _message_delta_usage(
        await litellm.anthropic.messages.acreate(
            model="xai/grok-4.7-latest",
            api_key="fake-key",
            max_tokens=256,
            stream=True,
            messages=[{"role": "user", "content": "How many sheep are left?"}],
            extra_body=dict(extra_body),
        )
    )


async def _message_delta_usage(stream: AsyncIterator[bytes]) -> Mapping[str, object]:
    sse: Final = b"".join([chunk async for chunk in stream])
    events: Final = [
        json.loads(line.removeprefix(b"data: ")) for line in sse.splitlines() if line.startswith(b"data: ")
    ]
    return next(event["usage"] for event in reversed(events) if event.get("type") == "message_delta")


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "stream_options",
    [
        pytest.param({"include_usage": False}, id="include-usage-false"),
        pytest.param(None, id="null"),
        pytest.param({"continuous_usage_stats": False}, id="no-include-usage-key"),
        pytest.param("not-an-object", id="malformed"),
    ],
)
async def test_extra_body_stream_options_cannot_turn_off_the_provider_usage_a_bridged_stream_bills(
    respx_mock: respx.MockRouter, stream_options: object
) -> None:
    respx_mock.post(_XAI_CHAT_URL).mock(side_effect=_provider_stream)

    usage: Final = await _streamed_usage({"stream_options": stream_options})

    assert usage["input_tokens"] == _PROVIDER_USAGE["prompt_tokens"]
    assert usage["output_tokens"] == _PROVIDER_USAGE["completion_tokens"]


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=True)
async def test_a_deployments_extra_body_stream_options_cannot_turn_off_the_provider_usage_a_bridged_stream_bills(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_XAI_CHAT_URL).mock(side_effect=_provider_stream)
    router: Final = Router(
        model_list=[
            {
                "model_name": "grok",
                "litellm_params": {
                    "model": "xai/grok-4.7-latest",
                    "api_key": "fake-key",
                    "extra_body": {"stream_options": {"include_obfuscation": False}},
                },
            }
        ]
    )

    usage: Final = await _message_delta_usage(
        await router.aanthropic_messages(
            model="grok",
            max_tokens=256,
            stream=True,
            messages=[{"role": "user", "content": "How many sheep are left?"}],
        )
    )

    assert usage["input_tokens"] == _PROVIDER_USAGE["prompt_tokens"]
    assert usage["output_tokens"] == _PROVIDER_USAGE["completion_tokens"]


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=True)
async def test_a_bridged_stream_keeps_the_callers_other_extra_body_and_stream_options_keys(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_XAI_CHAT_URL).mock(side_effect=_provider_stream)

    await _streamed_usage(
        {"stream_options": {"include_usage": False, "include_obfuscation": False}, "search_parameters": {"mode": "off"}}
    )

    sent: Final = json.loads(route.calls.last.request.read())
    assert sent["stream_options"] == {"include_usage": True, "include_obfuscation": False}
    assert sent["search_parameters"] == {"mode": "off"}


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=True)
async def test_a_non_streamed_bridged_call_sends_extra_body_stream_options_as_the_caller_set_them(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_XAI_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "27"}, "finish_reason": "stop"}],
                "usage": _PROVIDER_USAGE,
            },
        )
    )

    await litellm.anthropic.messages.acreate(
        model="xai/grok-4.7-latest",
        api_key="fake-key",
        max_tokens=256,
        messages=[{"role": "user", "content": "How many sheep are left?"}],
        extra_body={"stream_options": {"include_usage": False}},
    )

    assert json.loads(route.calls.last.request.read())["stream_options"] == {"include_usage": False}
