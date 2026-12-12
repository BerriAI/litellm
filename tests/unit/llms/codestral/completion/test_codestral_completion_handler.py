import json
from typing import Final

import httpx
import pytest
import respx

import litellm

_LINE_SEPARATED_TEXT: Final = "before\u2028between\u2029after"


def _fim_stream_body(text: str) -> bytes:
    chunks: Final = (
        {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
         "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]},
    )
    events: Final = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks)
    return f"{events}data: [DONE]\n\n".encode()


async def _fim_stream(sync_stream: bool, stream_options: dict[str, bool] | None) -> litellm.TextCompletionStreamWrapper:
    response: Final = (
        litellm.text_completion(
            model="text-completion-codestral/codestral-latest",
            prompt="def f(",
            stream=True,
            stream_options=stream_options,
            api_key="codestral-key",
            max_retries=0,
        )
        if sync_stream
        else await litellm.atext_completion(
            model="text-completion-codestral/codestral-latest",
            prompt="def f(",
            stream=True,
            stream_options=stream_options,
            api_key="codestral-key",
            max_retries=0,
        )
    )
    assert isinstance(response, litellm.TextCompletionStreamWrapper)
    return response


async def _fim_stream_chunks(
    sync_stream: bool, stream_options: dict[str, bool] | None = None
) -> list[litellm.TextCompletionResponse]:
    stream: Final = await _fim_stream(sync_stream, stream_options)
    return list(stream) if sync_stream else [chunk async for chunk in stream]


async def _streamed_texts(sync_stream: bool) -> list[str | None]:
    return [chunk.choices[0].text for chunk in await _fim_stream_chunks(sync_stream)]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False])
async def test_fim_stream_keeps_unicode_line_separators_inside_a_delta(
    sync_stream: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://codestral.mistral.ai/v1/fim/completions").mock(
        return_value=httpx.Response(200, content=_fim_stream_body(_LINE_SEPARATED_TEXT))
    )

    texts: Final = await _streamed_texts(sync_stream)

    assert texts == [_LINE_SEPARATED_TEXT, None]
    assert json.loads(route.calls.last.request.content)["stream"] is True


_USAGE: Final = {"prompt_tokens": 1500, "completion_tokens": 7, "total_tokens": 1507}


def _fim_stream_body_with_usage(usage_on_own_chunk: bool) -> bytes:
    final: Final[dict[str, object]] = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
                                       "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]}
    chunks: Final[tuple[dict[str, object], ...]] = (
        {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "return 1"}, "finish_reason": None}]},
        *(
            (final, {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
                     "choices": [], "usage": _USAGE})
            if usage_on_own_chunk
            else ({**final, "usage": _USAGE},)
        ),
    )
    events: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return f"{events}data: [DONE]\n\n".encode()


async def _streamed_usage(sync_stream: bool) -> list[tuple[int, int]]:
    return [
        (usage.prompt_tokens, usage.completion_tokens)
        for chunk in await _fim_stream_chunks(sync_stream, stream_options={"include_usage": True})
        if isinstance(usage := getattr(chunk, "usage", None), litellm.Usage)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False])
@pytest.mark.parametrize("usage_on_own_chunk", [False, True])
async def test_fim_stream_reports_the_usage_mistral_sends(
    sync_stream: bool, usage_on_own_chunk: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://codestral.mistral.ai/v1/fim/completions").mock(
        return_value=httpx.Response(200, content=_fim_stream_body_with_usage(usage_on_own_chunk))
    )

    assert (await _streamed_usage(sync_stream))[-1] == (1500, 7)
