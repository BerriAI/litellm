import asyncio
import functools
import json
import queue
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger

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


def _fim_stream_body_with_usage(usage_on_own_chunk: bool, usage: Mapping[str, object] = _USAGE) -> bytes:
    final: Final[dict[str, object]] = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
                                       "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]}
    chunks: Final[tuple[dict[str, object], ...]] = (
        {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "return 1"}, "finish_reason": None}]},
        *(
            (final, {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
                     "choices": [], "usage": usage})
            if usage_on_own_chunk
            else ({**final, "usage": usage},)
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage",
    [
        {},
        {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
        {"prompt_tokens": None, "completion_tokens": 7, "total_tokens": None},
        {"service_tier": "standard"},
    ],
    ids=["empty", "null", "partly-null", "no-counts"],
)
async def test_fim_stream_keeps_the_token_estimate_when_the_server_sends_usage_missing_a_count(
    usage: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://codestral.mistral.ai/v1/fim/completions").mock(
        return_value=httpx.Response(200, content=_fim_stream_body_with_usage(usage_on_own_chunk=False, usage=usage))
    )

    prompt_tokens, completion_tokens = (await _streamed_usage(sync_stream=False))[-1]

    assert prompt_tokens > 0
    assert completion_tokens > 0


_CACHED_USAGE: Final = {**_USAGE, "prompt_tokens_details": {"cached_tokens": 1400}}


class _LoggedCosts(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.costs: Final = queue.Queue[object]()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.costs.put(kwargs["response_cost"])


def _fim_reply_with_cached_usage(request: httpx.Request, reply_model: str = "codestral-latest") -> httpx.Response:
    if json.loads(request.content).get("stream"):
        return httpx.Response(200, content=_fim_stream_body_with_usage(usage_on_own_chunk=False, usage=_CACHED_USAGE))
    return httpx.Response(
        200,
        json={"id": "c1", "object": "chat.completion", "created": 1, "model": reply_model,
              "choices": [{"index": 0, "message": {"role": "assistant", "content": "return 1"}, "finish_reason": "stop"}],
              "usage": _CACHED_USAGE},
    )


async def _logged_cost(
    capture: _LoggedCosts, stream: bool, model: str = "text-completion-codestral/codestral-latest"
) -> object:
    response: Final = await litellm.atext_completion(
        model=model,
        prompt="def f(",
        stream=stream,
        api_key="codestral-key",
        max_retries=0,
    )
    if isinstance(response, litellm.TextCompletionStreamWrapper):
        _ = [chunk async for chunk in response]
    return await asyncio.to_thread(capture.costs.get, timeout=10)


@pytest.mark.asyncio
async def test_fim_stream_bills_cached_prompt_tokens_like_the_non_streamed_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://codestral.mistral.ai/v1/fim/completions").mock(side_effect=_fim_reply_with_cached_usage)

    streamed_chunks: Final = await _fim_stream_chunks(sync_stream=False, stream_options={"include_usage": True})
    streamed_usage: Final = streamed_chunks[-1].usage

    assert isinstance(streamed_usage, litellm.Usage)
    assert streamed_usage.prompt_tokens_details is not None
    assert streamed_usage.prompt_tokens_details.cached_tokens == 1400

    capture: Final = _LoggedCosts()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    streamed_cost: Final = await _logged_cost(capture, stream=True)
    non_streamed_cost: Final = await _logged_cost(capture, stream=False)

    assert isinstance(non_streamed_cost, float) and non_streamed_cost > 0
    assert streamed_cost == pytest.approx(non_streamed_cost)


@pytest.mark.asyncio
async def test_fim_stream_on_the_retired_codestral_name_bills_like_the_non_streamed_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    # Mistral answers codestral-2405 requests as codestral-latest (direct FIM call, 2026-12-09)
    respx_mock.post("https://codestral.mistral.ai/v1/fim/completions").mock(side_effect=_fim_reply_with_cached_usage)
    capture: Final = _LoggedCosts()
    monkeypatch.setattr(litellm, "callbacks", [capture])

    streamed_cost: Final = await _logged_cost(capture, stream=True, model="text-completion-codestral/codestral-2405")
    non_streamed_cost: Final = await _logged_cost(
        capture, stream=False, model="text-completion-codestral/codestral-2405"
    )

    assert isinstance(non_streamed_cost, float) and non_streamed_cost > 0
    assert streamed_cost == pytest.approx(non_streamed_cost)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["codestral-2508", "mistral-code-latest", "mistral-code-fim-latest"])
async def test_fim_on_a_codestral_alias_bills_the_same_streamed_or_not(
    model: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    # Mistral echoes these names back as the response model (direct FIM calls, 2026-12-10)
    respx_mock.post("https://codestral.mistral.ai/v1/fim/completions").mock(
        side_effect=functools.partial(_fim_reply_with_cached_usage, reply_model=model)
    )
    capture: Final = _LoggedCosts()
    monkeypatch.setattr(litellm, "callbacks", [capture])

    streamed_cost: Final = await _logged_cost(capture, stream=True, model=f"text-completion-codestral/{model}")
    non_streamed_cost: Final = await _logged_cost(capture, stream=False, model=f"text-completion-codestral/{model}")

    assert isinstance(non_streamed_cost, float) and non_streamed_cost > 0
    assert streamed_cost == pytest.approx(non_streamed_cost)
