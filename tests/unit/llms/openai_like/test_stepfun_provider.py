import json
from typing import Final, Literal

import pytest
import respx

import litellm
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import Choices, ModelResponse

_MODEL: Final = "stepfun/step-5"
_REPLY: Final = {"id": "chatcmpl-step-5", "created": 1_790_000_000, "model": "step-5"}
_EXPECTED_REQUEST: Final = {
    "model": "step-5",
    "messages": [{"role": "user", "content": "Say hello"}],
    "max_tokens": 64,
}


@pytest.mark.parametrize("reasoning_effort", ("low", "medium", "high", "xhigh", "max"))
def test_stepfun_chat_completion_preserves_reasoning_effort_and_maps_token_limit(
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"], monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key: Final = "<API_KEY>"
    monkeypatch.setenv("STEPFUN_API_KEY", api_key)
    monkeypatch.delenv("STEP_API_KEY", raising=False)
    monkeypatch.delenv("STEPFUN_API_BASE", raising=False)

    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.stepfun.ai/v1/chat/completions").respond(
            200,
            json={
                **_REPLY,
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            },
        )
        response: Final = litellm.completion(
            model=_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort=reasoning_effort,
        )

    assert route.call_count == 1
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {api_key}"
    assert json.loads(request.content) == {**_EXPECTED_REQUEST, "reasoning_effort": reasoning_effort}
    assert isinstance(response, ModelResponse)
    choice: Final = response.choices[0]
    assert isinstance(choice, Choices)
    assert choice.message.content == "Hello"


def test_stepfun_stream_uses_base_override_and_omits_unspecified_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key: Final = "<API_KEY>"
    api_base: Final = "https://api.stepfun.com/v1"
    monkeypatch.delenv("STEPFUN_API_KEY", raising=False)
    monkeypatch.setenv("STEP_API_KEY", api_key)
    monkeypatch.setenv("STEPFUN_API_BASE", api_base)
    chunk: Final = {**_REPLY, "object": "chat.completion.chunk"}
    delta: Final = {"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}
    stop: Final = {"index": 0, "delta": {}, "finish_reason": "stop"}
    events: Final = (
        f"data: {json.dumps({**chunk, 'choices': [delta]})}\n\n"
        f"data: {json.dumps({**chunk, 'choices': [stop]})}\n\n"
        "data: [DONE]\n\n"
    )

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{api_base}/chat/completions").respond(
            200, headers={"content-type": "text/event-stream"}, content=events.encode()
        )
        response: Final = litellm.completion(
            model=_MODEL, messages=[{"role": "user", "content": "Say hello"}], max_completion_tokens=64, stream=True
        )
        assert isinstance(response, CustomStreamWrapper)
        choices: Final = tuple(chunk.choices[0] for chunk in response if chunk.choices)

    assert route.call_count == 1
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {api_key}"
    assert json.loads(request.content) == {**_EXPECTED_REQUEST, "stream": True}
    assert "".join(choice.delta.content or "" for choice in choices) == "Hello"
    assert choices[-1].finish_reason == "stop"
