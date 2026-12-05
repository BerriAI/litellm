import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.bedrock.common_utils import get_bedrock_chat_config
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

OPENAI_CHAT_BODY_MODELS: Final = (
    "qwen.qwen3-32b-v1:0",
    "qwen.qwen3-coder-480b-a35b-v1:0",
    "mistral.mistral-large-3-675b-instruct",
    "mistral.voxtral-mini-3b-2507",
)
PROMPT_BODY_MODELS: Final = (
    "invoke/mistral.mistral-7b-instruct-v0:2",
    "invoke/mistral.mixtral-8x7b-instruct-v0:1",
    "invoke/mistral.mistral-large-2407-v1:0",
    "invoke/us.mistral.pixtral-large-2502-v1:0",
    "qwen3/arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123",
)
MESSAGES: Final = ({"role": "user", "content": "Say hi in one word"},)


@pytest.fixture
def fake_aws_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)


def _chat_completion(model_id: str, content: str = "Hello!") -> Mapping[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1795635566,
        "model": model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20},
    }


def _handle_recording(requests: list[httpx.Request], model_id: str):
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_chat_completion(model_id))

    return handle


@pytest.mark.parametrize("model_id", OPENAI_CHAT_BODY_MODELS)
def test_invoke_sends_the_openai_chat_body_and_reads_the_chat_completion(fake_aws_env: None, model_id: str) -> None:
    requests: Final[list[httpx.Request]] = []
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_handle_recording(requests, model_id))))

    response: Final = litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=list(MESSAGES),
        max_tokens=16,
        aws_region_name="us-east-1",
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/invoke")
    assert json.loads(requests[0].content) == {"messages": list(MESSAGES), "max_completion_tokens": 16}
    assert response.choices[0].message.content == "Hello!"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (17, 3)


@pytest.mark.parametrize("model_id", ["qwen.qwen3-32b-v1:0", "qwen.qwen3-235b-a22b-2507-v1:0"])
def test_qwen3_inline_reasoning_moves_to_reasoning_content(fake_aws_env: None, model_id: str) -> None:
    reply: Final = _chat_completion(model_id, "<reasoning>91 is 7 times 13</reasoning>No.")
    client: Final = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    )

    response: Final = litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=list(MESSAGES),
        reasoning_effort="high",
        aws_region_name="us-east-1",
        client=client,
    )

    message: Final = response.choices[0].message
    assert (message.reasoning_content, message.content) == ("91 is 7 times 13", "No.")


@pytest.mark.asyncio
async def test_async_invoke_sends_the_openai_chat_body(fake_aws_env: None) -> None:
    requests: Final[list[httpx.Request]] = []
    model_id: Final = "mistral.mistral-large-3-675b-instruct"
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_handle_recording(requests, model_id)))

    response: Final = await litellm.acompletion(
        model=f"bedrock/invoke/{model_id}",
        messages=list(MESSAGES),
        temperature=0.2,
        aws_region_name="us-east-1",
        client=client,
    )

    assert json.loads(requests[0].content) == {"messages": list(MESSAGES), "temperature": 0.2}
    assert response.choices[0].message.content == "Hello!"


@pytest.mark.parametrize("model", PROMPT_BODY_MODELS)
def test_models_that_only_take_the_prompt_body_keep_it(model: str) -> None:
    body: Final = get_bedrock_chat_config(model).transform_request(
        model=model, messages=list(MESSAGES), optional_params={}, litellm_params={}, headers={}
    )

    assert "prompt" in body
    assert "messages" not in body


@pytest.mark.parametrize("model_id", ["qwen.qwen3-32b-v1:0", "mistral.mistral-large-3-675b-instruct"])
def test_logit_bias_is_refused_or_dropped_before_reaching_aws(fake_aws_env: None, model_id: str) -> None:
    requests: Final[list[httpx.Request]] = []
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_handle_recording(requests, model_id))))
    request: Final = {
        "model": f"bedrock/invoke/{model_id}",
        "messages": list(MESSAGES),
        "logit_bias": {"1": 1},
        "aws_region_name": "us-east-1",
        "client": client,
    }

    with pytest.raises(litellm.UnsupportedParamsError, match="logit_bias"):
        litellm.completion(**request)
    assert requests == []

    litellm.completion(**request, drop_params=True)

    assert "logit_bias" not in json.loads(requests[0].content)


@pytest.mark.parametrize("model_id", ["qwen.qwen3-235b-a22b-2507-v1:0", "mistral.devstral-2-123b"])
def test_logit_bias_reaches_aws_for_models_that_take_it(fake_aws_env: None, model_id: str) -> None:
    requests: Final[list[httpx.Request]] = []
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_handle_recording(requests, model_id))))

    litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=list(MESSAGES),
        logit_bias={"1": 1},
        aws_region_name="us-west-2",
        client=client,
    )

    assert json.loads(requests[0].content)["logit_bias"] == {"1": 1}


def _tool_result_turn(tool_call_id: str) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": tool_call_id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": tool_call_id, "content": "18C and sunny"},
    ]


def _sent_tool_call_ids(request: httpx.Request) -> tuple[str, str]:
    assistant, tool = json.loads(request.content)["messages"][1:]
    return assistant["tool_calls"][0]["id"], tool["tool_call_id"]


@pytest.mark.parametrize("tool_call_id", ["ab", "abc-defgh", "toolu_01AbCdEfGhIjKlMnOpQrStUv"])
def test_mistral_gets_tool_call_ids_it_accepts(fake_aws_env: None, tool_call_id: str) -> None:
    requests: Final[list[httpx.Request]] = []
    model_id: Final = "mistral.mistral-large-3-675b-instruct"
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_handle_recording(requests, model_id))))

    litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=_tool_result_turn(tool_call_id),
        aws_region_name="us-east-1",
        client=client,
    )

    assistant_id, tool_result_id = _sent_tool_call_ids(requests[0])
    assert assistant_id == tool_result_id
    assert len(assistant_id) == 9
    assert assistant_id.isascii() and assistant_id.isalnum()


def test_mistral_keeps_tool_call_ids_it_already_accepts(fake_aws_env: None) -> None:
    requests: Final[list[httpx.Request]] = []
    model_id: Final = "mistral.ministral-3-8b-instruct"
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_handle_recording(requests, model_id))))

    litellm.completion(
        model=f"bedrock/invoke/us.{model_id}",
        messages=_tool_result_turn("Ab3dE6gH9"),
        aws_region_name="us-east-1",
        client=client,
    )

    assert _sent_tool_call_ids(requests[0]) == ("Ab3dE6gH9", "Ab3dE6gH9")


def test_qwen_keeps_the_callers_tool_call_ids(fake_aws_env: None) -> None:
    requests: Final[list[httpx.Request]] = []
    model_id: Final = "qwen.qwen3-32b-v1:0"
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_handle_recording(requests, model_id))))

    litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=_tool_result_turn("ab"),
        aws_region_name="us-east-1",
        client=client,
    )

    assert _sent_tool_call_ids(requests[0]) == ("ab", "ab")
