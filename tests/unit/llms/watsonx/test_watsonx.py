import asyncio
import copy
import importlib
import json
from typing import Final, Optional, cast
from unittest.mock import Mock, patch

import httpx
import pytest

import litellm
from litellm import completion, embedding
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.watsonx.chat.transformation import IBMWatsonXChatConfig
from litellm.types.utils import ModelResponseStream
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


@pytest.mark.parametrize("tokenizer_config_cached", [False, True], ids=["tokenizer_config", "cached_config_jinja"])
async def test_watsonx_text_gpt_oss_async_completion_fetches_hf_template_off_the_event_loop(
    monkeypatch, tokenizer_config_cached
):
    import httpx

    from litellm._uuid import uuid
    from litellm.litellm_core_utils.prompt_templates import huggingface_template_handler
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    hf_model = f"openai/gpt-oss-{uuid.uuid4()}"
    chat_template = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
    if tokenizer_config_cached:
        cached_config = {"status": "success", "tokenizer": {"bos_token": None, "eos_token": None}}
        monkeypatch.setattr(litellm, "known_tokenizer_config", {hf_model: cached_config})
        expected_fetch = f"https://huggingface.co/{hf_model}/raw/main/chat_template.jinja"
    else:
        monkeypatch.setattr(litellm, "known_tokenizer_config", {})
        expected_fetch = f"https://huggingface.co/{hf_model}/raw/main/tokenizer_config.json"
    hf_fetched = []
    captured = {}

    def forbid_sync_client():
        raise AssertionError("sync HuggingFace fetch ran on the request path")

    async def serve_hf_file(url, **kwargs):
        hf_fetched.append(url)
        if url.endswith(".jinja"):
            return httpx.Response(200, content=chat_template.encode())
        return httpx.Response(200, json={"chat_template": chat_template, "bos_token": None, "eos_token": None})

    monkeypatch.setattr(huggingface_template_handler, "get_httpx_client", forbid_sync_client)
    monkeypatch.setattr(
        huggingface_template_handler, "get_async_httpx_client", lambda **kwargs: Mock(get=serve_hf_file)
    )

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model_id": hf_model,
                "results": [
                    {
                        "generated_text": "Hi",
                        "generated_token_count": 1,
                        "input_token_count": 1,
                        "stop_reason": "eos_token",
                    }
                ],
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model=f"watsonx_text/{hf_model}",
        messages=[{"role": "user", "content": "Hi there"}],
        api_base="https://test-api.watsonx.ai",
        project_id="test-project-id",
        token="test-token",
        client=client,
    )

    assert response.choices[0].message.content == "Hi"
    assert hf_fetched == [expected_fetch]
    assert captured["body"]["input"] == "<|user|>Hi there"


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function")
def setup_and_teardown(event_loop):
    import litellm

    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}


@pytest.fixture
def watsonx_env_vars(monkeypatch):
    """Set required WatsonX env vars so the provider passes validation.
    Also clear WATSONX_ZENAPIKEY/WATSONX_TOKEN so they don't bypass the IAM token mock.
    """
    monkeypatch.setenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "test-project-id")
    monkeypatch.delenv("WATSONX_ZENAPIKEY", raising=False)
    monkeypatch.delenv("WATSONX_TOKEN", raising=False)


@pytest.fixture
def watsonx_chat_completion_call():
    def _call(
        model="watsonx/my-test-model",
        messages=None,
        api_key="test_api_key",
        space_id: Optional[str] = None,
        headers=None,
        client=None,
        patch_token_call=True,
    ):
        if messages is None:
            messages = [{"role": "user", "content": "Hello, how are you?"}]
        if client is None:
            client = HTTPHandler()

        if patch_token_call:
            mock_response = Mock()
            mock_response.json.return_value = {
                "access_token": "mock_access_token",
                "expires_in": 3600,
            }
            mock_response.raise_for_status = Mock()  # No-op to simulate no exception

            with (
                patch.object(client, "post") as mock_post,
                patch.object(litellm.module_level_client, "post", return_value=mock_response) as mock_get,
            ):
                try:
                    completion(
                        model=model,
                        messages=messages,
                        api_key=api_key,
                        headers=headers or {},
                        client=client,
                        space_id=space_id,
                    )
                except Exception as e:
                    print(e)

                return mock_post, mock_get
        else:
            with patch.object(client, "post") as mock_post:
                try:
                    completion(
                        model=model,
                        messages=messages,
                        api_key=api_key,
                        headers=headers or {},
                        client=client,
                        space_id=space_id,
                    )
                except Exception as e:
                    print(e)
                return mock_post, None

    return _call


@pytest.fixture
def watsonx_embedding_call():
    def _call(
        model="watsonx/my-test-model",
        input=None,
        api_key="test_api_key",
        space_id: Optional[str] = None,
        headers=None,
        client=None,
        patch_token_call=True,
    ):
        if input is None:
            input = ["Hello, how are you?"]
        if client is None:
            client = HTTPHandler()

        if patch_token_call:
            mock_response = Mock()
            mock_response.json.return_value = {
                "access_token": "mock_access_token",
                "expires_in": 3600,
            }
            mock_response.raise_for_status = Mock()  # No-op to simulate no exception

            with (
                patch.object(client, "post") as mock_post,
                patch.object(litellm.module_level_client, "post", return_value=mock_response) as mock_get,
            ):
                try:
                    embedding(
                        model=model,
                        input=input,
                        api_key=api_key,
                        headers=headers or {},
                        client=client,
                        space_id=space_id,
                    )
                except Exception as e:
                    print(e)

                return mock_post, mock_get
        else:
            with patch.object(client, "post") as mock_post:
                try:
                    embedding(
                        model=model,
                        input=input,
                        api_key=api_key,
                        headers=headers or {},
                        client=client,
                        space_id=space_id,
                    )
                except Exception as e:
                    print(e)
                return mock_post, None

    return _call


@pytest.mark.usefixtures("watsonx_env_vars", "_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("with_custom_auth_header", [True, False])
def test_watsonx_custom_auth_header(with_custom_auth_header, watsonx_chat_completion_call):
    headers = {"Authorization": "Bearer my-custom-auth-header"} if with_custom_auth_header else {}

    mock_post, _ = watsonx_chat_completion_call(headers=headers)

    assert mock_post.call_count == 1
    if with_custom_auth_header:
        assert mock_post.call_args[1]["headers"]["Authorization"] == "Bearer my-custom-auth-header"
    else:
        assert mock_post.call_args[1]["headers"]["Authorization"] == "Bearer mock_access_token"


@pytest.mark.usefixtures("watsonx_env_vars", "_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("env_var_key", ["WATSONX_ZENAPIKEY", "WATSONX_TOKEN"])
def test_watsonx_token_in_env_var(monkeypatch, watsonx_chat_completion_call, env_var_key):
    monkeypatch.setenv(env_var_key, "my-custom-token")

    mock_post, _ = watsonx_chat_completion_call(patch_token_call=False)

    assert mock_post.call_count == 1
    if env_var_key == "WATSONX_ZENAPIKEY":
        assert mock_post.call_args[1]["headers"]["Authorization"] == "ZenApiKey my-custom-token"
    else:
        assert mock_post.call_args[1]["headers"]["Authorization"] == "Bearer my-custom-token"


@pytest.mark.usefixtures("watsonx_env_vars", "_vcr_outcome_gate", "setup_and_teardown")
def test_watsonx_chat_completions_endpoint(watsonx_chat_completion_call):
    model = "watsonx/another-model"
    messages = [{"role": "user", "content": "Test message"}]

    mock_post, _ = watsonx_chat_completion_call(model=model, messages=messages)

    assert mock_post.call_count == 1
    assert "deployment" not in mock_post.call_args.kwargs["url"]


@pytest.mark.parametrize("sync_mode", [True])
def test_watsonx_tool_choice(sync_mode: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WATSONX_API_KEY", "mock-api-key")
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")
    model: Final = "watsonx/meta-llama/llama-3-1-8b-instruct"
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    messages: Final = [{"role": "user", "content": "What is the weather in San Francisco?"}]

    def handle_request(request: httpx.Request) -> httpx.Response:
        request_body: Final = cast(dict[str, object], json.loads(request.content))
        assert request_body["tool_choice_option"] == "auto"
        return httpx.Response(
            200,
            json={
                "model_id": "meta-llama/llama-3-1-8b-instruct",
                "results": [
                    {
                        "generated_text": "The weather is sunny.",
                        "generated_token_count": 1,
                        "input_token_count": 1,
                        "stop_reason": "eos_token",
                    }
                ],
            },
            request=request,
        )

    transport: Final = httpx.MockTransport(handle_request)
    with httpx.Client(transport=transport) as http_client:
        client: Final = HTTPHandler(client=http_client)
        response: Final = completion(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            client=client,
        )

    assert len(response.choices) == 1


async def test_watsonx_async_streamed_tool_choice_reaches_the_stream_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")
    stream_chunks: Final = (
        {
            "id": "chatcmpl-watsonx",
            "object": "chat.completion.chunk",
            "created": 1760000000,
            "model": "ibm/granite-3-8b-instruct",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "chatcmpl-tool-weather",
                                "type": "function",
                                "function": {"name": "get_current_weather", "arguments": ""},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-watsonx",
            "object": "chat.completion.chunk",
            "created": 1760000000,
            "model": "ibm/granite-3-8b-instruct",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"arguments": '{"location": "San Francisco, CA"}'}}]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-watsonx",
            "object": "chat.completion.chunk",
            "created": 1760000000,
            "model": "ibm/granite-3-8b-instruct",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    )
    body: Final = "".join(
        f"id: {index}\nevent: message\ndata: {json.dumps(chunk)}\n\n" for index, chunk in enumerate(stream_chunks)
    )
    requests: Final[list[httpx.Request]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(handle_request))
    response: Final = await litellm.acompletion(
        model="watsonx/ibm/granite-3-8b-instruct",
        messages=[{"role": "user", "content": "What is the weather in San Francisco?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            }
        ],
        tool_choice="auto",
        stream=True,
        client=client,
    )
    chunks: Final = [chunk async for chunk in response]
    tool_calls: Final = tuple(
        chunk.choices[0].delta.tool_calls[0] for chunk in chunks if chunk.choices[0].delta.tool_calls
    )
    request_body: Final = cast(dict[str, object], json.loads(requests[0].content))

    assert len(requests) == 1
    assert requests[0].url.path == "/ml/v1/text/chat_stream"
    assert request_body["tool_choice_option"] == "auto"
    assert request_body["stream"] is True
    assert tool_calls[0].id == "chatcmpl-tool-weather"
    assert tool_calls[0].function.name == "get_current_weather"
    assert json.loads("".join(tool_call.function.arguments or "" for tool_call in tool_calls)) == {
        "location": "San Francisco, CA"
    }
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


@pytest.mark.usefixtures("watsonx_env_vars", "_vcr_outcome_gate", "setup_and_teardown")
def test_watsonx_chat_completions_endpoint_space_id(monkeypatch, watsonx_chat_completion_call):
    my_fake_space_id = "xxx-xxx-xxx-xxx-xxx"
    monkeypatch.setenv("WATSONX_SPACE_ID", my_fake_space_id)

    monkeypatch.delenv("WATSONX_PROJECT_ID", raising=False)

    model = "watsonx/another-model"
    messages = [{"role": "user", "content": "Test message"}]

    mock_post, _ = watsonx_chat_completion_call(model=model, messages=messages)

    assert mock_post.call_count == 1
    assert "deployment" not in mock_post.call_args.kwargs["url"]

    json_data = json.loads(mock_post.call_args.kwargs["data"])
    assert my_fake_space_id == json_data["space_id"]
    assert not json_data.get("project_id")


@pytest.mark.usefixtures("watsonx_env_vars", "_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "model",
    [
        "watsonx/deployment/<xxxx.xxx.xxx.xxxx>",
        "watsonx_text/deployment/<xxxx.xxx.xxx.xxxx>",
    ],
)
def test_watsonx_deployment_space_id(monkeypatch, watsonx_chat_completion_call, model):
    my_fake_space_id = "xxx-xxx-xxx-xxx-xxx"
    monkeypatch.setenv("WATSONX_SPACE_ID", my_fake_space_id)

    mock_post, _ = watsonx_chat_completion_call(
        model=model,
        messages=[{"content": "Hello, how are you?", "role": "user"}],
    )

    assert mock_post.call_count == 1
    json_data = json.loads(mock_post.call_args.kwargs["data"])
    assert my_fake_space_id not in json_data


@pytest.mark.usefixtures("watsonx_env_vars", "_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "model",
    [
        "watsonx/deployment/<xxxx.xxx.xxx.xxxx>",
        "watsonx_text/deployment/<xxxx.xxx.xxx.xxxx>",
    ],
)
def test_watsonx_deployment(watsonx_chat_completion_call, model):
    messages = [{"content": "Hello, how are you?", "role": "user"}]
    mock_post, _ = watsonx_chat_completion_call(
        model=model,
        messages=messages,
    )

    assert mock_post.call_count == 1
    json_data = json.loads(mock_post.call_args.kwargs["data"])

    # nor space_id or project_id is required by wx.ai API when inferencing deployment
    assert "project_id" not in json_data and "space_id" not in json_data


@pytest.mark.usefixtures("watsonx_env_vars", "_vcr_outcome_gate", "setup_and_teardown")
def test_watsonx_deployment_space_id_embedding(monkeypatch, watsonx_embedding_call):
    my_fake_space_id = "xxx-xxx-xxx-xxx-xxx"
    monkeypatch.setenv("WATSONX_SPACE_ID", my_fake_space_id)

    mock_post, _ = watsonx_embedding_call(model="watsonx/deployment/my-test-model")

    assert mock_post.call_count == 1
    json_data = json.loads(mock_post.call_args.kwargs["data"])

    # nor space_id or project_id is required by wx.ai API when inferencing deployment
    assert "project_id" not in json_data and "space_id" not in json_data


def _strict_weather_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }


def test_watsonx_chat_tools_are_rewritten_without_touching_the_callers_tool() -> None:
    tools: Final = [_strict_weather_tool()]
    tools_before: Final = copy.deepcopy(tools)

    optional_params: Final = IBMWatsonXChatConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="ibm/granite-4-h-small", drop_params=False
    )

    assert optional_params["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    assert tools == tools_before


@pytest.mark.parametrize(
    "param",
    [{"max_completion_tokens": 50}, {"logit_bias": {"1": -100}}],
    ids=["max_completion_tokens", "logit_bias"],
)
def test_watsonx_chat_forwards_params_the_text_chat_api_documents(param: dict[str, object]) -> None:
    optional_params: Final = litellm.get_optional_params(
        model="ibm/granite-4-h-small", custom_llm_provider="watsonx", **param
    )

    assert optional_params == {**param, "stream": False}


@pytest.mark.parametrize(
    "param",
    [{"max_completion_tokens": 50}, {"logit_bias": {"1": -100}}],
    ids=["max_completion_tokens", "logit_bias"],
)
def test_watsonx_chat_keeps_dropping_params_mistral_large_2512_rejects(param: dict[str, object]) -> None:
    """watsonx answered 400 `extra_forbidden` for both fields on `mistral-large-2512` (us-south, 2026-12-09)."""
    optional_params: Final = litellm.get_optional_params(
        model="mistral-large-2512", custom_llm_provider="watsonx", drop_params=True, **param
    )

    assert optional_params == {"stream": False}


@pytest.mark.parametrize(
    ("model", "flags", "forwarded"),
    [
        ("ibm/granite-4-h-small", {"supports_max_completion_tokens": False}, {"logit_bias": {"1": -100}}),
        ("ibm/granite-4-h-small", {"supports_logit_bias": False}, {"max_completion_tokens": 50}),
        (
            "mistral-large-2512",
            {"supports_max_completion_tokens": True, "supports_logit_bias": True},
            {"max_completion_tokens": 50, "logit_bias": {"1": -100}},
        ),
    ],
    ids=["flag turns max_completion_tokens off", "flag turns logit_bias off", "flags win over the unmapped default"],
)
def test_watsonx_chat_param_support_follows_the_cost_map_flags(
    monkeypatch: pytest.MonkeyPatch, model: str, flags: dict[str, bool], forwarded: dict[str, object]
) -> None:
    monkeypatch.setitem(litellm.model_cost, model, {"mode": "chat"})
    monkeypatch.setitem(litellm.model_cost, f"watsonx/{model}", flags)

    optional_params: Final = litellm.get_optional_params(
        model=model,
        custom_llm_provider="watsonx",
        drop_params=True,
        max_completion_tokens=50,
        logit_bias={"1": -100},
    )

    assert optional_params == {**forwarded, "stream": False}


async def test_watsonx_async_stream_reads_with_the_deployment_stream_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")
    chunk: Final = {
        "id": "chatcmpl-watsonx",
        "object": "chat.completion.chunk",
        "created": 1760000000,
        "model": "ibm/granite-3-8b-instruct",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    }
    read_timeouts: Final[list[object]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        read_timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(
            200,
            text=f"id: 0\nevent: message\ndata: {json.dumps(chunk)}\n\n",
            headers={"content-type": "text/event-stream"},
        )

    response: Final = await litellm.acompletion(
        model="watsonx/ibm/granite-3-8b-instruct",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        timeout=60,
        stream_timeout=8,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(handle_request)),
    )
    chunks: Final[list[ModelResponseStream]] = [streamed async for streamed in response]

    assert read_timeouts == [8]
    assert "".join(streamed.choices[0].delta.content or "" for streamed in chunks) == "hi"


@pytest.mark.parametrize("logit_bias", [{"16": -1.5}, {"16": "-100"}], ids=["float", "string"])
def test_watsonx_chat_drop_params_drops_a_logit_bias_watsonx_rejects(logit_bias: dict[str, object]) -> None:
    """watsonx answered 400 `logit_bias.16 must be of type integer` for both values (us-south, 2026-12-09)."""
    dropped: Final = litellm.get_optional_params(
        model="ibm/granite-4-h-small", custom_llm_provider="watsonx", drop_params=True, logit_bias=logit_bias
    )
    kept: Final = litellm.get_optional_params(
        model="ibm/granite-4-h-small", custom_llm_provider="watsonx", logit_bias=logit_bias
    )

    assert (dropped, kept) == ({"stream": False}, {"logit_bias": logit_bias, "stream": False})


def test_watsonx_chat_global_drop_params_drops_a_logit_bias_watsonx_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)

    optional_params: Final = litellm.get_optional_params(
        model="ibm/granite-4-h-small", custom_llm_provider="watsonx", logit_bias={"16": -1.5}
    )

    assert optional_params == {"stream": False}


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_watsonx_chat_request_carries_the_model_and_project_and_an_explicit_stream_flag(
    monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setenv("WATSONX_API_KEY", "mock-api-key")
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")
    requests: Final[list[httpx.Request]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "ibm/granite-3-8b-instruct",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    messages: Final = [{"role": "user", "content": "hello"}]
    if sync_mode:
        response = litellm.completion(
            model="watsonx/ibm/granite-3-8b-instruct",
            messages=messages,
            max_tokens=5,
            headers={"X-Call": "call"},
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle_request))),
        )
    else:
        response = await litellm.acompletion(
            model="watsonx/ibm/granite-3-8b-instruct",
            messages=messages,
            max_tokens=5,
            headers={"X-Call": "call"},
            client=AsyncHTTPHandler(transport=httpx.MockTransport(handle_request)),
        )

    assert response.choices[0].message.content == "hi"
    assert len(requests) == 1
    assert str(requests[0].url) == "https://us-south.ml.cloud.ibm.com/ml/v1/text/chat?version=2024-03-13"
    assert requests[0].headers["authorization"].split() == ["Bearer", "mock-watsonx-token"]
    assert requests[0].headers["x-call"] == "call"
    assert json.loads(requests[0].content) == {
        "model": "ibm/granite-3-8b-instruct",
        "model_id": "ibm/granite-3-8b-instruct",
        "project_id": "mock-project-id",
        "messages": messages,
        "max_tokens": 5,
        "stream": False,
    }


def test_watsonx_chat_stream_carries_no_provider_response_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WATSONX_API_KEY", "mock-api-key")
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")
    chunk: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "ibm/granite-3-8b-instruct",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    }

    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
            headers={"content-type": "text/event-stream", "x-request-id": "req-1"},
            request=request,
        )

    stream: Final = litellm.completion(
        model="watsonx/ibm/granite-3-8b-instruct",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle_request))),
    )

    assert "".join(part.choices[0].delta.content or "" for part in stream) == "hi"
    assert stream._hidden_params["additional_headers"] == {}


async def test_watsonx_async_chat_returns_a_tool_call_without_running_agentic_loop_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.custom_logger import CustomLogger

    monkeypatch.setenv("WATSONX_API_KEY", "mock-api-key")
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")
    hook_calls: Final[list[str]] = []

    class AgenticLogger(CustomLogger):
        async def async_should_run_chat_completion_agentic_loop(self, *args: object, **kwargs: object):
            hook_calls.append("should_run")
            return True, {}

        async def async_run_chat_completion_agentic_loop(self, *args: object, **kwargs: object):
            hook_calls.append("run_loop")
            return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "replaced"}}])

    monkeypatch.setattr(litellm, "callbacks", [AgenticLogger()])
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}

    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "ibm/granite-3-8b-instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    response = await litellm.acompletion(
        model="watsonx/ibm/granite-3-8b-instruct",
        messages=[{"role": "user", "content": "what time is it"}],
        tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
        client=AsyncHTTPHandler(transport=httpx.MockTransport(handle_request)),
    )

    assert hook_calls == []
    assert response.choices[0].message.content is None
    assert [call.id for call in response.choices[0].message.tool_calls] == ["call_1"]


def test_the_old_watsonx_chat_handler_still_sends_a_project_id_given_only_as_a_param(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.main import watsonx_chat_completion

    for name in ("WATSONX_PROJECT_ID", "WX_PROJECT_ID", "PROJECT_ID", "WATSONX_API_KEY", "WATSONX_APIKEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
    sent: Final[list[httpx.Request]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "ibm/granite-3-8b-instruct",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    model: Final = "ibm/granite-3-8b-instruct"
    messages: Final = [{"role": "user", "content": "hi"}]
    watsonx_chat_completion.completion(
        model=model,
        messages=messages,
        api_base=None,
        custom_llm_provider="watsonx",
        custom_prompt_dict={},
        model_response=litellm.ModelResponse(),
        print_verbose=print,
        encoding=None,
        api_key=None,
        logging_obj=Logging(
            model=model,
            messages=messages,
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="call-1",
            function_id="call-1",
        ),
        optional_params={"project_id": "param-project"},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle_request))),
    )

    assert [(str(request.url), json.loads(request.content)) for request in sent] == [
        (
            "https://us-south.ml.cloud.ibm.com/ml/v1/text/chat?version=2024-03-13",
            {
                "model": model,
                "messages": messages,
                "model_id": model,
                "project_id": "param-project",
                "stream": False,
            },
        )
    ]


def test_watsonx_chat_refused_connection_keeps_the_500_as_its_provider_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WATSONX_API_KEY", "mock-api-key")
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(litellm.InternalServerError) as raised:
        litellm.completion(
            model="watsonx/ibm/granite-3-8b-instruct",
            messages=[{"role": "user", "content": "hello"}],
            num_retries=0,
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(refuse))),
        )

    assert getattr(raised.value, "litellm_provider_origin_status", None) == 500


def test_watsonx_chat_403_is_raised_from_the_old_handlers_error_with_no_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WATSONX_API_KEY", "mock-api-key")
    monkeypatch.setenv("WATSONX_TOKEN", "mock-watsonx-token")
    monkeypatch.setenv("WATSONX_API_BASE", "https://us-south.ml.cloud.ibm.com")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "mock-project-id")

    def forbid(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"errors": [{"message": "forbidden"}]}, request=request)

    with pytest.raises(litellm.PermissionDeniedError) as raised:
        litellm.completion(
            model="watsonx/ibm/granite-3-8b-instruct",
            messages=[{"role": "user", "content": "hello"}],
            num_retries=0,
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(forbid))),
        )

    handler_error: Final = raised.value.__context__
    assert (
        type(handler_error).__name__,
        handler_error.__cause__,
        str(raised.value.response.request.url),
    ) == ("OpenAILikeError", None, "https://www.litellm.ai")
