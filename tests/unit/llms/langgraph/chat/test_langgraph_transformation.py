"""
Tests for LangGraph provider integration.

These tests require a LangGraph server running locally on port 2024.
To start a LangGraph server, follow the LangGraph documentation.

Example test server curl commands:
Streaming:
  curl -s --request POST \
    --url "http://localhost:2024/runs/stream" \
    --header 'Content-Type: application/json' \
    --data '{"assistant_id": "agent", "input": {"messages": [{"role": "human", "content": "What is 25 * 4?"}]}, "stream_mode": "messages-tuple"}'

Non-streaming:
  curl -s --request POST \
    --url "http://localhost:2024/runs/wait" \
    --header 'Content-Type: application/json' \
    --data '{"assistant_id": "agent", "input": {"messages": [{"role": "human", "content": "What is 25 * 4?"}]}}'
"""

import asyncio
import importlib
import json
import os
import traceback
from collections.abc import AsyncIterator
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client
from litellm.types.llms.openai import AllMessageValues
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


@pytest.mark.asyncio
async def test_langgraph_acompletion_non_streaming():
    """
    Test non-streaming acompletion call to LangGraph server.
    Uses the /runs/wait endpoint for synchronous response.
    """
    api_base = os.environ.get("LANGGRAPH_API_BASE", "http://localhost:2024")

    try:
        response = await litellm.acompletion(
            model="langgraph/agent",
            messages=[{"role": "user", "content": "What is 25 * 4?"}],
            api_base=api_base,
            stream=False,
        )

        assert response is not None
        assert response.choices is not None
        assert len(response.choices) > 0
        assert response.choices[0].message is not None
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    except Exception as e:
        pytest.skip(f"LangGraph server not available: {e}")


@pytest.mark.asyncio
async def test_langgraph_acompletion_streaming():
    """
    Test streaming acompletion call to LangGraph server.
    Uses the /runs/stream endpoint with stream_mode="messages-tuple".
    """
    api_base = os.environ.get("LANGGRAPH_API_BASE", "http://localhost:2024")

    try:
        response = await litellm.acompletion(
            model="langgraph/agent",
            messages=[{"role": "user", "content": "What is the weather in Tokyo?"}],
            api_base=api_base,
            stream=True,
        )

        full_content = ""
        chunk_count = 0

        async for chunk in response:
            chunk_count += 1
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content

        assert chunk_count > 0, "Should receive at least one chunk"

    except Exception as e:
        pytest.skip(f"LangGraph server not available: {e}")


def test_langgraph_config_get_complete_url():
    """
    Test that LangGraphConfig correctly generates URLs for streaming and non-streaming.
    """
    from litellm.llms.langgraph.chat.transformation import LangGraphConfig

    config = LangGraphConfig()

    non_streaming_url = config.get_complete_url(
        api_base="http://localhost:2024",
        api_key=None,
        model="agent",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert non_streaming_url == "http://localhost:2024/runs/wait"

    streaming_url = config.get_complete_url(
        api_base="http://localhost:2024",
        api_key=None,
        model="agent",
        optional_params={},
        litellm_params={},
        stream=True,
    )
    assert streaming_url == "http://localhost:2024/runs/stream"


def test_langgraph_config_transform_request():
    """
    Test that LangGraphConfig correctly transforms requests.
    """
    from litellm.llms.langgraph.chat.transformation import LangGraphConfig

    config = LangGraphConfig()

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2 + 2?"},
    ]

    request = config.transform_request(
        model="langgraph/agent",
        messages=messages,
        optional_params={},
        litellm_params={"stream": False},
        headers={},
    )

    assert request["assistant_id"] == "agent"
    assert "input" in request
    assert "messages" in request["input"]
    assert len(request["input"]["messages"]) == 2
    assert request["input"]["messages"][0]["role"] == "system"
    assert request["input"]["messages"][1]["role"] == "human"

    streaming_request = config.transform_request(
        model="langgraph/agent",
        messages=messages,
        optional_params={},
        litellm_params={"stream": True},
        headers={},
    )

    assert streaming_request["stream_mode"] == "messages-tuple"


def test_langgraph_provider_detection():
    """
    Test that the langgraph provider is correctly detected from model name.
    """
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    model, provider, api_key, api_base = get_llm_provider(
        model="langgraph/agent",
        api_base="http://localhost:2024",
    )

    assert provider == "langgraph"
    assert model == "agent"


@pytest.fixture(autouse=True)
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


@pytest.fixture(scope="function", autouse=True)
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


@pytest.mark.asyncio
async def test_langgraph_streaming_acompletion_without_a_client_posts_through_the_cached_langgraph_client(monkeypatch):
    sent_requests = []

    async def events():
        yield b'data: ["messages", [[{"type": "ai", "content": "100"}, {}]]]\n\n'
        yield b'data: ["metadata", {"run_id": "run-1"}]\n\n'

    def respond(request):
        sent_requests.append(request)
        return httpx.Response(200, content=events())

    cached_client = get_async_httpx_client(llm_provider="langgraph", params={})
    monkeypatch.setattr(cached_client, "client", httpx.AsyncClient(transport=httpx.MockTransport(respond)))

    response = await litellm.acompletion(
        model="langgraph/agent",
        messages=[{"role": "user", "content": "What is 25 * 4?"}],
        api_base="http://langgraph.test",
        stream=True,
    )
    streamed = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) async for chunk in response]

    assert streamed == [("100", None), (None, "stop")]
    assert [(request.method, str(request.url)) for request in sent_requests] == [
        ("POST", "http://langgraph.test/runs/stream")
    ]
    assert json.loads(sent_requests[0].content) == {
        "assistant_id": "agent",
        "input": {"messages": [{"role": "human", "content": "What is 25 * 4?"}]},
    }


@pytest.mark.asyncio
async def test_langgraph_async_stream_delivers_every_step_of_the_run_before_its_stop() -> None:
    async def events() -> AsyncIterator[bytes]:
        question: Final = {"type": "human", "content": "What is 25 * 4?"}
        answers: Final = ({"type": "ai", "content": "25 * 4"}, {"type": "ai", "content": " is 100"})
        yield b'event: metadata\ndata: {"run_id": "run-1", "attempt": 1}\n\n'
        for step in range(len(answers) + 1):
            yield b"event: values\ndata: " + json.dumps({"messages": [question, *answers[:step]]}).encode() + b"\n\n"

    client: Final = AsyncHTTPHandler(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=events()))
    )

    response: Final = await litellm.acompletion(
        model="langgraph/agent",
        messages=[{"role": "user", "content": "What is 25 * 4?"}],
        api_base="http://langgraph.test",
        stream=True,
        client=client,
    )
    streamed: Final = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) async for chunk in response]

    assert streamed == [("25 * 4", None), (" is 100", None), (None, "stop")]


_SPOKEN_QUESTION: Final = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What does the audio say?"},
            {
                "type": "input_audio",
                "input_audio": {"data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=", "format": "wav"},
            },
        ],
    }
]
_TEXT_ONLY: Final = [{"role": "user", "content": [_SPOKEN_QUESTION[0]["content"][0]]}]


def test_langgraph_estimated_usage_leaves_out_the_audio_it_never_sends():
    from litellm.llms.langgraph.chat.transformation import LangGraphConfig
    from litellm.types.utils import ModelResponse

    def prompt_tokens(messages: list[AllMessageValues]) -> int:
        return (
            LangGraphConfig()
            .transform_response(
                model="langgraph/agent",
                raw_response=httpx.Response(200, json={"messages": [{"type": "ai", "content": "It asks for Friday."}]}),
                model_response=ModelResponse(),
                logging_obj=None,
                request_data={},
                messages=messages,
                optional_params={},
                litellm_params={},
                encoding=None,
            )
            .usage.prompt_tokens
        )

    assert prompt_tokens(_SPOKEN_QUESTION) == prompt_tokens(_TEXT_ONLY)


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"


@pytest.mark.parametrize("content", [[_REPLY_TEXT], {"text": _REPLY_TEXT}], ids=["list", "object"])
def test_langgraph_reply_with_unreadable_content_leaves_the_reply_out_of_the_error(content: object):
    from litellm.llms.langgraph.chat.transformation import LangGraphConfig, LangGraphError
    from litellm.types.utils import ModelResponse

    reply: Final = httpx.Response(
        200,
        content=json.dumps({"messages": [{"type": "ai", "content": content}]}).encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )

    with pytest.raises(LangGraphError) as exc_info:
        LangGraphConfig().transform_response(
            model="langgraph/agent",
            raw_response=reply,
            model_response=ModelResponse(),
            logging_obj=None,
            request_data={},
            messages=_TEXT_ONLY,
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert exc_info.value.status_code == 200
    assert str(exc_info.value).startswith("Error processing response: ValidationError")
    assert _REPLY_TEXT not in str(exc_info.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(exc_info.value))
