import asyncio
import logging
from base64 import b64encode
from collections.abc import Mapping
from copy import deepcopy
from queue import SimpleQueue
from threading import get_ident
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm.constants import ANTHROPIC_TOKEN_COUNTING_BETA_VERSION
from litellm.exceptions import BadRequestError
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import AnthropicModelInfo, count_tokens_feature_betas
from litellm.llms.anthropic.count_tokens.handler import AnthropicCountTokensHandler
from litellm.llms.anthropic.count_tokens.token_counter import AnthropicTokenCounter
from litellm.llms.anthropic.count_tokens.transformation import (
    COUNT_TOKEN_OPTION_NAMES,
    AnthropicCountTokensConfig,
    without_dropped_paths,
)
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
from litellm.llms.azure_ai.anthropic.count_tokens.handler import (
    AzureAIAnthropicCountTokensHandler,
)
from litellm.llms.azure_ai.anthropic.count_tokens.token_counter import AzureAIAnthropicTokenCounter
from litellm.llms.azure_ai.anthropic.count_tokens.transformation import (
    AzureAIAnthropicCountTokensConfig,
)
from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CountContextManagement, TokenCountMessagesFormat, TokenCountResponse

COMPACTION_BETA = ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_09_04.value
FALLBACK_BETA: Final = ANTHROPIC_BETA_HEADER_VALUES.SERVER_SIDE_FALLBACK_2026_06_01.value
FALLBACK_HISTORY: Final = [
    {"role": "user", "content": "hi"},
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Hello"},
            {"type": "fallback", "from": {"model": "first-model"}, "to": {"model": "second-model"}},
        ],
    },
]
COMPACTED_HISTORY = [
    {
        "role": "assistant",
        "content": [
            {
                "type": "compaction",
                "content": "The user is building a recipe app and asked for one-sentence class descriptions.",
                "signature": "EqQBCkYIBRgCKkBjZ2xhc3M" * 40,
            }
        ],
    },
    {"role": "user", "content": "Now do the same for Ingredient."},
]


@pytest.mark.parametrize(
    "config_type", (AnthropicCountTokensConfig, AzureAIAnthropicCountTokensConfig)
)
@pytest.mark.parametrize(
    ("image_url", "block"),
    (
        (
            "data:image/png;base64,aW1hZ2U=",
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}},
        ),
        (
            {"url": "data:image/png;base64,aW1hZ2U="},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}},
        ),
        (
            {"url": "data:image/png;base64,aW1hZ2U=", "format": "image/jpeg", "detail": "high"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "aW1hZ2U="}},
        ),
        (
            "data:application/pdf;base64,JVBERi0=",
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}},
        ),
        (
            {"url": "data:image/png;base64,aW1hZ2U=", "audio_metadata": "bad", "video_metadata": 5},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}},
        ),
    ),
)
def test_count_translates_openai_images_without_mutating_input(
    config_type: type[AnthropicCountTokensConfig],
    image_url: str | dict[str, JsonValue],
    block: dict[str, JsonValue],
) -> None:
    cache_control: Final[dict[str, JsonValue]] = {"type": "ephemeral"}
    messages: Final[list[dict[str, JsonValue]]] = [{
        "role": "user", "content": [
            {"type": "text", "text": "Count this image"},
            {"type": "image_url", "image_url": image_url, "cache_control": cache_control},
        ],
    }]
    original: Final = deepcopy(messages)
    result: Final = config_type().transform_request_to_count_tokens(
        model="claude-opus-5-5", messages=messages
    )

    assert result == {
        "model": "claude-opus-5-5", "messages": [{
            "role": "user", "content": [
                {"type": "text", "text": "Count this image"},
                {**block, "cache_control": cache_control},
            ],
        }],
    }
    assert messages == original


@pytest.mark.parametrize(
    "config_type", (AnthropicCountTokensConfig, AzureAIAnthropicCountTokensConfig)
)
def test_count_normalizes_nested_tool_images_and_preserves_native_fields(
    config_type: type[AnthropicCountTokensConfig],
) -> None:
    openai_image: Final[dict[str, JsonValue]] = {
        "type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}
    }
    native_image: Final[dict[str, JsonValue]] = {
        "type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}
    }
    assistant: Final[dict[str, JsonValue]] = {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "inspect screenshot", "signature": "fixture-signature"},
        {"type": "tool_use", "id": "read-1", "name": "Read", "input": {"content": [openai_image]}},
    ]}
    tool_result: Final[dict[str, JsonValue]] = {
        "type": "tool_result", "tool_use_id": "read-1", "is_error": False,
        "content": [{"type": "text", "text": "Screenshot"}, native_image, openai_image],
        "cache_control": {"type": "ephemeral"},
    }
    text_result: Final[dict[str, JsonValue]] = {"type": "tool_result", "tool_use_id": "read-2", "content": "done"}
    messages: Final[list[dict[str, JsonValue]]] = [
        assistant, {"role": "user", "content": [native_image, tool_result, text_result]}
    ]
    tools: Final[list[dict[str, JsonValue]]] = [{
        "name": "Read", "input_schema": {"type": "object", "examples": [openai_image]}
    }]
    system: Final[JsonValue] = [{"type": "text", "text": "policy", "cache_control": {"type": "ephemeral"}}]
    options: Final[dict[str, JsonValue]] = {
        "thinking": {"type": "adaptive"}, "tool_choice": {"type": "auto"}, "output_config": {"effort": "high"}
    }
    original: Final = deepcopy((messages, tools, system, options))
    result: Final = config_type().transform_request_to_count_tokens(
        model="claude-opus-5-5", messages=messages, tools=tools, system=system, optional_params=options
    )

    assert result == {
        "model": "claude-opus-5-5", "system": system, "tools": tools, **options,
        "messages": [assistant, {"role": "user", "content": [native_image, {
            **tool_result, "content": [{"type": "text", "text": "Screenshot"}, native_image, native_image]
        }, text_result]}],
    }
    assert (messages, tools, system, options) == original


def test_transform_basic_request():
    """Test basic request with only model and messages."""
    config = AnthropicCountTokensConfig()

    result = config.transform_request_to_count_tokens(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
    )

    assert result == {
        "model": "claude-3-5-sonnet",
        "messages": [{"role": "user", "content": "Hello"}],
    }


def test_transform_includes_system():
    """Test that system prompt is included when provided."""
    config = AnthropicCountTokensConfig()

    result = config.transform_request_to_count_tokens(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        system="You are a helpful assistant.",
    )

    assert result["system"] == "You are a helpful assistant."
    assert result["model"] == "claude-3-5-sonnet"
    assert result["messages"] == [{"role": "user", "content": "Hello"}]


def test_transform_includes_tools():
    """Test that tools are included when provided."""
    config = AnthropicCountTokensConfig()

    tools = [
        {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        }
    ]

    result = config.transform_request_to_count_tokens(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tools,
    )

    assert result["tools"] == tools


_PATH_SCHEMA: Final[dict[str, JsonValue]] = {"type": "object", "properties": {"path": {"type": "string"}}}


@pytest.mark.parametrize(
    ("model", "drop_params", "expected_tools"),
    [
        (
            "claude-haiku-5-5",
            True,
            [
                {"name": "read_file", "input_schema": _PATH_SCHEMA},
                {"name": "list_files", "input_schema": _PATH_SCHEMA, "defer_loading": True},
            ],
        ),
        (
            "claude-haiku-5-5",
            False,
            [
                {"name": "read_file", "input_schema": _PATH_SCHEMA, "custom": {"eager_input_streaming": True}},
                {"name": "list_files", "input_schema": _PATH_SCHEMA, "defer_loading": True},
            ],
        ),
        (
            "deepseek-chat",
            True,
            [
                {"name": "read_file", "input_schema": _PATH_SCHEMA},
                {"name": "list_files", "input_schema": _PATH_SCHEMA},
            ],
        ),
    ],
)
def test_transform_counts_tools_the_way_messages_sends_them(
    model: str, drop_params: bool, expected_tools: list[dict[str, JsonValue]]
):
    result: Final = AnthropicCountTokensConfig().transform_request_to_count_tokens(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        tools=[
            {"name": "read_file", "input_schema": _PATH_SCHEMA, "custom": {"eager_input_streaming": True}},
            {"name": "list_files", "input_schema": _PATH_SCHEMA, "custom": {"defer_loading": True}},
        ],
        drop_params=drop_params,
    )

    assert result["tools"] == expected_tools


def test_transform_includes_system_and_tools():
    """Test that both system and tools are included together."""
    config = AnthropicCountTokensConfig()

    result = config.transform_request_to_count_tokens(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        system="Be helpful",
        tools=[{"name": "my_tool", "input_schema": {"type": "object"}}],
    )

    assert "system" in result
    assert "tools" in result
    assert "messages" in result
    assert "model" in result


def test_transform_no_system_no_tools():
    """Test that None system/tools are not included."""
    config = AnthropicCountTokensConfig()

    result = config.transform_request_to_count_tokens(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        system=None,
        tools=None,
    )

    assert "system" not in result
    assert "tools" not in result


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, "https://api.anthropic.com/v1/messages/count_tokens"),
        ("", "https://api.anthropic.com/v1/messages/count_tokens"),
        ("https://gateway.example", "https://gateway.example/v1/messages/count_tokens"),
        ("https://gateway.example/", "https://gateway.example/v1/messages/count_tokens"),
        ("https://gateway.example/v1", "https://gateway.example/v1/messages/count_tokens"),
        ("https://gateway.example/anthropic/v1/messages", "https://gateway.example/anthropic/v1/messages/count_tokens"),
    ],
)
def test_endpoint_appends_count_tokens_path_to_deployment_api_base(api_base, expected, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    assert AnthropicCountTokensConfig().get_anthropic_count_tokens_endpoint(api_base) == expected


@pytest.mark.parametrize("env_name", ["ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"])
@pytest.mark.parametrize("api_base", [None, ""])
def test_endpoint_without_deployment_api_base_follows_env_base(env_name, api_base, monkeypatch):
    """Chat and the federated exchange resolve an unset deployment base through the environment,
    so an env-only gateway must receive the count too, never Anthropic's public host."""
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setenv(env_name, "https://env-gateway.example/v1/messages/")
    assert (
        AnthropicCountTokensConfig().get_anthropic_count_tokens_endpoint(api_base)
        == "https://env-gateway.example/v1/messages/count_tokens"
    )


def test_endpoint_prefers_deployment_api_base_over_env_base(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://env-gateway.example")
    assert (
        AnthropicCountTokensConfig().get_anthropic_count_tokens_endpoint("https://gateway.example/v1")
        == "https://gateway.example/v1/messages/count_tokens"
    )


@pytest.fixture
def httpx_transport_clients(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    client_cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if client_cache is not None:
        client_cache.flush_cache()
    yield
    if client_cache is not None:
        client_cache.flush_cache()


@pytest.mark.asyncio
async def test_handler_posts_to_count_tokens_path_under_deployment_api_base(httpx_transport_clients):
    """A deployment api_base names the chat host, so a handler that posts to it verbatim lands on
    the host root, gets a 404, and the official count silently degrades to the local tokenizer."""
    with respx.mock:
        route = respx.post("https://gateway.example/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 7})
        )
        result = await AnthropicCountTokensHandler().handle_count_tokens_request(
            model="claude-sonnet-4-5",
            messages=[{"role": "user", "content": "hi"}],
            auth_header={"x-api-key": "sk-ant-api03-test-key"},
            api_base="https://gateway.example",
        )

    assert route.called
    assert result == {"input_tokens": 7}


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@pytest.mark.parametrize(
    "handler_type", (AnthropicCountTokensHandler, AzureAIAnthropicCountTokensHandler)
)
@pytest.mark.parametrize("scheme", ("http", "https"))
@pytest.mark.parametrize("dict_url", (False, True))
async def test_remote_image_fetch_keeps_counting_handler_event_loop_responsive(
    handler_type: type[AnthropicCountTokensHandler] | type[AzureAIAnthropicCountTokensHandler],
    scheme: str,
    dict_url: bool,
) -> None:
    loop: Final = asyncio.get_running_loop()
    loop_thread: Final = get_ident()
    witness: Final = asyncio.Event()
    image_bytes: Final = b"\x89PNG\r\n\x1a\ncount-image"
    image_url: Final = f"{scheme}://1.1.1.1/{handler_type.__name__}-{dict_url}.png"
    model: Final = "claude-opus-5-5"
    api_base: Final = "https://gateway.example/anthropic"
    image: Final[dict[str, JsonValue]] = {
        "type": "image_url", "image_url": {"url": image_url} if dict_url else image_url,
        "cache_control": {"type": "ephemeral"},
    }
    messages: Final[list[dict[str, JsonValue]]] = [{
        "role": "user", "content": [image, {"type": "tool_result", "tool_use_id": "read-1", "content": [image]}]
    }]
    original: Final = deepcopy(messages)

    async def run_witness() -> None:
        witness.set()

    def image_response(_request: httpx.Request) -> httpx.Response:
        assert get_ident() != loop_thread, "image fetch blocked the counting handler's event loop"
        asyncio.run_coroutine_threadsafe(run_witness(), loop).result(timeout=5)
        return httpx.Response(200, content=image_bytes, headers={"Content-Type": "image/png"})

    with respx.mock:
        image_route: Final = respx.get(image_url).mock(side_effect=image_response)
        count_route: Final = respx.post(f"{api_base}/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 7})
        )
        handler: Final = handler_type()
        result: Final = await (
            handler.handle_count_tokens_request(
                model=model, messages=messages, api_base=api_base, auth_header={"x-api-key": "test-key"}
            ) if isinstance(handler, AnthropicCountTokensHandler) else handler.handle_count_tokens_request(
                model=model, messages=messages, api_base=api_base, api_key="test-key"
            )
        )

    assert witness.is_set()
    assert image_route.call_count == count_route.call_count == 1
    assert result == {"input_tokens": 7}
    native_image: Final[dict[str, JsonValue]] = {
        "type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": b64encode(image_bytes).decode()
        }, "cache_control": {"type": "ephemeral"},
    }
    assert TypeAdapter(dict[str, JsonValue]).validate_json(count_route.calls.last.request.content) == {
        "model": model, "messages": [{"role": "user", "content": [
            native_image, {"type": "tool_result", "tool_use_id": "read-1", "content": [native_image]}
        ]}],
    }
    assert messages == original


@pytest.mark.parametrize(
    "config_type", (AnthropicCountTokensConfig, AzureAIAnthropicCountTokensConfig)
)
def test_count_lifts_the_leading_system_run_into_system(
    config_type: type[AnthropicCountTokensConfig],
) -> None:
    """A Responses ``instructions`` arrives as a leading system-role message. count_tokens answers 400
    on that role at the head of ``messages`` and only takes the initial prompt in ``system``, so the
    leading run moves there with its cache_control, empty text dropped, and a later reminder stays."""
    cache_control: Final[dict[str, JsonValue]] = {"type": "ephemeral"}
    messages: Final[list[dict[str, JsonValue]]] = [
        {"role": "system", "content": "Be terse", "cache_control": cache_control},
        {"role": "system", "content": [{"type": "text", "text": "Answer in French"}, {"type": "text", "text": ""}]},
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "system", "content": "later reminder"},
        {"role": "assistant", "content": "Bonjour."},
    ]
    original: Final = deepcopy(messages)
    result: Final = config_type().transform_request_to_count_tokens(model="claude-opus-5-5", messages=messages)

    assert result == {
        "model": "claude-opus-5-5",
        "system": [
            {"type": "text", "text": "Be terse", "cache_control": cache_control},
            {"type": "text", "text": "Answer in French"},
        ],
        "messages": [
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "system", "content": "later reminder"},
            {"role": "assistant", "content": "Bonjour."},
        ],
    }
    assert messages == original


@pytest.mark.parametrize(
    ("system", "expected_system"),
    (
        (None, [{"type": "text", "text": "Be terse"}]),
        ("", [{"type": "text", "text": "Be terse"}]),
        ("Answer in French", [{"type": "text", "text": "Answer in French"}, {"type": "text", "text": "Be terse"}]),
        (
            [{"type": "text", "text": "Answer in French", "cache_control": {"type": "ephemeral"}}],
            [
                {"type": "text", "text": "Answer in French", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Be terse"},
            ],
        ),
    ),
    ids=["absent", "empty", "string", "blocks"],
)
def test_count_keeps_the_callers_system_ahead_of_the_lifted_run(
    system: JsonValue, expected_system: list[dict[str, JsonValue]]
) -> None:
    result: Final = AnthropicCountTokensConfig().transform_request_to_count_tokens(
        model="claude-opus-5-5",
        messages=[{"role": "system", "content": "Be terse"}, {"role": "user", "content": "hi"}],
        system=system,
    )

    assert result == {
        "model": "claude-opus-5-5",
        "system": expected_system,
        "messages": [{"role": "user", "content": "hi"}],
    }


def test_count_leaves_a_non_text_system_and_its_messages_as_sent() -> None:
    """A malformed ``system`` is the provider's to reject, so nothing is rearranged around it."""
    messages: Final[list[dict[str, JsonValue]]] = [
        {"role": "system", "content": "Be terse"},
        {"role": "user", "content": "hi"},
    ]
    result: Final = AnthropicCountTokensConfig().transform_request_to_count_tokens(
        model="claude-opus-5-5", messages=messages, system=5
    )

    assert result == {"model": "claude-opus-5-5", "system": 5, "messages": messages}


def test_count_drops_a_leading_system_message_without_text() -> None:
    result: Final = AnthropicCountTokensConfig().transform_request_to_count_tokens(
        model="claude-opus-5-5",
        messages=[{"role": "system", "content": ""}, {"role": "user", "content": "hi"}],
    )

    assert result == {"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]}


_GEMINI_THOUGHT_HISTORY: Final[list[dict[str, JsonValue]]] = [
    {"role": "user", "content": "Pick a number."},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "plan", "signature": "EqQBCkYIAxgCIkA_anthropic_signed"},
            {"type": "text", "text": "Seven."},
        ],
    },
    {"role": "user", "content": "Double it."},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Gemini reasoning", "signature": ""},
            {"type": "text", "text": "Fourteen."},
        ],
    },
    {"role": "user", "content": "Halve it."},
]


@pytest.mark.parametrize(
    ("count_config", "messages_config"),
    (
        (AnthropicCountTokensConfig(), AnthropicMessagesConfig()),
        (AzureAIAnthropicCountTokensConfig(), AzureAnthropicMessagesConfig()),
    ),
)
@pytest.mark.parametrize("model", ("claude-opus-5-5", "kimi-k3"))
def test_count_sends_the_thinking_history_messages_sends(
    count_config: AnthropicCountTokensConfig, messages_config: AnthropicMessagesConfig, model: str
) -> None:
    messages: Final = _GEMINI_THOUGHT_HISTORY

    counted: Final = count_config.transform_request_to_count_tokens(model=model, messages=messages)
    sent: Final = messages_config.transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert counted["messages"] == sent["messages"]
    assert (counted["messages"] == messages) is (model == "kimi-k3")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "kept"),
    (
        ("https://api.anthropic.com", False),
        ("https://llm-gateway.example.com/anthropic", False),
        ("https://api.deepseek.com/anthropic", True),
        ("https://api.z.ai/api/anthropic", True),
    ),
)
async def test_handler_sends_an_unsigned_thought_only_to_a_host_that_needs_it_back(
    api_base: str, kept: bool, httpx_transport_clients
):
    with respx.mock:
        route = respx.post(f"{api_base}/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 21})
        )
        await AnthropicCountTokensHandler().handle_count_tokens_request(
            model="claude-sonnet-4-5",
            messages=_GEMINI_THOUGHT_HISTORY,
            auth_header={"x-api-key": "sk-ant-api03-test-key"},
            api_base=api_base,
        )

    sent: Final = TypeAdapter(dict[str, JsonValue]).validate_json(route.calls.last.request.content)
    assert (sent["messages"] == _GEMINI_THOUGHT_HISTORY) is kept


_GEMINI_TOOL_TURN: Final[list[dict[str, JsonValue]]] = [
    {"role": "user", "content": "What is the weather in Oslo?"},
    {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "get_weather",
                "input": {"city": "Oslo"},
                "provider_specific_fields": {"signature": "gemini-thought-signature"},
            }
        ],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "4 C"}]},
]
_GEMINI_TOOL_TURN_AS_SENT: Final[list[dict[str, JsonValue]]] = [
    {"role": "user", "content": "What is the weather in Oslo?"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Oslo"}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "4 C"}]},
]


@pytest.mark.parametrize("count_config", (AnthropicCountTokensConfig(), AzureAIAnthropicCountTokensConfig()))
@pytest.mark.parametrize("model", ("claude-opus-5-5", "kimi-k3"))
def test_count_drops_the_provider_specific_fields_litellm_puts_on_a_returned_block(
    count_config: AnthropicCountTokensConfig, model: str
) -> None:
    counted: Final = count_config.transform_request_to_count_tokens(model=model, messages=_GEMINI_TOOL_TURN)

    assert counted["messages"] == _GEMINI_TOOL_TURN_AS_SENT


@pytest.mark.asyncio
async def test_handler_sends_the_leading_system_run_as_system_not_as_a_message(httpx_transport_clients):
    """The wire body is what the provider judges: ``system`` carries the prompt and no message has
    ``role: "system"``, so a Responses ``instructions`` is counted by Anthropic instead of 400ing."""
    with respx.mock:
        route = respx.post("https://gateway.example/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 21})
        )
        result = await AnthropicCountTokensHandler().handle_count_tokens_request(
            model="claude-opus-5-5",
            messages=[{"role": "system", "content": "Be terse"}, {"role": "user", "content": "Hello, how are you?"}],
            auth_header={"x-api-key": "sk-ant-api03-test-key"},
            api_base="https://gateway.example",
        )

    assert result == {"input_tokens": 21}
    assert TypeAdapter(dict[str, JsonValue]).validate_json(route.calls.last.request.content) == {
        "model": "claude-opus-5-5",
        "system": [{"type": "text", "text": "Be terse"}],
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
    }


_WEATHER_SCHEMA: Final[dict[str, JsonValue]] = {"type": "object", "properties": {"city": {"type": "string"}}}

_CHAT_TOOL_TURNS: Final[list[dict[str, JsonValue]]] = [
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": "Weather in SF?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "SF"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
]


_COUNTERS: Final = pytest.mark.parametrize(
    ("counter_type", "count_endpoint"),
    (
        (AnthropicTokenCounter, "https://gateway.example/v1/messages/count_tokens"),
        (AzureAIAnthropicTokenCounter, "https://gateway.example/anthropic/v1/messages/count_tokens"),
    ),
)


async def _counted_body(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    messages: list[dict[str, JsonValue]],
    tools: list[dict[str, JsonValue]] | None,
    messages_format: TokenCountMessagesFormat,
    chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
    count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    model: str = "claude-opus-5-5",
) -> tuple[TokenCountResponse | None, tuple[dict[str, JsonValue], ...]]:
    sent: Final[SimpleQueue[bytes]] = SimpleQueue()

    def count(request: httpx.Request) -> httpx.Response:
        sent.put(request.content)
        return httpx.Response(200, json={"input_tokens": 31})

    with respx.mock:
        respx.post(count_endpoint).mock(side_effect=count)
        result: Final = await counter_type().count_tokens(
            model_to_use=model,
            messages=messages,
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-ant-api03-test-key", "api_base": "https://gateway.example"}},
            request_model=model,
            tools=tools,
            messages_format=messages_format,
            chat_params=chat_params,
            count_options=count_options,
        )
    return result, tuple(TypeAdapter(dict[str, JsonValue]).validate_json(sent.get()) for _ in range(sent.qsize()))


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    "tool",
    (
        {"type": "function", "name": "get_weather", "description": "Look up the weather", "parameters": _WEATHER_SCHEMA},
        {
            "type": "function",
            "function": {"name": "get_weather", "description": "Look up the weather", "parameters": _WEATHER_SCHEMA},
        },
    ),
)
async def test_counter_sends_chat_tool_use_in_the_shape_chat_inference_sends(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    tool: dict[str, JsonValue],
) -> None:
    """Responses and chat bodies reach the counter as chat messages and tools, which Anthropic rejects
    with a 400 unless they are translated the way the chat inference request translates them."""
    original: Final = deepcopy(_CHAT_TOOL_TURNS)
    result, bodies = await _counted_body(counter_type, count_endpoint, _CHAT_TOOL_TURNS, [tool], "openai")

    assert result is not None
    assert result.error is not True
    assert result.total_tokens == 31
    assert bodies == (
        {
            "model": "claude-opus-5-5",
            "system": [{"type": "text", "text": "Be terse."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Weather in SF?"}]},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "SF"}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}]},
            ],
            "tools": [
                {
                    "name": "get_weather",
                    "input_schema": _WEATHER_SCHEMA,
                    "type": "custom",
                    "description": "Look up the weather",
                }
            ],
        },
    )
    assert _CHAT_TOOL_TURNS == original


_ECHOED_REASONING: Final = "The user wants SF weather, so I call get_weather."


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@pytest.mark.parametrize(
    "reasoning",
    (
        pytest.param({"reasoning_content": _ECHOED_REASONING}, id="reasoning_content"),
        pytest.param(
            {"thinking_blocks": [{"type": "thinking", "thinking": _ECHOED_REASONING, "signature": None}]},
            id="unsigned_thinking_blocks",
        ),
    ),
)
async def test_counter_leaves_echoed_unsigned_reasoning_out_of_a_chat_count_since_a_count_is_never_resent(
    reasoning: dict[str, JsonValue],
) -> None:
    tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "function": {"name": "get_weather", "description": "Look up the weather", "parameters": _WEATHER_SCHEMA},
    }
    with_reasoning: Final = [*_CHAT_TOOL_TURNS[:2], {**_CHAT_TOOL_TURNS[2], **reasoning}, _CHAT_TOOL_TURNS[3]]
    count_endpoint: Final = "https://gateway.example/v1/messages/count_tokens"

    result, counted = await _counted_body(
        AnthropicTokenCounter, count_endpoint, with_reasoning, [tool], "openai", model="house-model"
    )
    _, without_reasoning = await _counted_body(
        AnthropicTokenCounter, count_endpoint, _CHAT_TOOL_TURNS, [tool], "openai", model="house-model"
    )

    assert result is not None
    assert result.error is not True
    assert counted == without_reasoning


_ANTHROPIC_TOOL_USE: Final[list[dict[str, JsonValue]]] = [
    {"role": "user", "content": "Weather in SF?"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    ("messages", "tool", "messages_format"),
    (
        (_ANTHROPIC_TOOL_USE, {"name": "get_weather", "input_schema": _WEATHER_SCHEMA}, "openai"),
        ([{"role": "user", "content": "Open example.com"}], {"type": "computer_toolset_20260801"}, "openai"),
        (
            [{"role": "user", "content": "Weather in SF?"}],
            {"type": "function", "name": "get_weather", "parameters": _WEATHER_SCHEMA},
            "anthropic",
        ),
    ),
)
async def test_counter_sends_anthropic_shaped_and_messages_api_requests_as_sent(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    messages: list[dict[str, JsonValue]],
    tool: dict[str, JsonValue],
    messages_format: TokenCountMessagesFormat,
) -> None:
    _, bodies = await _counted_body(counter_type, count_endpoint, messages, [tool], messages_format)

    assert bodies == ({"model": "claude-opus-5-5", "messages": messages, "tools": [tool]},)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_rejects_a_tool_call_chat_inference_rejects_without_calling_anthropic(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter], count_endpoint: str
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [
        {"role": "user", "content": "Weather in SF?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "sunny?"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]
    result, bodies = await _counted_body(counter_type, count_endpoint, messages, None, "openai")

    assert bodies == ()
    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert result.rejected_before_provider_call is True
    assert "Failed to parse tool call arguments for tool 'get_weather'" in (result.error_message or "")


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_rejects_a_chat_tool_without_a_name_without_calling_anthropic(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter], count_endpoint: str
) -> None:
    result, bodies = await _counted_body(
        counter_type,
        count_endpoint,
        [{"role": "user", "content": "Weather in SF?"}],
        [{"type": "function", "function": {"parameters": _WEATHER_SCHEMA}}],
        "openai",
    )

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)


_CHAT_WEATHER_TOOL: Final[dict[str, JsonValue]] = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": _WEATHER_SCHEMA},
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    ("messages", "tools"),
    (
        pytest.param(
            [
                {
                    "role": "user",
                    "name": "ana",
                    "content": [
                        {"type": "text", "text": "Describe this"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0K"}},
                    ],
                }
            ],
            None,
            id="native-image-block",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Weather in SF?"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "SF"}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
            ],
            [_CHAT_WEATHER_TOOL],
            id="native-tool-result-block",
        ),
        pytest.param(
            [{"role": "user", "content": "Open the docs"}],
            [
                {"type": "computer_use_preview", "display_width": 1024, "display_height": 768, "environment": "browser"},
                _CHAT_WEATHER_TOOL,
            ],
            id="computer-use-preview-tool",
        ),
        pytest.param(
            [{"role": "user", "content": "Ask the wiki"}],
            [{"type": "mcp", "server_label": "wiki", "server_url": "https://mcp.example/mcp"}, _CHAT_WEATHER_TOOL],
            id="mcp-tool",
        ),
        pytest.param(
            [{"role": "user", "content": "Open the docs"}],
            [{"type": "computer_use_preview", "display_width": 1024, "display_height": 768, "environment": "browser"}],
            id="computer-use-preview-tool-alone",
        ),
        pytest.param(
            [{"role": "user", "content": "Ask the wiki"}],
            [{"type": "mcp", "server_label": "wiki", "server_url": "https://mcp.example/mcp"}],
            id="mcp-tool-alone",
        ),
        pytest.param(
            [{"role": "user", "content": "Plot the sales data"}],
            [{"type": "code_interpreter", "container": {"type": "auto"}}],
            id="code-interpreter-tool-alone",
        ),
        pytest.param(
            [{"role": "user", "content": "Fix the failing test"}],
            [{"type": "apply_patch"}],
            id="apply-patch-tool-alone",
        ),
    ),
)
async def test_counter_rejects_input_chat_translation_would_leave_out_without_calling_anthropic(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    messages: list[dict[str, JsonValue]],
    tools: list[dict[str, JsonValue]] | None,
) -> None:
    result, bodies = await _counted_body(counter_type, count_endpoint, messages, tools, "openai")

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    ("messages_format", "message", "problem"),
    (
        ("anthropic", {"role": "user"}, "Message 1 must have a 'content' field"),
        ("anthropic", {"content": "Hello"}, "Message 1 must have a 'role' field"),
        ("openai", {"content": "Hello"}, "Message 1 must have a 'role' field"),
    ),
    ids=("anthropic-without-content", "anthropic-without-role", "openai-without-role"),
)
async def test_counter_rejects_a_message_anthropic_rejects_without_calling_anthropic(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    messages_format: TokenCountMessagesFormat,
    message: dict[str, JsonValue],
    problem: str,
) -> None:
    result, bodies = await _counted_body(
        counter_type, count_endpoint, [{"role": "user", "content": "Hi"}, message], None, messages_format
    )

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
    assert result.error_message == problem


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    ("messages", "problem"),
    (
        ([{"role": "system"}, {"role": "user", "content": "Hi"}], "Message 0 must have a 'content' field"),
        ([{"role": "developer"}, {"role": "user", "content": "Hi"}], "Message 0 must have a 'content' field"),
        ([{"role": "user", "content": "Hi"}, {}], "Message 1 must have a 'role' field"),
        (
            [{"role": "user"}, _CHAT_TOOL_TURNS[2], {"role": "tool", "tool_call_id": "call_1"}],
            "Message 2 must have a 'content' field",
        ),
        ([{"role": "assistant"}], "At least one non-system message with content is required"),
        (
            [_CHAT_TOOL_TURNS[0], {"role": "assistant", "content": None}],
            "At least one non-system message with content is required",
        ),
    ),
    ids=(
        "system-without-content",
        "developer-without-content",
        "empty-message",
        "tool-result-without-content",
        "lone-assistant-without-content",
        "nothing-left-after-system",
    ),
)
async def test_counter_names_the_chat_message_chat_translation_cannot_send(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    messages: list[dict[str, JsonValue]],
    problem: str,
) -> None:
    result, bodies = await _counted_body(counter_type, count_endpoint, messages, None, "openai")

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
    assert result.error_message == problem


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize("role", ([], {"name": "user"}))
async def test_counter_rejects_a_chat_message_with_a_non_string_role_before_the_provider_call(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    role: JsonValue,
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [{"role": role, "content": "Hi", "name": "critic"}]

    result, bodies = await _counted_body(counter_type, count_endpoint, messages, None, "openai")

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_blames_the_message_chat_translation_fails_on_not_a_null_content_tool_result(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
) -> None:
    messages: Final = [
        *_CHAT_TOOL_TURNS[1:3],
        {"role": "tool", "tool_call_id": "call_1", "content": None},
        {"role": "tool", "content": "sunny"},
    ]

    result, bodies = await _counted_body(counter_type, count_endpoint, messages, None, "openai")

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code) == (True, 400)
    assert result.error_message is not None
    assert "'tool_call_id'" in result.error_message


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    "message", ({"role": "user"}, {"role": "user", "content": None}, {"role": "system", "content": None})
)
async def test_counter_counts_a_chat_message_without_content_as_chat_inference_sends_it(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    message: dict[str, JsonValue],
) -> None:
    messages: Final = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, message]
    inference: Final = AnthropicConfig().transform_request(
        model="claude-opus-5-5", messages=deepcopy(messages), optional_params={}, litellm_params={}, headers={}
    )

    result, bodies = await _counted_body(counter_type, count_endpoint, messages, None, "openai")

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 31)
    assert [body["messages"] for body in bodies] == [inference["messages"]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize("role", ("developer", "critic", [], {"name": "user"}))
async def test_counter_sends_a_null_content_turn_chat_translation_cannot_send_to_anthropic_as_given(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    role: JsonValue,
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [{"role": role, "content": None}, {"role": "user", "content": "Hi"}]

    result, bodies = await _counted_body(counter_type, count_endpoint, messages, None, "openai")

    assert result is not None
    assert result.error is False
    assert [body["messages"] for body in bodies] == [messages]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_counts_a_chat_tool_call_turn_sent_without_a_content_key(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
) -> None:
    turns: Final = [
        {key: value for key, value in message.items() if (key, value) != ("content", None)}
        for message in _CHAT_TOOL_TURNS
    ]

    result, bodies = await _counted_body(counter_type, count_endpoint, turns, None, "openai")

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 31)
    assert len(bodies) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_sends_a_tool_with_a_non_string_type_to_anthropic_as_given(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter], count_endpoint: str
) -> None:
    tool: Final[dict[str, JsonValue]] = {"type": ["mcp"], "name": "lookup"}

    result, bodies = await _counted_body(
        counter_type, count_endpoint, [{"role": "user", "content": "Ask the wiki"}], [tool], "openai"
    )

    assert result is not None
    assert [body.get("tools") for body in bodies] == [[tool]]


_CRM_NAMESPACE_TOOL: Final[dict[str, JsonValue]] = {
    "type": "namespace",
    "name": "crm",
    "description": "CRM lookups",
    "tools": [
        {
            "type": "function",
            "name": "find_owner",
            "description": "Find the owner of an account",
            "parameters": {"type": "object", "properties": {"account": {"type": "string"}}, "required": ["account"]},
        }
    ],
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    "tools",
    (
        pytest.param([{"type": "tool_search"}], id="tool-search-alone"),
        pytest.param(
            [
                {"type": "tool_search"},
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": _WEATHER_SCHEMA},
                    "defer_loading": True,
                },
            ],
            id="tool-search-with-deferred-function",
        ),
        pytest.param([_CRM_NAMESPACE_TOOL], id="namespace-alone"),
        pytest.param([_CHAT_WEATHER_TOOL, _CRM_NAMESPACE_TOOL], id="namespace-with-function"),
    ),
)
async def test_counter_sends_the_tools_chat_inference_makes_from_tool_search_and_namespace(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    tools: list[dict[str, JsonValue]],
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [{"role": "user", "content": "Who owns the north region account?"}]
    config: Final = AnthropicConfig()
    inference: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=deepcopy(messages),
        optional_params=config.map_openai_params({"tools": deepcopy(tools)}, {}, "claude-opus-5-5", drop_params=False),
        litellm_params={},
        headers={},
    )

    result, bodies = await _counted_body(counter_type, count_endpoint, messages, tools, "openai")

    assert result is not None
    assert [body.get("tools") for body in bodies] == [inference["tools"]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    "blank",
    (
        pytest.param("", id="empty-string"),
        pytest.param("  ", id="whitespace"),
        pytest.param([{"type": "text", "text": ""}], id="empty-text-block"),
    ),
)
async def test_counter_sends_a_blank_user_turn_as_the_text_chat_inference_sends(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    blank: JsonValue,
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [
        {"role": "user", "content": "Remember the number 7."},
        {"role": "assistant", "content": "OK."},
        {"role": "user", "content": blank},
    ]
    inference: Final = AnthropicConfig().transform_request(
        model="claude-opus-5-5", messages=deepcopy(messages), optional_params={}, litellm_params={}, headers={}
    )

    result, bodies = await _counted_body(counter_type, count_endpoint, messages, None, "openai")

    assert result is not None
    assert result.error is not True
    assert [body["messages"] for body in bodies] == [inference["messages"]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_sends_a_native_image_turn_as_sent_next_to_a_blank_assistant_turn(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}},
                {"type": "text", "text": "What is in this image?"},
            ],
        },
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Describe it."},
    ]

    result, bodies = await _counted_body(counter_type, count_endpoint, deepcopy(messages), None, "openai")

    assert result is not None
    assert result.error is not True
    assert [body["messages"] for body in bodies] == [messages]


_ANSWER_SCHEMA: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_sends_the_structured_output_tool_choice_and_thinking_chat_inference_sends(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter], count_endpoint: str
) -> None:
    """count_tokens refuses the beta output_format that chat inference sends, so the count carries the same
    schema as output_config.format, next to the inference request's thinking and tool_choice."""
    messages: Final[list[dict[str, JsonValue]]] = [{"role": "user", "content": "Weather in SF?"}]
    tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": _WEATHER_SCHEMA},
    }
    chat_params: Final[dict[str, JsonValue]] = {
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": _ANSWER_SCHEMA}},
        "reasoning_effort": "low",
        "tool_choice": "auto",
    }
    config: Final = AnthropicConfig()
    inference: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=deepcopy(messages),
        optional_params=config.map_openai_params(
            {**chat_params, "tools": [tool]}, {}, "claude-opus-5-5", drop_params=False
        ),
        litellm_params={},
        headers={},
    )

    _, bodies = await _counted_body(counter_type, count_endpoint, messages, [tool], "openai", chat_params)

    (body,) = bodies
    assert "output_format" not in body
    assert body["output_config"] == {**inference.get("output_config", {}), "format": inference["output_format"]}
    assert (body["thinking"], body["tool_choice"], body["tools"]) == (
        inference["thinking"],
        inference["tool_choice"],
        inference["tools"],
    )


_MESSAGES_CONFIGS: Final = MappingProxyType(
    {AnthropicTokenCounter: AnthropicMessagesConfig, AzureAIAnthropicTokenCounter: AzureAnthropicMessagesConfig}
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize(
    ("model", "options"),
    (
        ("claude-sonnet-4-5", {"tool_choice": {"type": "any"}, "thinking": {"type": "enabled", "budget_tokens": 2048}}),
        ("claude-haiku-5-5", {"thinking": {"type": "enabled", "budget_tokens": 2048}}),
        ("claude-opus-5-5", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}),
        ("claude-unlisted-model", {"tool_choice": {"type": "any"}, "thinking": {"type": "enabled", "budget_tokens": 2048}}),
    ),
)
async def test_counter_sends_the_thinking_tool_choice_and_effort_messages_inference_sends(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    model: str,
    options: Mapping[str, JsonValue],
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [{"role": "user", "content": "Weather in SF?"}]
    inference: Final = _MESSAGES_CONFIGS[counter_type]().transform_anthropic_messages_request(
        model=model,
        messages=deepcopy(messages),
        anthropic_messages_optional_request_params={**deepcopy(dict(options)), "max_tokens": 4096},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    result, bodies = await _counted_body(
        counter_type, count_endpoint, messages, None, "anthropic", count_options=options, model=model
    )

    (body,) = bodies
    assert result is not None
    assert result.total_tokens == 31
    assert {name: body.get(name) for name in COUNT_TOKEN_OPTION_NAMES} == {
        name: inference.get(name) for name in COUNT_TOKEN_OPTION_NAMES
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_logs_no_advisor_drop_for_the_history_it_reads_its_options_from(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    messages: Final[list[dict[str, JsonValue]]] = [
        {"role": "user", "content": "Build a worker pool."},
        {
            "role": "assistant",
            "content": [
                {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_2", "content": "advice"},
                {"type": "text", "text": "Done."},
            ],
        },
        {"role": "user", "content": "Go on."},
    ]

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result, _ = await _counted_body(
            counter_type,
            count_endpoint,
            messages,
            None,
            "anthropic",
            count_options={"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        )

    warnings: Final = [record.getMessage() for record in caplog.records if "advisor block" in record.getMessage()]
    assert (result is not None, warnings) == (True, [])


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_leaves_out_an_option_the_deployment_drops(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter], count_endpoint: str
) -> None:
    sent: Final[SimpleQueue[bytes]] = SimpleQueue()

    def count(request: httpx.Request) -> httpx.Response:
        sent.put(request.content)
        return httpx.Response(200, json={"input_tokens": 31})

    with respx.mock:
        respx.post(count_endpoint).mock(side_effect=count)
        await counter_type().count_tokens(
            model_to_use="claude-sonnet-4-5",
            messages=[{"role": "user", "content": "Weather in SF?"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "api_key": "sk-ant-api03-test-key",
                    "api_base": "https://gateway.example",
                    "additional_drop_params": ["tool_choice"],
                }
            },
            request_model="claude-sonnet-4-5",
            messages_format="anthropic",
            count_options={"tool_choice": {"type": "any"}, "thinking": {"type": "enabled", "budget_tokens": 2048}},
        )

    body: Final = TypeAdapter(dict[str, JsonValue]).validate_json(sent.get())
    assert ("tool_choice" in body, body["thinking"]) == (False, {"type": "enabled", "budget_tokens": 2048})


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
@pytest.mark.parametrize("drop_params", (True, False))
async def test_counter_sends_thinking_display_with_the_beta_messages_inference_adds_for_it(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter],
    count_endpoint: str,
    drop_params: bool,
) -> None:
    thinking: Final[dict[str, JsonValue]] = {"type": "adaptive", "display": "updates"}
    inference_betas: Final = AnthropicModelInfo().thinking_betas(thinking)
    with respx.mock:
        route: Final = respx.post(count_endpoint).mock(return_value=httpx.Response(200, json={"input_tokens": 31}))
        await counter_type().count_tokens(
            model_to_use="claude-opus-5-5",
            messages=[{"role": "user", "content": "Weather in SF?"}],
            contents=None,
            deployment={
                "litellm_params": {
                    "api_key": "sk-ant-api03-test-key",
                    "api_base": "https://gateway.example",
                    "drop_params": drop_params,
                }
            },
            request_model="claude-opus-5-5",
            messages_format="anthropic",
            count_options={"thinking": thinking},
        )

    sent: Final = route.calls.last.request
    assert inference_betas
    assert frozenset(inference_betas) <= frozenset(sent.headers["anthropic-beta"].split(","))
    assert TypeAdapter(dict[str, JsonValue]).validate_json(sent.content)["thinking"] == thinking


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@_COUNTERS
async def test_counter_rejects_a_thinking_budget_messages_inference_rejects_without_calling_anthropic(
    counter_type: type[AnthropicTokenCounter] | type[AzureAIAnthropicTokenCounter], count_endpoint: str
) -> None:
    options: Final[dict[str, JsonValue]] = {"thinking": {"type": "enabled", "budget_tokens": "lots"}}
    with pytest.raises(BadRequestError) as rejected:
        _MESSAGES_CONFIGS[counter_type]().transform_anthropic_messages_request(
            model="claude-opus-5-5",
            messages=[{"role": "user", "content": "Weather in SF?"}],
            anthropic_messages_optional_request_params={**deepcopy(options), "max_tokens": 4096},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

    result, bodies = await _counted_body(
        counter_type,
        count_endpoint,
        [{"role": "user", "content": "Weather in SF?"}],
        None,
        "anthropic",
        count_options=options,
    )

    assert bodies == ()
    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
    assert rejected.value.message in (result.error_message or "")


def test_headers_add_the_compaction_beta_only_for_a_compacted_history():
    config = AnthropicCountTokensConfig()
    auth_header = {"x-api-key": "sk-ant-api03-test-key"}

    with_block = config.get_count_tokens_headers(auth_header, COMPACTED_HISTORY)["anthropic-beta"].split(",")
    plain = config.get_count_tokens_headers(auth_header, [{"role": "user", "content": "hi"}])["anthropic-beta"]

    assert COMPACTION_BETA in with_block
    assert ANTHROPIC_TOKEN_COUNTING_BETA_VERSION in with_block
    assert plain == ANTHROPIC_TOKEN_COUNTING_BETA_VERSION


def test_headers_add_the_fallback_beta_only_for_a_history_that_echoes_the_block():
    config: Final = AnthropicCountTokensConfig()
    auth_header: Final = {"x-api-key": "sk-ant-api03-test-key"}

    with_block: Final = config.get_count_tokens_headers(auth_header, FALLBACK_HISTORY)["anthropic-beta"].split(",")
    plain: Final = config.get_count_tokens_headers(auth_header, [{"role": "user", "content": "hi"}])["anthropic-beta"]

    assert FALLBACK_BETA in with_block
    assert ANTHROPIC_TOKEN_COUNTING_BETA_VERSION in with_block
    assert plain == ANTHROPIC_TOKEN_COUNTING_BETA_VERSION


@pytest.mark.parametrize("provider", ("azure_ai", "vertex_ai"))
def test_platform_count_betas_carry_the_fallback_beta_only_for_a_history_that_echoes_the_block(provider: str) -> None:
    assert FALLBACK_BETA in count_tokens_feature_betas(provider, {}, FALLBACK_HISTORY)
    assert FALLBACK_BETA not in count_tokens_feature_betas(provider, {}, [{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_handler_sends_the_compaction_beta_with_a_compacted_history(httpx_transport_clients):
    with respx.mock:
        route = respx.post("https://gateway.example/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 404})
        )
        result = await AnthropicCountTokensHandler().handle_count_tokens_request(
            model="claude-sonnet-5-5",
            messages=COMPACTED_HISTORY,
            auth_header={"x-api-key": "sk-ant-api03-test-key"},
            api_base="https://gateway.example",
        )

    assert result == {"input_tokens": 404}
    betas = route.calls.last.request.headers["anthropic-beta"].split(",")
    assert COMPACTION_BETA in betas
    assert ANTHROPIC_TOKEN_COUNTING_BETA_VERSION in betas


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@pytest.mark.parametrize(
    ("context_management", "forwarded", "sent_beta", "unsent_beta"),
    (
        pytest.param(
            {"edits": [{"type": "compact_20260112"}]},
            {"edits": [{"type": "compact_20260112"}]},
            ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value,
            ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
            id="compact",
        ),
        pytest.param(
            {"edits": [{"type": "clear_tool_uses_20250919"}]},
            {"edits": [{"type": "clear_tool_uses_20250919"}]},
            ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
            ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value,
            id="clearing",
        ),
        pytest.param(
            [{"type": "compaction", "compact_threshold": 150000}],
            {"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 150000}}]},
            ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value,
            ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
            id="openai_list_form",
        ),
    ),
)
async def test_counter_forwards_context_management_with_the_beta_inference_sends(
    context_management: JsonValue, forwarded: JsonValue, sent_beta: str, unsent_beta: str
) -> None:
    """Anthropic counts an unsigned compaction block only under the compact_20260112 edit that inference sends,
    and a clearing edit changes the count, so the count carries the request's context_management as inference
    sends it, the OpenAI list form mapped to edits, and its beta."""
    with respx.mock:
        route: Final = respx.post("https://gateway.example/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 259})
        )
        result: Final = await AnthropicTokenCounter().count_tokens(
            model_to_use="claude-opus-5-5",
            messages=[{"role": "assistant", "content": [{"type": "compaction", "content": "Recipe app summary."}]}],
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-ant-api03-test-key", "api_base": "https://gateway.example"}},
            context_management=CountContextManagement(spec=context_management, drop_invalid_edits=False),
        )

    sent: Final = route.calls.last.request
    betas: Final = sent.headers["anthropic-beta"].split(",")
    assert result is not None and result.total_tokens == 259
    assert TypeAdapter(dict[str, JsonValue]).validate_json(sent.content)["context_management"] == forwarded
    assert (sent_beta in betas, unsent_beta in betas) == (True, False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport_clients")
@pytest.mark.parametrize("context_management", ({}, {"edits": []}, []), ids=("empty_object", "empty_edits", "empty_list"))
async def test_counter_leaves_out_context_management_without_edits(context_management: JsonValue) -> None:
    """Anthropic's count endpoint rejects a context_management with no edits, which inference accepts, so the count
    leaves it out and adds no context-management beta."""
    with respx.mock:
        route: Final = respx.post("https://gateway.example/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 11})
        )
        result: Final = await AnthropicTokenCounter().count_tokens(
            model_to_use="claude-opus-5-5",
            messages=[{"role": "user", "content": "Hello"}],
            contents=None,
            deployment={"litellm_params": {"api_key": "sk-ant-api03-test-key", "api_base": "https://gateway.example"}},
            context_management=CountContextManagement(spec=context_management, drop_invalid_edits=False),
        )

    sent: Final = route.calls.last.request
    betas: Final = frozenset(sent.headers.get("anthropic-beta", "").split(","))
    assert result is not None and result.total_tokens == 11
    assert "context_management" not in TypeAdapter(dict[str, JsonValue]).validate_json(sent.content)
    assert not betas & {
        ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value,
        ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
    }


@pytest.mark.parametrize(
    ("additional_drop_params", "kept"),
    (
        (["thinking", 5, None], ("output_config",)),
        (("thinking",), ("output_config",)),
        ("thinking", ("output_config", "thinking")),
        (None, ("output_config", "thinking")),
    ),
)
def test_drop_paths_skip_entries_and_values_inference_skips(additional_drop_params: object, kept: tuple[str, ...]) -> None:
    options: Final[dict[str, JsonValue]] = {
        "output_config": {"effort": "low"},
        "thinking": {"type": "enabled", "budget_tokens": 2048},
    }

    assert without_dropped_paths(options, additional_drop_params) == {name: options[name] for name in kept}


@pytest.mark.parametrize("config_type", (AnthropicCountTokensConfig, AzureAIAnthropicCountTokensConfig))
def test_validate_request_accepts_a_tool_call_turn_without_content(
    config_type: type[AnthropicCountTokensConfig],
) -> None:
    """OpenAI leaves ``content`` optional on an assistant ``tool_calls`` turn, and an SDK dump that drops
    None values leaves the key out, so the shape the chat translation already counts is not rejected here."""
    validated: Final = config_type().validate_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call-1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
        ],
    )

    assert validated is None


@pytest.mark.parametrize("config_type", (AnthropicCountTokensConfig, AzureAIAnthropicCountTokensConfig))
def test_validate_request_still_requires_content_on_a_plain_turn(
    config_type: type[AnthropicCountTokensConfig],
) -> None:
    """A turn that carries neither content nor tool calls has nothing to count and is still refused."""
    with pytest.raises(ValueError, match="Message 1 must have a 'content' field"):
        config_type().validate_request(
            model="claude-opus-5-5",
            messages=[{"role": "user", "content": "Weather in SF?"}, {"role": "assistant"}],
        )
