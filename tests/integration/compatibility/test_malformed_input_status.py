"""A chat content part of an unknown type and a completions prompt of the wrong type are the caller's mistake, so the
proxy answers 400 naming the field and never calls the deployment."""

from __future__ import annotations

from typing import Final

import pytest
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows
from integration.compatibility._status_code_audit import (
    CHAT,
    MESSAGE,
    RESPONSE,
    USER_MESSAGES,
    assert_no_provider_call,
    invalid_request,
    json_response,
    one_outbound,
    post,
    register,
)
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(180)

_TEXT_COMPLETION: Final[dict[str, JsonValue]] = {
    "id": "cmpl-$UNIQUE_ID",
    "object": "text_completion",
    "created": 1,
    "model": "Qwen/Qwen3-0.6B",
    "choices": [{"index": 0, "text": "scripted", "finish_reason": "stop", "logprobs": None}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_TEXT_PART: Final[dict[str, JsonValue]] = {"type": "text", "text": "Reply with the single word: ok"}


@pytest.mark.parametrize(
    ("path", "upstream", "malformed", "param", "valid"),
    (
        pytest.param(
            "/v1/chat/completions",
            CHAT,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [_TEXT_PART, {"type": "future_block", "future_block": {"value": "ignore me"}}],
                    }
                ]
            },
            "messages[0].content[1].type",
            {"messages": [{"role": "user", "content": [_TEXT_PART]}]},
            id="chat_unknown_content_part_type",
        ),
        pytest.param(
            "/v1/chat/completions",
            CHAT,
            {
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [{"text": "a part with no type"}]},
                ]
            },
            "messages[1].content[0].type",
            {"messages": [{"role": "user", "content": "Hello"}]},
            id="chat_content_part_without_type",
        ),
        pytest.param(
            "/v1/completions",
            _TEXT_COMPLETION,
            {"prompt": {"not": "a prompt"}},
            "prompt",
            {"prompt": "Reply with the single word: ok"},
            id="completions_object_prompt",
        ),
        pytest.param(
            "/v1/completions",
            _TEXT_COMPLETION,
            {"prompt": 7},
            "prompt",
            {"prompt": ["Reply with the single word: ok"]},
            id="completions_number_prompt",
        ),
    ),
)
def test_malformed_input_is_a_400_naming_the_field(
    gateway: Gateway,
    scenario: Scenario,
    path: str,
    upstream: dict[str, JsonValue],
    malformed: dict[str, JsonValue],
    param: str,
    valid: dict[str, JsonValue],
) -> None:
    identity, handle = register(scenario, "malformed-input", json_response(upstream))
    model: Final = scenario.model(model="hosted_vllm/Qwen/Qwen3-0.6B", api_base=handle.api_base(), api_key=identity)

    error: Final = invalid_request(post(gateway, path, {"model": model, **malformed}))

    assert error.get("param") == param, error
    assert param in str(error.get("message")), error
    assert_no_provider_call(gateway, identity)

    accepted: Final = post(gateway, path, {"model": model, **valid})
    assert accepted.status_code == 200, accepted.text
    one_outbound(gateway, identity)


@pytest.mark.parametrize(
    ("path", "deployment_model", "upstream", "malformed", "param", "valid"),
    (
        pytest.param(
            "/v1/chat/completions",
            "openai/gpt-4o-mini",
            CHAT,
            {"messages": 123},
            "messages",
            {"messages": USER_MESSAGES},
            id="chat_number_messages",
        ),
        pytest.param(
            "/v1/chat/completions",
            "openai/gpt-4o-mini",
            CHAT,
            {"messages": {"role": "user", "content": "Hello"}},
            "messages",
            {"messages": USER_MESSAGES},
            id="chat_object_messages",
        ),
        pytest.param(
            "/v1/chat/completions",
            "openai/gpt-4o-mini",
            CHAT,
            {"messages": "Hello"},
            "messages",
            {"messages": USER_MESSAGES},
            id="chat_string_messages",
        ),
        pytest.param(
            "/v1/messages",
            "anthropic/claude-haiku-4-5",
            MESSAGE,
            {"messages": "Hello", "max_tokens": 16},
            "messages",
            {"messages": USER_MESSAGES, "max_tokens": 16},
            id="messages_string_messages_native",
        ),
        pytest.param(
            "/v1/messages",
            "anthropic/claude-haiku-4-5",
            MESSAGE,
            {"messages": {"role": "user", "content": "Hello"}, "max_tokens": 16},
            "messages",
            {"messages": USER_MESSAGES, "max_tokens": 16},
            id="messages_object_messages_native",
        ),
        pytest.param(
            "/v1/messages",
            "anthropic/claude-haiku-4-5",
            MESSAGE,
            {"messages": 123, "max_tokens": 16},
            "messages",
            {"messages": USER_MESSAGES, "max_tokens": 16},
            id="messages_number_messages_native",
        ),
        pytest.param(
            "/v1/messages",
            "anthropic/claude-haiku-4-5",
            MESSAGE,
            {"messages": None, "max_tokens": 16},
            "messages",
            {"messages": USER_MESSAGES, "max_tokens": 16},
            id="messages_null_messages_native",
        ),
        pytest.param(
            "/v1/messages",
            "hosted_vllm/Qwen/Qwen3-0.6B",
            CHAT,
            {"messages": 123, "max_tokens": 16},
            "messages",
            {"messages": USER_MESSAGES, "max_tokens": 16},
            id="messages_number_messages_chat_bridge",
        ),
        pytest.param(
            "/v1/responses",
            "openai/gpt-4o-mini",
            RESPONSE,
            {"input": 123},
            "input",
            {"input": "Hello"},
            id="responses_number_input_native",
        ),
        pytest.param(
            "/v1/responses",
            "anthropic/claude-haiku-4-5",
            MESSAGE,
            {"input": True},
            "input",
            {"input": [{"role": "user", "content": "Hello"}]},
            id="responses_boolean_input_bridge",
        ),
        pytest.param(
            "/v1/chat/completions",
            "openai/gpt-4o-mini",
            CHAT,
            {"messages": 123, "stream": True},
            "messages",
            {"messages": USER_MESSAGES},
            id="chat_number_messages_streaming",
        ),
        pytest.param(
            "/v1/responses",
            "openai/gpt-4o-mini",
            RESPONSE,
            {"input": 1.5, "stream": True},
            "input",
            {"input": "Hello"},
            id="responses_decimal_input_streaming",
        ),
        pytest.param(
            "/v1/messages",
            "hosted_vllm/Qwen/Qwen3-0.6B",
            CHAT,
            {"messages": "Hello", "max_tokens": 16},
            "messages",
            {"messages": USER_MESSAGES, "max_tokens": 16},
            id="messages_string_messages_chat_bridge",
        ),
    ),
)
def test_wrong_typed_conversation_is_a_400_naming_the_field(
    gateway: Gateway,
    scenario: Scenario,
    path: str,
    deployment_model: str,
    upstream: dict[str, JsonValue],
    malformed: dict[str, JsonValue],
    param: str,
    valid: dict[str, JsonValue],
) -> None:
    identity, handle = register(scenario, "wrong-typed-conversation", json_response(upstream))
    model: Final = scenario.model(model=deployment_model, api_base=handle.api_base(), api_key=identity)

    error: Final = invalid_request(post(gateway, path, {"model": model, **malformed}))

    assert error.get("param") == (None if path == "/v1/messages" else param), error
    assert f"Invalid type for '{param}'" in str(error.get("message")), error
    assert_no_provider_call(gateway, identity)

    accepted: Final = post(gateway, path, {"model": model, **valid})
    assert accepted.status_code == 200, accepted.text
    one_outbound(gateway, identity)


_EMBEDDING: Final[dict[str, JsonValue]] = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}


@pytest.mark.parametrize(
    ("path", "deployment_model", "upstream", "malformed", "valid"),
    (
        pytest.param(
            "/v1/chat/completions",
            "openai/gpt-4o-mini",
            CHAT,
            {"messages": USER_MESSAGES, "additional_drop_params": 7},
            {"messages": USER_MESSAGES, "additional_drop_params": ["temperature"]},
            id="chat_number",
        ),
        pytest.param(
            "/v1/chat/completions",
            "openai/gpt-4o-mini",
            CHAT,
            {"messages": USER_MESSAGES, "additional_drop_params": ["temperature", 5], "stream": True},
            {"messages": USER_MESSAGES, "additional_drop_params": []},
            id="chat_list_with_a_number_streaming",
        ),
        pytest.param(
            "/v1/embeddings",
            "openai/text-embedding-3-small",
            _EMBEDDING,
            {"input": "Hello", "additional_drop_params": 7},
            {"input": "Hello", "additional_drop_params": ["dimensions"]},
            id="embeddings_number",
        ),
        pytest.param(
            "/v1/responses",
            "openai/gpt-4o-mini",
            RESPONSE,
            {"input": "Hello", "additional_drop_params": "temperature"},
            {"input": "Hello", "additional_drop_params": ["temperature"]},
            id="responses_string",
        ),
        pytest.param(
            "/v1/messages",
            "hosted_vllm/Qwen/Qwen3-0.6B",
            CHAT,
            {"messages": USER_MESSAGES, "max_tokens": 16, "additional_drop_params": 7},
            {"messages": USER_MESSAGES, "max_tokens": 16, "additional_drop_params": ["temperature"]},
            id="messages_number_chat_bridge",
        ),
    ),
)
def test_malformed_additional_drop_params_is_a_400_naming_the_field(
    gateway: Gateway,
    scenario: Scenario,
    path: str,
    deployment_model: str,
    upstream: dict[str, JsonValue],
    malformed: dict[str, JsonValue],
    valid: dict[str, JsonValue],
) -> None:
    identity, handle = register(scenario, "malformed-drop-params", json_response(upstream))
    model: Final = scenario.model(model=deployment_model, api_base=handle.api_base(), api_key=identity)

    error: Final = invalid_request(post(gateway, path, {"model": model, **malformed}))

    assert error.get("param") == (None if path == "/v1/messages" else "additional_drop_params"), error
    assert "additional_drop_params" in str(error.get("message")), error
    assert_no_provider_call(gateway, identity)

    accepted: Final = post(gateway, path, {"model": model, **valid})
    assert accepted.status_code == 200, accepted.text
    one_outbound(gateway, identity)


def test_single_input_item_object_still_reaches_a_bridged_provider(gateway: Gateway, scenario: Scenario) -> None:
    identity, handle = register(scenario, "single-input-item", json_response(MESSAGE))
    model: Final = scenario.model(model="anthropic/claude-haiku-4-5", api_base=handle.api_base(), api_key=identity)

    accepted: Final = post(gateway, "/v1/responses", {"model": model, "input": {"role": "user", "content": "Hello"}})

    assert accepted.status_code == 200, accepted.text
    assert one_outbound(gateway, identity)["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
    ]


@pytest.mark.parametrize(
    ("path", "body", "call_type"),
    (
        pytest.param("/v1/chat/completions", {"messages": 123}, "acompletion", id="chat"),
        pytest.param("/v1/messages", {"messages": 123, "max_tokens": 16}, "anthropic_messages", id="messages"),
        pytest.param("/v1/responses", {"input": 123}, "aresponses", id="responses"),
    ),
)
def test_wrong_typed_conversation_is_logged_as_its_endpoint_call(
    gateway: Gateway, scenario: Scenario, path: str, body: dict[str, JsonValue], call_type: str
) -> None:
    identity, handle = register(scenario, "wrong-typed-logged", json_response(MESSAGE))
    model: Final = scenario.model(model="anthropic/claude-haiku-4-5", api_base=handle.api_base(), api_key=identity)

    invalid_request(post(gateway, path, {"model": model, **body}, headers={"User-Agent": "wrong-typed-probe/1.0"}))

    rows: Final = eventually(
        lambda: read_rows(
            'SELECT call_type, request_tags FROM "LiteLLM_SpendLogs" WHERE model_group=%s AND status=%s',
            (model, "failure"),
        ),
        lambda values: len(values) == 1,
        seconds=70,
    )
    assert rows[0]["call_type"] == call_type, rows
    assert "User-Agent: wrong-typed-probe/1.0" in str(rows[0]["request_tags"]), rows
    assert_no_provider_call(gateway, identity)
