import json
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.guardrails_ai.guardrails_ai import (
    GuardrailsAI,
)
from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2
from litellm.types.utils import Choices, Message, ModelResponse


def test_guardrails_ai_init_registers_the_configured_guardrail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "guardrail_name_config_map", {})

    init_guardrails_v2(
        all_guardrails=[
            {
                "guardrail_name": "gibberish-guard",
                "litellm_params": {
                    "guardrail": "guardrails_ai",
                    "guard_name": "gibberish_guard",
                    "mode": "post_call",
                    "api_base": "http://guardrails.test",
                },
            }
        ],
        config_file_path="",
    )

    callbacks = [callback for callback in litellm.callbacks if isinstance(callback, GuardrailsAI)]
    assert len(callbacks) == 1
    assert callbacks[0].guardrail_name == "gibberish-guard"
    assert callbacks[0].guardrails_ai_guard_name == "gibberish_guard"
    assert callbacks[0].event_hook == "post_call"


@pytest.mark.asyncio
async def test_guardrails_ai_process_input():
    """Test the process_input method of GuardrailsAI with various scenarios"""
    from litellm.proxy.guardrails.guardrail_hooks.guardrails_ai.guardrails_ai import (
        GuardrailsAIResponse,
    )

    # Initialize the GuardrailsAI instance
    guardrails_ai_guardrail = GuardrailsAI(
        guardrail_name="test_guard",
        api_base="http://test.example.com",
        guard_name="gibberish-guard",
    )

    # Test case 1: Valid completion call with messages
    with patch.object(
        guardrails_ai_guardrail,
        "make_guardrails_ai_api_request",
        return_value=GuardrailsAIResponse(
            rawLlmOutput="processed text",
        ),
    ) as mock_api_request:

        data = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "Hello, how are you?"},
            ]
        }

        result = await guardrails_ai_guardrail.process_input(data, "completion")

        # Verify the API was called with the user message
        mock_api_request.assert_called_once_with(
            llm_output="Hello, how are you?", request_data=data
        )

        # Verify the message was updated
        assert result["messages"][1]["content"] == "processed text"
        # System message should remain unchanged
        assert result["messages"][0]["content"] == "You are a helpful assistant"

    # Test case 2: Valid acompletion call with messages
    with patch.object(
        guardrails_ai_guardrail,
        "make_guardrails_ai_api_request",
        return_value=GuardrailsAIResponse(
            rawLlmOutput="async processed text",
        ),
    ) as mock_api_request:

        data = {"messages": [{"role": "user", "content": "What is the weather?"}]}

        result = await guardrails_ai_guardrail.process_input(data, "acompletion")

        mock_api_request.assert_called_once_with(
            llm_output="What is the weather?", request_data=data
        )

        assert result["messages"][0]["content"] == "async processed text"

    # Test case 3: Invalid request without messages
    data_no_messages = {"model": "gpt-3.5-turbo"}

    result = await guardrails_ai_guardrail.process_input(data_no_messages, "completion")

    # Should return data unchanged
    assert result == data_no_messages

    # Test case 4: Messages with no user text (get_last_user_message returns None)
    with patch(
        "litellm.litellm_core_utils.prompt_templates.common_utils.get_last_user_message",
        return_value=None,
    ):
        data = {
            "messages": [{"role": "system", "content": "You are a helpful assistant"}]
        }

        result = await guardrails_ai_guardrail.process_input(data, "completion")

        # Should return data unchanged when no user message found
        assert result == data

    # Test case 5: Different call_type that should not be processed
    data = {"messages": [{"role": "user", "content": "Hello"}]}

    result = await guardrails_ai_guardrail.process_input(data, "embeddings")

    # Should return data unchanged for non-completion call types
    assert result == data

    # Test case 6: Complex conversation with multiple messages
    with patch.object(
        guardrails_ai_guardrail,
        "make_guardrails_ai_api_request",
        return_value=GuardrailsAIResponse(
            rawLlmOutput="sanitized message",
        ),
    ) as mock_api_request:

        data = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Second question"},
            ]
        }

        result = await guardrails_ai_guardrail.process_input(data, "completion")

        # Should process the last user message
        mock_api_request.assert_called_once_with(
            llm_output="Second question", request_data=data
        )

        # Only the last user message should be updated
        assert result["messages"][0]["content"] == "You are a helpful assistant"
        assert result["messages"][1]["content"] == "First question"
        assert result["messages"][2]["content"] == "First answer"
        assert result["messages"][3]["content"] == "sanitized message"

    # Test case 7: Test validatedOutput preference over rawLlmOutput
    with patch.object(
        guardrails_ai_guardrail,
        "make_guardrails_ai_api_request",
        return_value=GuardrailsAIResponse(
            rawLlmOutput="Somtimes I hav spelling errors in my vriting",
            validatedOutput="Sometimes I have spelling errors in my writing",
            validationPassed=True,
            callId="test-123",
        ),
    ) as mock_api_request:

        data = {
            "messages": [
                {
                    "role": "user",
                    "content": "Somtimes I hav spelling errors in my vriting",
                }
            ]
        }

        result = await guardrails_ai_guardrail.process_input(data, "completion")

        mock_api_request.assert_called_once_with(
            llm_output="Somtimes I hav spelling errors in my vriting", request_data=data
        )

        # Should use validatedOutput when available
        assert (
            result["messages"][0]["content"]
            == "Sometimes I have spelling errors in my writing"
        )

    # Test case 8: Test fallback to rawLlmOutput when validatedOutput is not present
    with patch.object(
        guardrails_ai_guardrail,
        "make_guardrails_ai_api_request",
        return_value=GuardrailsAIResponse(
            rawLlmOutput="fallback text",
            validatedOutput="",  # Empty validatedOutput
            validationPassed=True,
            callId="test-456",
        ),
    ) as mock_api_request:

        data = {"messages": [{"role": "user", "content": "Test message"}]}

        result = await guardrails_ai_guardrail.process_input(data, "completion")

        assert result["messages"][0]["content"] == "fallback text"

    # Test case 9: Test fallback to original text when neither validatedOutput nor rawLlmOutput is present
    with patch.object(
        guardrails_ai_guardrail,
        "make_guardrails_ai_api_request",
        return_value={},  # Empty response
    ) as mock_api_request:

        data = {"messages": [{"role": "user", "content": "Original message"}]}

        result = await guardrails_ai_guardrail.process_input(data, "completion")

        # Should keep original content when no output fields are present
        assert result["messages"][0]["content"] == "Original message"


class _RecordingGuardrailsClient:
    def __init__(self, status_code: int, body: dict[str, object]) -> None:
        self.status_code = status_code
        self.body = body
        self.posts: list[dict[str, object]] = []

    async def post(self, **kwargs: object) -> httpx.Response:
        self.posts.append(kwargs)
        return httpx.Response(self.status_code, json=self.body)


def _guardrails_ai() -> GuardrailsAI:
    return GuardrailsAI(guardrail_name="test_guard", api_base="http://guardrails.test", guard_name="gibberish_guard")


@pytest.mark.asyncio
async def test_guardrails_ai_api_request_returns_the_passing_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = {"callId": "call-1", "rawLlmOutput": "hello", "validatedOutput": "hello", "validationPassed": True}
    client = _RecordingGuardrailsClient(200, verdict)
    monkeypatch.setattr(litellm, "module_level_aclient", client)

    result = await _guardrails_ai().make_guardrails_ai_api_request(llm_output="hello", request_data={})

    assert result == verdict
    assert client.posts[0]["url"] == "http://guardrails.test/guards/gibberish_guard/validate"
    assert json.loads(client.posts[0]["data"]) == {"llmOutput": "hello"}


@pytest.mark.asyncio
async def test_post_call_sends_commentary_to_guardrails_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _RecordingGuardrailsClient(200, {"validationPassed": True})
    monkeypatch.setattr(litellm, "module_level_aclient", client)
    guardrail: Final = GuardrailsAI(guardrail_name="note-guard", guard_name="notes", event_hook="post_call", default_on=True)
    response: Final = ModelResponse(
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": "Paris",
                    "provider_specific_fields": {"commentary": "Checking."},
                }
            }
        ]
    )
    await guardrail.async_post_call_success_hook(data={}, user_api_key_dict=UserAPIKeyAuth(), response=response)
    assert json.loads(client.posts[0]["data"]) == {"llmOutput": "Checking.\nParis"}


@pytest.mark.asyncio
async def test_guardrails_ai_api_request_blocks_a_failed_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = {"callId": "call-2", "rawLlmOutput": "asdfgh", "validationPassed": False}
    monkeypatch.setattr(litellm, "module_level_aclient", _RecordingGuardrailsClient(200, verdict))

    with pytest.raises(HTTPException) as exc_info:
        await _guardrails_ai().make_guardrails_ai_api_request(llm_output="asdfgh", request_data={})

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {"error": "Violated guardrail policy", "guardrails_ai_response": verdict}


@pytest.mark.asyncio
async def test_guardrails_ai_pre_call_request_returns_the_first_output_text(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"outputs": [{"name": "text", "shape": [1], "datatype": "BYTES", "data": ["cleaned text"]}]}
    client = _RecordingGuardrailsClient(200, body)
    monkeypatch.setattr(litellm, "module_level_aclient", client)

    result = await _guardrails_ai().make_guardrails_ai_api_request_pre_call_request(
        text_input="raw text", request_data={}
    )

    assert result == "cleaned text"
    assert json.loads(client.posts[0]["data"])["inputs"][0]["data"] == ["raw text"]


class _EchoingGuardrailsClient:
    def __init__(self, rewrite: str | None) -> None:
        self.rewrite = rewrite

    async def post(self, **kwargs: object) -> httpx.Response:
        sent = json.loads(str(kwargs["data"]))["llmOutput"]
        validated = sent if self.rewrite is None else self.rewrite
        return httpx.Response(
            200,
            json={"callId": "call-3", "rawLlmOutput": sent, "validatedOutput": validated, "validationPassed": True},
        )


def _system_then_two_user_messages_with_an_image() -> list[dict[str, object]]:
    return [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "What is in this picture?"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe it in one line"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            ],
        },
    ]


@pytest.mark.asyncio
async def test_guardrails_ai_logging_hook_logs_the_messages_as_sent_when_the_guard_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "module_level_aclient", _EchoingGuardrailsClient(rewrite=None))

    logged_kwargs, _ = await _guardrails_ai().async_logging_hook(
        kwargs={"messages": _system_then_two_user_messages_with_an_image()}, result=None, call_type="acompletion"
    )

    assert logged_kwargs["messages"] == _system_then_two_user_messages_with_an_image()


@pytest.mark.asyncio
async def test_guardrails_ai_logging_hook_logs_the_guard_rewrite_as_the_last_user_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "module_level_aclient", _EchoingGuardrailsClient(rewrite="Describe the [REDACTED]"))
    messages = _system_then_two_user_messages_with_an_image()

    logged_kwargs, _ = await _guardrails_ai().async_logging_hook(
        kwargs={"messages": messages}, result=None, call_type="acompletion"
    )

    assert logged_kwargs["messages"] == [messages[0], {"role": "user", "content": "Describe the [REDACTED]"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, messages",
    [
        ("aembedding", [{"role": "user", "content": "my phone is 212-555-0187"}]),
        ("acompletion", [{"role": "system", "content": "You are a helpful assistant"}]),
        ("acompletion", None),
    ],
    ids=["not_a_chat_call", "no_user_message", "no_messages"],
)
async def test_guardrails_ai_logging_hook_skips_the_guard_when_there_is_no_chat_prompt_to_validate(
    monkeypatch: pytest.MonkeyPatch, call_type: str, messages: list[dict[str, object]] | None
) -> None:
    client = _RecordingGuardrailsClient(200, {"validatedOutput": "[REDACTED]", "validationPassed": True})
    monkeypatch.setattr(litellm, "module_level_aclient", client)
    kwargs = {"messages": messages}

    logged_kwargs, logged_result = await _guardrails_ai().async_logging_hook(
        kwargs=kwargs, result="reply", call_type=call_type
    )

    assert (logged_kwargs, logged_result) == ({"messages": messages}, "reply")
    assert client.posts == []


@pytest.mark.asyncio
async def test_guardrails_ai_logging_hook_logs_the_rewrite_from_an_inputs_format_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {"outputs": [{"name": "text", "shape": [1], "datatype": "BYTES", "data": ["my phone is [REDACTED]"]}]}
    client = _RecordingGuardrailsClient(200, body)
    monkeypatch.setattr(litellm, "module_level_aclient", client)
    guardrail = GuardrailsAI(
        guardrail_name="test_guard",
        api_base="http://guardrails.test",
        guard_name="pii_guard",
        guardrails_ai_api_input_format="inputs",
    )

    logged_kwargs, _ = await guardrail.async_logging_hook(
        kwargs={"messages": [{"role": "user", "content": "my phone is 212-555-0187"}]},
        result=None,
        call_type="acompletion",
    )

    assert logged_kwargs["messages"] == [{"role": "user", "content": "my phone is [REDACTED]"}]
    assert json.loads(client.posts[0]["data"])["inputs"][0]["data"] == ["my phone is 212-555-0187"]
