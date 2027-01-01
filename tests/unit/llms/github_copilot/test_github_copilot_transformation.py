import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm

# Import at the top to make the patch work correctly
from litellm import ModelResponse, completion
from litellm.exceptions import AuthenticationError
from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig
from litellm.llms.github_copilot.common_utils import (
    API_VERSION,
    EDITOR_PLUGIN_VERSION,
    USER_AGENT,
    VSCODE_CHAT_INTEGRATION_ID,
    GetAccessTokenError,
)
from litellm.types.llms.anthropic import AnthropicThinkingParam
from litellm.types.llms.openai import AllMessageValues
from tests.thinking_after_text import FIRST, MESSAGES, SECOND, TURN


def test_copilot_chat_drops_uncompilable_patterns_from_values_and_property_keys() -> None:
    unicode_pattern: Final = r"^\p{Cc}+$"
    preserved_properties: Final = {
        "slug": {"type": "string", "pattern": r"^(?!__)[a-z]+$"},
        "ascii": {"type": "string", "pattern": r"^[a-z]+$"},
        "literal": {"type": "string", "pattern": r"^\\p{Cc}$"},
        "common_escapes": {"type": "string", "pattern": r"^\w+\s\d+$"},
    }
    rejected_properties: Final = {
        "code_point": {"type": "string", "pattern": r"\u{1F600}"},
        "uppercase_property": {"type": "string", "pattern": r"^\P{Cc}+$"},
        "short_property": {"type": "string", "pattern": r"^\pL+$"},
    }
    preserved_keys: Final = {r"^[a-z]+$": {"type": "integer"}}
    parameters: Final = {
        "type": "object",
        "additionalProperties": False,
        "patternProperties": {**preserved_keys, unicode_pattern: {"type": "string"}},
        "required": ["names"],
    }
    names: Final = {"type": "array", "default": [{"pattern": unicode_pattern}]}
    function: Final = {"name": "Artifact", "description": "Create an artifact"}
    tool: Final = {
        "type": "function",
        "function": {
            **function,
            "parameters": {
                **parameters,
                "properties": {
                    **preserved_properties,
                    **rejected_properties,
                    "names": {**names, "items": {"type": "string", "pattern": unicode_pattern}},
                },
            },
        },
    }
    caller_tool: Final = json.dumps(tool)
    result: Final = GithubCopilotConfig().transform_request(
        model="gpt-4.1",
        messages=[{"role": "user", "content": "Say hello"}],
        optional_params={"tools": [tool]},
        litellm_params={"custom_llm_provider": "github_copilot"},
        headers={},
    )
    assert result["tools"] == [
        {
            "type": "function",
            "function": {
                **function,
                "parameters": {
                    **parameters,
                    "additionalProperties": {"type": "string"},
                    "patternProperties": preserved_keys,
                    "properties": {
                        **preserved_properties,
                        **{name: {"type": "string"} for name in rejected_properties},
                        "names": {**names, "items": {"type": "string"}},
                    },
                },
            },
        }
    ]
    assert json.dumps(tool) == caller_tool


_LETTER_PATTERN: Final = r"^\p{L}+$"
_LETTER_STRING: Final = {"type": "string", "pattern": _LETTER_PATTERN}


@pytest.mark.parametrize(
    "protected",
    (
        {"oneOf": [_LETTER_STRING, {"type": "string"}]},
        {"not": _LETTER_STRING},
        {"if": _LETTER_STRING, "then": False, "else": True},
        {"if": True, "then": _LETTER_STRING, "else": _LETTER_STRING},
        {"patternProperties": {_LETTER_PATTERN: {"type": "string"}}, "additionalProperties": {"type": "integer"}},
        {"$defs": {"letters": _LETTER_STRING}, "anyOf": [{"$ref": "#/properties/protected/$defs/letters"}]},
    ),
    ids=("one-of", "not", "condition", "conditional-branches", "typed-fallback", "reference"),
)
def test_copilot_chat_preserves_the_whole_protected_tool(protected: Mapping[str, object]) -> None:
    function: Final = {"name": "Artifact", "description": "Create an artifact"}
    parameters: Final = {"type": "object", "properties": {"protected": protected, "name": _LETTER_STRING}}
    tool: Final = {"type": "function", "function": {**function, "parameters": parameters}}
    original: Final = json.dumps(tool)
    result: Final = GithubCopilotConfig().transform_request(
        model="gpt-4.1",
        messages=[{"role": "user", "content": "Say hello"}],
        optional_params={"tools": [tool]},
        litellm_params={"custom_llm_provider": "github_copilot"},
        headers={},
    )
    assert result["tools"] == [json.loads(original)]
    assert parameters["properties"]["name"] == {"type": "string", "pattern": _LETTER_PATTERN}


def test_github_copilot_config_get_openai_compatible_provider_info():
    """Test the GitHub Copilot configuration provider info retrieval."""

    config = GithubCopilotConfig()

    # Mock the authenticator to avoid actual API calls
    mock_api_key = "gh.test-key-123456789"
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = mock_api_key
    # Test with dynamic endpoint
    config.authenticator.get_api_base.return_value = "https://api.enterprise.githubcopilot.com"

    # Test with default values
    model = "github_copilot/gpt-4"
    (
        api_base,
        dynamic_api_key,
        custom_llm_provider,
    ) = config.get_openai_compatible_provider_info(
        model=model,
        api_base=None,
        api_key=None,
        custom_llm_provider="github_copilot",
    )

    assert api_base == "https://api.enterprise.githubcopilot.com"
    assert dynamic_api_key == mock_api_key
    assert custom_llm_provider == "github_copilot"

    # Test fallback to default if no dynamic endpoint
    config.authenticator.get_api_base.return_value = None
    (
        api_base,
        dynamic_api_key,
        custom_llm_provider,
    ) = config.get_openai_compatible_provider_info(
        model=model,
        api_base=None,
        api_key=None,
        custom_llm_provider="github_copilot",
    )
    assert api_base == "https://api.githubcopilot.com"

    # Test with authentication failure
    config.authenticator.get_api_key.side_effect = GetAccessTokenError(
        message="Failed to get API key",
        status_code=401,
    )

    with pytest.raises(AuthenticationError) as excinfo:
        config.get_openai_compatible_provider_info(
            model=model,
            api_base=None,
            api_key=None,
            custom_llm_provider="github_copilot",
        )

    assert "Failed to get API key" in str(excinfo.value)


@patch("litellm.llms.github_copilot.authenticator.Authenticator.get_api_key")
@patch("litellm.main.openai_chat_completions.completion")
@patch("litellm.llms.openai.openai.OpenAIChatCompletion.completion")
def test_completion_github_copilot_mock_response(
    mock_class_completion, mock_instance_completion, mock_get_api_key, monkeypatch
):
    """Test the completion function with GitHub Copilot provider."""

    # Force chat path through the patched openai_chat_completions instance even if
    # a previous test left EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER set in the env.
    monkeypatch.delenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", raising=False)

    mock_api_key = "gh.test-key-123456789"
    mock_get_api_key.return_value = mock_api_key

    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Hello, I'm GitHub Copilot!"
    # Patch both the class method and the live module-level instance to survive
    # conftest module reloads that can swap which class object is in use.
    mock_class_completion.return_value = mock_response
    mock_instance_completion.return_value = mock_response

    messages = [
        {"role": "system", "content": "You're GitHub Copilot, an AI assistant."},
        {"role": "user", "content": "Hello, who are you?"},
    ]

    headers = {
        "editor-version": "Neovim/0.9.0",
        "Copilot-Integration-Id": "vscode-chat",
    }

    response = completion(
        model="github_copilot/gpt-4",
        messages=messages,
        extra_headers=headers,
    )

    assert response is not None

    assert mock_get_api_key.call_count >= 1

    # Exactly one of the two patched targets should have been used.
    invoked = [m for m in (mock_class_completion, mock_instance_completion) if m.called]
    assert len(invoked) == 1
    invoked[0].assert_called_once()
    _, kwargs = invoked[0].call_args

    assert "headers" in kwargs
    assert kwargs.get("model") == "gpt-4"
    assert kwargs.get("messages") == messages


def test_transform_messages_disable_copilot_system_to_assistant(monkeypatch):
    """Test that system messages are converted to assistant unless disable_copilot_system_to_assistant is True."""
    from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig

    # Save original value
    original_flag = litellm.disable_copilot_system_to_assistant
    try:
        # Case 1: Flag is False (default, conversion happens)
        litellm.disable_copilot_system_to_assistant = False
        config = GithubCopilotConfig()
        messages = [
            {"role": "system", "content": "System message."},
            {"role": "user", "content": "User message."},
        ]
        out = config.transform_messages([m.copy() for m in messages], model="github_copilot/gpt-4")
        assert out[0]["role"] == "assistant"
        assert out[1]["role"] == "user"

        # Case 2: Flag is True (conversion does not happen)
        litellm.disable_copilot_system_to_assistant = True
        out = config.transform_messages([m.copy() for m in messages], model="github_copilot/gpt-4")
        assert out[0]["role"] == "system"
        assert out[1]["role"] == "user"

        # Case 3: Flag is False again (conversion happens)
        litellm.disable_copilot_system_to_assistant = False
        out = config.transform_messages([m.copy() for m in messages], model="github_copilot/gpt-4")
        assert out[0]["role"] == "assistant"
        assert out[1]["role"] == "user"
    finally:
        # Restore original value
        litellm.disable_copilot_system_to_assistant = original_flag


@pytest.mark.parametrize(("keep_system", "role"), [(True, "system"), (False, "assistant")])
def test_system_text_blocks_flatten_without_losing_cache_control(
    monkeypatch: pytest.MonkeyPatch, keep_system: bool, role: str
) -> None:
    monkeypatch.setattr(litellm, "disable_copilot_system_to_assistant", keep_system)
    block_marker: Final = {"type": "ephemeral"}
    message_marker: Final = {"type": "ephemeral", "ttl": "1h"}
    text: Final = [
        {"type": "text", "text": "Keep the instruction.", "cache_control": block_marker},
        {"type": "text", "text": "Keep the order."},
    ]
    mixed: Final = [*text, {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}]
    user: Final = {"role": "user", "content": text}
    messages: Final = [
        {"role": "system", "content": text, "name": "policy"},
        {"role": "system", "content": text, "cache_control": message_marker},
        {"role": "system", "content": mixed},
        {"role": "system", "content": []},
        {"role": "system", "content": [{"type": "text", "text": ""}]},
        user,
    ]
    original: Final = json.loads(json.dumps(messages))

    transformed: Final = GithubCopilotConfig().transform_messages(
        cast(list[AllMessageValues], messages), model="github_copilot/claude-sonnet-5.5"
    )

    assert transformed == [
        {
            "role": role,
            "content": "Keep the instruction.\nKeep the order.",
            "cache_control": block_marker,
            "name": "policy",
        },
        {"role": role, "content": "Keep the instruction.\nKeep the order.", "cache_control": message_marker},
        {"role": role, "content": mixed},
        {"role": role, "content": []},
        {"role": role, "content": ""},
        user,
    ]
    assert messages == original


def test_tool_text_blocks_flatten_without_losing_cache_control() -> None:
    block_marker: Final = {"type": "ephemeral"}
    message_marker: Final = {"type": "ephemeral", "ttl": "1h"}
    text: Final = [{"type": "text", "text": "Matches:"}, {"type": "text", "text": "zebra-4417"}]
    cached: Final = [{"type": "text", "text": "Matches: zebra-4417", "cache_control": block_marker}]
    mixed: Final = [*text, {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}]
    user: Final = {"role": "user", "content": text}
    messages: Final = [
        {"role": "tool", "tool_call_id": "call_1", "content": text},
        {"role": "tool", "tool_call_id": "call_2", "content": cached},
        {"role": "tool", "tool_call_id": "call_3", "content": cached, "cache_control": message_marker},
        {"role": "tool", "tool_call_id": "call_4", "content": mixed},
        {"role": "tool", "tool_call_id": "call_5", "content": "Matches: zebra-4417"},
        user,
    ]
    original: Final = json.loads(json.dumps(messages))

    transformed: Final = GithubCopilotConfig().transform_messages(
        cast(list[AllMessageValues], messages), model="github_copilot/gpt-4.1"
    )

    assert transformed == [
        {"role": "tool", "tool_call_id": "call_1", "content": "Matches:\nzebra-4417"},
        {"role": "tool", "tool_call_id": "call_2", "content": "Matches: zebra-4417", "cache_control": block_marker},
        {"role": "tool", "tool_call_id": "call_3", "content": "Matches: zebra-4417", "cache_control": message_marker},
        {"role": "tool", "tool_call_id": "call_4", "content": mixed},
        {"role": "tool", "tool_call_id": "call_5", "content": "Matches: zebra-4417"},
        user,
    ]
    assert messages == original


def test_x_initiator_header_user_request():
    """Test that user-only messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Hello!"},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_x_initiator_header_agent_request_with_assistant():
    """Test that messages with assistant role result in X-Initiator: agent header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "assistant", "content": "I can help you."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "agent"


def test_x_initiator_header_agent_request_with_tool():
    """Test that messages with tool role result in X-Initiator: agent header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "tool", "content": "Tool response.", "tool_call_id": "123"},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "agent"


def test_x_initiator_header_mixed_messages_with_agent_roles():
    """Test that mixed messages with agent roles (assistant/tool) result in X-Initiator: agent header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Previous response."},
        {"role": "user", "content": "Follow up question."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "agent"


def test_x_initiator_header_user_only_messages():
    """Test that user + system only messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Hello"},
        {"role": "user", "content": "Follow up question."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_x_initiator_header_empty_messages():
    """Test that empty messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = []

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_x_initiator_header_system_only_messages():
    """Test that system-only messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_copilot_vision_request_header_with_image():
    """Test that Copilot-Vision-Request header is added when messages contain images"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,abc123"},
                },
            ],
        }
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4-vision-preview",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["Copilot-Vision-Request"] == "true"
    assert headers["X-Initiator"] == "user"


def test_copilot_vision_request_header_text_only():
    """Test that Copilot-Vision-Request header is not added for text-only messages"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "user", "content": "Just a text message"},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert "Copilot-Vision-Request" not in headers
    assert headers["X-Initiator"] == "user"


def test_copilot_vision_request_header_with_type_image_url():
    """Test that Copilot-Vision-Request header is added for content with type: image_url"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze this image"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image.jpg"},
                },
            ],
        }
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4-vision-preview",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["Copilot-Vision-Request"] == "true"
    assert headers["X-Initiator"] == "user"


class TestGithubCopilotTransformResponse:
    """
    Tests for GithubCopilotConfig.transform_response handling of Anthropic-native
    responses from newer Copilot models (e.g. claude-opus-4.7, claude-opus-4.8).

    See: https://github.com/BerriAI/litellm/issues/29391
    """

    def _make_mock_response(self, json_data: dict, status_code: int = 200):
        """Create a mock httpx.Response with the given JSON body."""
        response = httpx.Response(
            status_code=status_code,
            json=json_data,
            headers={"content-type": "application/json"},
        )
        return response

    def _make_logging_obj(self):
        """Create a mock logging object."""
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        return logging_obj

    def test_transform_response_with_standard_choices(self):
        """Standard OpenAI-format response with choices should work normally."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "github_copilot/claude-opus-4.8",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "Hello!"
        assert result.choices[0].finish_reason == "stop"

    def test_transform_response_no_choices_anthropic_native(self):
        """
        Newer Copilot models (opus-4.7, 4.8) may return Anthropic-native format
        without choices. This must not crash with IndexError.
        """
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_01ABC",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.7",
            "content": [{"type": "text", "text": "H"}],
            "stop_reason": "max_tokens",
            "usage": {
                "input_tokens": 14,
                "output_tokens": 1,
                "total_tokens": 15,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.7",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "H"
        assert result.choices[0].finish_reason == "length"

    def test_transform_response_empty_choices(self):
        """Response with choices=[] should not crash."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_01ABC",
            "model": "github_copilot/claude-opus-4.7",
            "choices": [],
            "usage": {
                "input_tokens": 14,
                "output_tokens": 1,
                "total_tokens": 15,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.7",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.choices) >= 1
        assert result.choices[0].finish_reason == "length"

    def test_transform_response_no_choices_no_content(self):
        """
        Response with neither choices nor content (usage-only) should not crash.
        This is the exact case triggered by max_tokens=1 on newer models.
        """
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_01ABC",
            "model": "github_copilot/claude-opus-4.8",
            "usage": {
                "input_tokens": 14,
                "output_tokens": 1,
                "total_tokens": 15,
            },
            "copilot_usage": {
                "token_details": [],
                "total_nano_aiu": 9500000,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.choices) >= 1
        assert result.choices[0].message.content == ""
        assert result.choices[0].finish_reason == "length"

    def test_transform_response_anthropic_native_tool_use(self):
        """tool_use blocks must be converted to OpenAI tool_calls on the message."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_tool",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.8",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_01ABC",
                    "name": "get_weather",
                    "input": {"location": "Boston, MA"},
                }
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "What's the weather?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].finish_reason == "tool_calls"
        assert result.choices[0].message.tool_calls is not None
        assert len(result.choices[0].message.tool_calls) == 1
        assert result.choices[0].message.tool_calls[0]["id"] == "toolu_01ABC"
        assert result.choices[0].message.tool_calls[0]["function"]["name"] == "get_weather"
        assert '"Boston, MA"' in result.choices[0].message.tool_calls[0]["function"]["arguments"]

    def test_transform_response_anthropic_native_multiple_text_blocks(self):
        """All text blocks must be concatenated, not only the first."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_multi_text",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.7",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world!"},
            ],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 5,
                "output_tokens": 3,
                "total_tokens": 8,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.7",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "Hello world!"
        assert result.choices[0].finish_reason == "stop"

    def test_transform_response_anthropic_native_thinking_then_text(self):
        """Thinking blocks are preserved; following text is still extracted."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_thinking",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.8",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Let me reason about this.",
                    "signature": "sig123",
                },
                {"type": "text", "text": "The answer is 42."},
            ],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "What is the answer?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "The answer is 42."
        assert result.choices[0].message.thinking_blocks is not None
        assert len(result.choices[0].message.thinking_blocks) == 1
        assert result.choices[0].finish_reason == "stop"

    def test_transform_response_invalid_json_falls_through_to_super(self):
        """
        When raw_response.json() raises an exception (e.g. non-JSON body),
        transform_response should delegate to super() without crashing.
        """
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        raw_response = httpx.Response(
            status_code=200,
            content=b"not valid json at all",
            headers={"content-type": "text/plain"},
        )
        model_response = ModelResponse()

        with pytest.raises(json.JSONDecodeError):
            config.transform_response(
                model="github_copilot/claude-opus-4.7",
                raw_response=raw_response,
                model_response=model_response,
                logging_obj=self._make_logging_obj(),
                request_data={},
                messages=[{"role": "user", "content": "Hi"}],
                optional_params={},
                litellm_params={},
                encoding=None,
            )


class TestGithubCopilotTransformParsedResponseDict:
    """
    Tests for GithubCopilotConfig.transform_parsed_response_dict, the hook the
    OpenAI SDK handler calls on its parsed response. That handler bypasses
    transform_response, so this is the seam that repairs empty-choices responses
    from newer Copilot Claude models on the live completion path.

    See: https://github.com/BerriAI/litellm/issues/30927
    """

    def test_synthesizes_choices_from_anthropic_content(self):
        config = GithubCopilotConfig()

        parsed = {
            "id": "msg_vrtx_01",
            "model": "claude-opus-4.8",
            "object": "chat.completion",
            "choices": [],
            "content": [{"type": "text", "text": "Hello!"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

        repaired = config.transform_parsed_response_dict(parsed)

        assert len(repaired["choices"]) == 1
        choice = repaired["choices"][0]
        assert choice["message"]["content"] == "Hello!"
        assert choice["finish_reason"] == "stop"
        assert repaired["usage"]["prompt_tokens"] == 10
        assert repaired["usage"]["completion_tokens"] == 5
        assert repaired["usage"]["total_tokens"] == 15

    def test_passthrough_when_choices_present(self):
        config = GithubCopilotConfig()

        parsed = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        }

        assert config.transform_parsed_response_dict(parsed) is parsed


@patch("litellm.llms.openai.openai.OpenAIChatCompletion._get_openai_client")
@patch("litellm.llms.openai.openai.OpenAIChatCompletion.make_sync_openai_chat_completion_request")
def test_openai_handler_repairs_github_copilot_empty_choices(mock_request, mock_get_client):
    """
    The OpenAI SDK handler calls convert_to_model_response_object directly on the
    SDK's parsed output, bypassing transform_response. convert raises APIError on
    empty choices, so the handler must route github_copilot responses through
    transform_parsed_response_dict first. Removing that wiring (or resolving a
    config without the override) fails this test with APIError.

    See: https://github.com/BerriAI/litellm/issues/30927
    """
    from litellm.llms.openai.openai import OpenAIChatCompletion

    mock_get_client.return_value = MagicMock()

    class _FakeSDKResponse:
        def model_dump(self):
            return {
                "id": "msg_vrtx_01",
                "model": "claude-opus-4.8",
                "object": "chat.completion",
                "choices": [],
                "content": [{"type": "text", "text": "Hi there"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 3},
            }

    mock_request.return_value = ({}, _FakeSDKResponse())

    result = OpenAIChatCompletion().completion(
        model="claude-opus-4.8",
        messages=[{"role": "user", "content": "Hi"}],
        model_response=ModelResponse(),
        timeout=60.0,
        optional_params={},
        litellm_params={},
        logging_obj=MagicMock(),
        custom_llm_provider="github_copilot",
        client=MagicMock(),
        api_key="gh.test-key-123456789",
        acompletion=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "Hi there"
    assert result.choices[0].finish_reason == "stop"
    mock_request.assert_called_once()


def test_validate_environment_uses_per_user_session_and_skips_authenticator():
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    config = GithubCopilotConfig()
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.side_effect = AssertionError("shared authenticator must not run")

    session = GithubCopilotUserSession(token="user-copilot-token", api_base="https://api.githubcopilot.com")
    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4o",
        messages=[],
        optional_params={},
        litellm_params={"github_copilot_user_session": session},
    )
    assert headers["Authorization"] == "Bearer user-copilot-token"
    config.authenticator.get_api_key.assert_not_called()


def test_transform_response_carries_upstream_usage():
    """Usage from the upstream Copilot payload must survive so TPM limits and spend work."""
    config = GithubCopilotConfig()
    raw_response = httpx.Response(
        200,
        json={
            "id": "chatcmpl-u",
            "object": "chat.completion",
            "created": 1,
            "model": "github_copilot/gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        },
    )
    result = config.transform_response(
        model="github_copilot/gpt-4o",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(model_call_details={}),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 7
    assert result.usage.total_tokens == 18


@pytest.mark.parametrize(
    ("usage", "expected_read", "expected_audio"),
    (
        ({"prompt_tokens": 110, "completion_tokens": 5, "total_tokens": 115}, 80, None),
        (
            {
                "prompt_tokens": 110,
                "completion_tokens": 5,
                "total_tokens": 115,
                "prompt_tokens_details": {"cached_tokens": 70, "audio_tokens": 3},
            },
            70,
            3,
        ),
    ),
    ids=("missing-standard-cache-usage", "keep-standard-cache-usage"),
)
def test_chat_carries_copilot_cache_counts_without_adding_to_prompt_tokens(
    usage: Mapping[str, object], expected_read: int, expected_audio: int | None
) -> None:
    config = GithubCopilotConfig()
    raw_response = httpx.Response(
        200,
        json={
            "id": "chatcmpl-cache",
            "object": "chat.completion",
            "created": 1,
            "model": "claude-sonnet-5.5",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": usage,
            "copilot_usage": {
                "token_details": [
                    {"token_type": "input", "token_count": 10},
                    {"token_type": "cache_read", "token_count": 80},
                    {"token_type": "cache_write", "token_count": 20},
                ]
            },
        },
    )
    model: Final = "github_copilot/claude-sonnet-5.5"
    result = config.transform_response(
        model=model,
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(model_call_details={}),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )
    actual: Final[object] = getattr(result, "usage", None)
    assert isinstance(actual, litellm.Usage)
    assert actual.prompt_tokens == 110
    assert (getattr(actual, "cache_read_input_tokens", None), getattr(actual, "cache_creation_input_tokens", None)) == (
        expected_read,
        20,
    )
    assert actual.prompt_tokens_details is not None
    assert actual.prompt_tokens_details.cached_tokens == expected_read
    assert actual.prompt_tokens_details.audio_tokens == expected_audio
    input_cost, output_cost = litellm.cost_per_token(
        model=model,
        prompt_tokens=actual.prompt_tokens,
        completion_tokens=actual.completion_tokens,
        usage_object=actual,
        custom_cost_per_token={
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "cache_read_input_token_cost": 0.0001,
            "cache_creation_input_token_cost": 0.003,
        },
    )
    assert math.isclose(
        input_cost + output_cost,
        (110 - expected_read - 20) * 0.001 + expected_read * 0.0001 + 20 * 0.003 + 5 * 0.002,
    )


_CLIENT_HEADER_SETTINGS: Final = (
    ("GITHUB_COPILOT_INTEGRATION_ID", "copilot-integration-id"),
    ("GITHUB_COPILOT_EDITOR_VERSION", "editor-version"),
    ("GITHUB_COPILOT_EDITOR_PLUGIN_VERSION", "editor-plugin-version"),
    ("GITHUB_COPILOT_OPENAI_INTENT", "openai-intent"),
    ("GITHUB_COPILOT_API_VERSION", "x-github-api-version"),
    ("GITHUB_COPILOT_USER_AGENT_LIBRARY_VERSION", "x-vscode-user-agent-library-version"),
)


def _shared_login_chat_request_headers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    deployment_headers: dict[str, str] | None = None,
) -> httpx.Headers:
    _ = _config_signed_in_through(monkeypatch, tmp_path, None)
    monkeypatch.setenv("GITHUB_COPILOT_API_BASE", "https://copilot.test")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post(url__startswith="https://copilot.test").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    _ = litellm.completion(
        model="github_copilot/gpt-4.1", messages=[{"role": "user", "content": "hi"}], headers=deployment_headers
    )
    return upstream.calls.last.request.headers


@pytest.mark.parametrize(
    ("environment_variable", "header"),
    (
        *(setting for setting in _CLIENT_HEADER_SETTINGS if setting[0] != "GITHUB_COPILOT_API_VERSION"),
        ("GITHUB_COPILOT_USER_AGENT", "user-agent"),
    ),
)
def test_chat_sends_the_client_header_the_operator_configured_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    environment_variable: str,
    header: str,
) -> None:
    monkeypatch.setenv(environment_variable, "configured-client/2.0")

    sent: Final = _shared_login_chat_request_headers(monkeypatch, tmp_path, respx_mock)

    assert sent.get_list(header) == ["configured-client/2.0"], sent


@pytest.mark.parametrize(("environment_variable", "header"), _CLIENT_HEADER_SETTINGS)
def test_chat_leaves_out_a_client_header_the_operator_set_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    environment_variable: str,
    header: str,
) -> None:
    monkeypatch.setenv(environment_variable, "")

    sent: Final = _shared_login_chat_request_headers(monkeypatch, tmp_path, respx_mock)

    assert header not in sent, sent


@pytest.mark.parametrize(
    ("deployment_headers", "user_agent"),
    ((None, "configured-client/2.0"), ({"User-Agent": "deploy-client/3.0"}, "deploy-client/3.0")),
)
def test_base_http_handler_chat_sends_user_agent_and_content_type_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    deployment_headers: dict[str, str] | None,
    user_agent: str,
) -> None:
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "true")
    monkeypatch.setenv("GITHUB_COPILOT_USER_AGENT", "configured-client/2.0")

    sent: Final = _shared_login_chat_request_headers(monkeypatch, tmp_path, respx_mock, deployment_headers)

    assert (sent.get_list("user-agent"), sent.get_list("content-type")) == ([user_agent], ["application/json"]), sent


@pytest.mark.parametrize(
    ("header", "value"),
    (("accept", "application/json"), ("content-type", "application/json"), ("user-agent", "deploy-client/3.0")),
)
def test_chat_sends_a_lowercase_deployment_header_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, respx_mock: respx.MockRouter, header: str, value: str
) -> None:
    sent: Final = _shared_login_chat_request_headers(monkeypatch, tmp_path, respx_mock, {header: value})

    assert sent.get_list(header) == [value], sent


@pytest.mark.parametrize(("configured", "sent_values"), (("2026-06-01\n", ["2026-06-01"]), (" \t", [])))
def test_chat_ignores_whitespace_around_a_configured_client_header(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    configured: str,
    sent_values: list[str],
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_API_VERSION", configured)

    sent: Final = _shared_login_chat_request_headers(monkeypatch, tmp_path, respx_mock)

    assert sent.get_list("x-github-api-version") == sent_values, sent


@pytest.mark.parametrize("configured", ("2022-11-28", "2025-03-31", "2025-4-1", "banana"))
def test_chat_sends_the_default_api_version_when_the_configured_one_is_older_or_not_a_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, respx_mock: respx.MockRouter, configured: str
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_API_VERSION", configured)

    sent: Final = _shared_login_chat_request_headers(monkeypatch, tmp_path, respx_mock)

    assert sent.get_list("x-github-api-version") == [API_VERSION], sent


@pytest.mark.parametrize(
    ("environment_variable", "header", "default"),
    (
        ("GITHUB_COPILOT_INTEGRATION_ID", "copilot-integration-id", VSCODE_CHAT_INTEGRATION_ID),
        ("GITHUB_COPILOT_EDITOR_VERSION", "editor-version", "vscode/1.95.0"),
        ("GITHUB_COPILOT_EDITOR_PLUGIN_VERSION", "editor-plugin-version", EDITOR_PLUGIN_VERSION),
        ("GITHUB_COPILOT_USER_AGENT", "user-agent", USER_AGENT),
        ("GITHUB_COPILOT_OPENAI_INTENT", "openai-intent", "conversation-panel"),
        ("GITHUB_COPILOT_API_VERSION", "x-github-api-version", API_VERSION),
        ("GITHUB_COPILOT_USER_AGENT_LIBRARY_VERSION", "x-vscode-user-agent-library-version", "electron-fetch"),
    ),
)
@pytest.mark.parametrize("configured", ("vscod\u00e9/1.95", "2026-06-01\r\nx-injected: 1", "tab\tseparated"))
def test_chat_sends_the_default_client_header_when_the_configured_one_cannot_go_in_a_header(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    respx_mock: respx.MockRouter,
    environment_variable: str,
    header: str,
    default: str,
    configured: str,
) -> None:
    monkeypatch.setenv(environment_variable, configured)

    sent: Final = _shared_login_chat_request_headers(monkeypatch, tmp_path, respx_mock)

    assert (sent.get_list(header), "x-injected" in sent) == ([default], False), sent


def _config_signed_in_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client_id: str | None
) -> GithubCopilotConfig:
    (tmp_path / "access-token").write_text("ghu_test-token")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    if client_id is None:
        monkeypatch.delenv("GITHUB_COPILOT_CLIENT_ID", raising=False)
    else:
        monkeypatch.setenv("GITHUB_COPILOT_CLIENT_ID", client_id)
    return GithubCopilotConfig()


@pytest.mark.parametrize(
    ("client_id", "integration_id"),
    [
        (None, "vscode-chat"),
        ("Iv1.b507a08c87ecfe98", "vscode-chat"),
        ("Iv23liCustomApp", "copilot-developer-cli"),
    ],
    ids=["default_app", "default_app_set_explicitly", "custom_github_app"],
)
def test_shared_login_tells_copilot_the_integration_its_github_app_is_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client_id: str | None, integration_id: str
) -> None:
    config: Final = _config_signed_in_through(monkeypatch, tmp_path, client_id)

    headers: Final = config.validate_environment(
        headers={},
        model="github_copilot/claude-opus-4.5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
    )

    assert headers["copilot-integration-id"] == integration_id, headers


def test_caller_integration_id_header_still_wins_for_a_custom_github_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config: Final = _config_signed_in_through(monkeypatch, tmp_path, "Iv23liCustomApp")

    headers: Final = config.validate_environment(
        headers={"copilot-integration-id": "vscode-chat"},
        model="github_copilot/gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
    )

    assert headers["copilot-integration-id"] == "vscode-chat", headers


def test_github_copilot_gets_replayed_thinking_blocks_without_text_offset() -> None:
    sent: Final = GithubCopilotConfig()._transform_messages([dict(message) for message in MESSAGES], "claude-opus-5")

    assert sent[1] == {**TURN, "thinking_blocks": [FIRST, SECOND]}


@pytest.mark.parametrize(
    ("model", "expect_thinking"),
    [
        ("gemini-4-neon", False),
        ("grok-4.7", False),
        ("claude-opus-4.6", True),
    ],
)
def test_github_copilot_reasoning_models_support_and_map_reasoning_effort(model: str, expect_thinking: bool) -> None:
    config: Final = GithubCopilotConfig()
    supported: Final = config.get_supported_openai_params(model=model)
    assert "reasoning_effort" in supported
    assert ("thinking" in supported) is expect_thinking

    optional_params: Final = litellm.get_optional_params(
        model=model,
        custom_llm_provider="github_copilot",
        reasoning_effort="high",
        drop_params=True,
    )
    assert optional_params["reasoning_effort"] == "high"

    if expect_thinking:
        thinking_param: Final[AnthropicThinkingParam] = {"type": "enabled", "budget_tokens": 1024}
        thinking_optional_params: Final = litellm.get_optional_params(
            model=model,
            custom_llm_provider="github_copilot",
            thinking=thinking_param,
            drop_params=True,
        )
        assert thinking_optional_params["thinking"] == thinking_param


def test_github_copilot_non_reasoning_model_does_not_support_reasoning_effort() -> None:
    supported: Final = GithubCopilotConfig().get_supported_openai_params(model="gpt-4o")
    assert "reasoning_effort" not in supported
    assert "thinking" not in supported

    dropped: Final = litellm.get_optional_params(
        model="gpt-4o",
        custom_llm_provider="github_copilot",
        reasoning_effort="high",
        drop_params=True,
    )
    assert "reasoning_effort" not in dropped

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.get_optional_params(
            model="gpt-4o",
            custom_llm_provider="github_copilot",
            reasoning_effort="high",
            drop_params=False,
        )


def test_github_copilot_does_not_readd_reasoning_effort_dropped_by_openai_config() -> None:
    optional_params: Final = litellm.get_optional_params(
        model="gpt-5.4",
        custom_llm_provider="github_copilot",
        reasoning_effort="minimal",
        drop_params=True,
    )
    assert "reasoning_effort" not in optional_params
