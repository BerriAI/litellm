import copy
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Final, List, cast
from unittest.mock import MagicMock, patch
from urllib.parse import urlparse

import httpx
import pytest
import respx
from openai import AsyncOpenAI

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.prompt_templates.common_utils import TOOL_RESULT_IMAGE_BOUNDARY
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.mistral.chat.transformation import (
    MistralChatResponseIterator,
    MistralConfig,
)
from litellm.llms.vertex_ai.vertex_ai_partner_models.mistral.transformation import VertexAIMistralConfig
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam
from litellm.types.utils import ModelResponse
from litellm.utils import supports_reasoning


@pytest.mark.asyncio
async def test_mistral_chat_transformation():
    mistral_config = MistralConfig()
    result = mistral_config.transform_messages(
        **{
            "messages": [
                {
                    "content": [
                        {"type": "text", "text": "Here is a representation of text"},
                        {
                            "type": "image_url",
                            "image_url": "https://images.pexels.com/photos/13268478/pexels-photo-13268478.jpeg",
                        },
                    ],
                    "role": "user",
                }
            ],
            "model": "mistral-medium-latest",
            "is_async": True,
        }
    )


@pytest.fixture
def fixed_reasoning_capabilities(local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    declarations: Final = (
        ("mistral-medium-latest", ("none", "high")),
        ("mistral-small-latest", ("none", "high")),
        ("mistral-vibe-cli-latest", ("none", "high")),
        ("magistral-small-latest", ("none", "high")),
        ("magistral-medium-latest", ("none", "high")),
        ("zai-glm-5", ("none", "low", "high", "max")),
        ("zai-glm-5-2", ("none", "low", "medium", "high", "xhigh", "max")),
    )
    for model, levels in declarations:
        monkeypatch.setitem(
            litellm.model_cost,
            f"mistral/{model}",
            {
                "litellm_provider": "mistral",
                "mode": "chat",
                "supports_reasoning": True,
                "reasoning_effort_levels": levels,
            },
        )
    for model in ("codestral-latest", "mistral-large-latest"):
        monkeypatch.setitem(
            litellm.model_cost,
            f"mistral/{model}",
            {"litellm_provider": "mistral", "mode": "chat", "supports_reasoning": False},
        )


@pytest.mark.usefixtures("fixed_reasoning_capabilities")
class TestMistralReasoningSupport:
    """Test suite for Mistral Magistral reasoning functionality."""

    def test_get_supported_openai_params_magistral_model(self):
        """Test that magistral models support reasoning parameters."""
        mistral_config = MistralConfig()

        # Test magistral model supports reasoning parameters
        supported_params = mistral_config.get_supported_openai_params("mistral/magistral-medium-2506")
        assert "reasoning_effort" in supported_params
        assert "thinking" in supported_params

        supported_params_reasoning = mistral_config.get_supported_openai_params("mistral/mistral-medium-latest")
        assert "reasoning_effort" in supported_params_reasoning
        assert "thinking" not in supported_params_reasoning

        supported_params_normal = mistral_config.get_supported_openai_params("mistral/mistral-large-latest")
        assert "reasoning_effort" not in supported_params_normal
        assert "thinking" not in supported_params_normal

    @pytest.mark.parametrize(
        ("model", "requested", "sent"),
        [
            ("mistral-medium-latest", "high", "high"),
            ("mistral-medium-latest", "none", "none"),
            ("mistral-medium-latest", "low", "high"),
            ("mistral-medium-latest", "medium", "high"),
            ("mistral-medium-latest", "xhigh", "high"),
            ("mistral-small-latest", "medium", "high"),
            ("mistral-vibe-cli-latest", "medium", "high"),
            ("magistral-small-latest", "high", "high"),
            ("magistral-small-latest", "none", "none"),
            ("magistral-small-latest", "low", "high"),
            ("magistral-small-latest", "medium", "high"),
            ("magistral-medium-latest", "minimal", "high"),
            ("magistral-medium-latest", "none", "none"),
            ("zai-glm-5", "none", "none"),
            ("zai-glm-5", "minimal", "low"),
            ("zai-glm-5", "medium", "high"),
            ("zai-glm-5", "xhigh", "max"),
            ("zai-glm-5-2", "medium", "medium"),
            ("zai-glm-5-2", "xhigh", "xhigh"),
            ("zai-glm-5-2", "max", "max"),
            ("zai-glm-5-2", "minimal", "low"),
        ],
    )
    def test_reasoning_effort_is_sent_as_a_level_the_model_accepts(
        self, local_model_cost_map: None, model: str, requested: str, sent: str
    ) -> None:
        import litellm

        optional_params: Final = litellm.get_optional_params(
            model=model,
            custom_llm_provider="mistral",
            reasoning_effort=requested,
        )
        assert optional_params["reasoning_effort"] == sent

    @pytest.mark.parametrize(
        ("requested", "drop_params", "sent"),
        [
            ({"effort": "medium"}, False, {"reasoning_effort": "high"}),
            ({"effort": "high", "summary": "auto"}, True, {"reasoning_effort": "high"}),
            ({"summary": "auto"}, True, {}),
        ],
    )
    def test_reasoning_effort_object_is_sent_as_its_level(
        self, local_model_cost_map: None, requested: object, drop_params: bool, sent: Mapping[str, str]
    ) -> None:
        import litellm

        optional_params: Final = litellm.get_optional_params(
            model="mistral-small-latest",
            custom_llm_provider="mistral",
            reasoning_effort=requested,
            drop_params=drop_params,
        )
        assert {key: optional_params[key] for key in ("reasoning_effort",) if key in optional_params} == sent

    @pytest.mark.parametrize("requested", [{"effort": "high", "summary": "auto"}, {"summary": "auto"}])
    def test_reasoning_effort_object_mistral_cannot_take_is_rejected(
        self, local_model_cost_map: None, requested: object
    ) -> None:
        import litellm

        with pytest.raises(litellm.UnsupportedParamsError, match=r"\['reasoning_effort'\]"):
            litellm.get_optional_params(
                model="devstral-latest",
                custom_llm_provider="mistral",
                reasoning_effort=requested,
            )

    def test_reasoning_effort_is_forwarded_verbatim_when_the_map_declares_no_levels(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm

        monkeypatch.setitem(
            litellm.model_cost,
            "mistral/undeclared-reasoner",
            {"litellm_provider": "mistral", "mode": "chat", "supports_reasoning": True},
        )
        optional_params: Final = litellm.get_optional_params(
            model="undeclared-reasoner",
            custom_llm_provider="mistral",
            reasoning_effort="medium",
        )
        assert optional_params["reasoning_effort"] == "medium"

    def test_reasoning_effort_stays_unsupported_for_non_reasoning_models(self) -> None:
        import litellm

        with pytest.raises(litellm.UnsupportedParamsError):
            litellm.get_optional_params(
                model="codestral-latest",
                custom_llm_provider="mistral",
                reasoning_effort="high",
            )

        dropped: Final = litellm.get_optional_params(
            model="codestral-latest",
            custom_llm_provider="mistral",
            reasoning_effort="high",
            drop_params=True,
        )
        assert "reasoning_effort" not in dropped

    def test_client_metadata_stripped_from_request(self):
        mistral_config = MistralConfig()

        request = mistral_config.transform_request(
            model="mistral-medium-latest",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"client_metadata": {"originator": "codex_cli_rs"}, "temperature": 0.2},
            litellm_params={},
            headers={},
        )

        assert "client_metadata" not in request
        assert request["temperature"] == 0.2

    @pytest.mark.parametrize(
        ("thinking", "sent"),
        [
            ({"type": "enabled", "budget_tokens": 1024}, "high"),
            ({"type": "enabled", "budget_tokens": 100}, "high"),
            ({"type": "disabled"}, "none"),
            ({"type": "adaptive"}, "high"),
            ({"type": "adaptive", "display": "summarized"}, "high"),
        ],
    )
    def test_magistral_sends_thinking_as_a_reasoning_effort_the_model_accepts(
        self, local_model_cost_map: None, thinking: object, sent: str
    ) -> None:
        import litellm

        optional_params: Final = litellm.get_optional_params(
            model="magistral-small-latest",
            custom_llm_provider="mistral",
            thinking=thinking,
        )
        assert optional_params["reasoning_effort"] == sent
        assert "thinking" not in optional_params

    @pytest.mark.parametrize("thinking_first", (False, True))
    @pytest.mark.parametrize(
        ("requested", "thinking", "sent"),
        (
            ("HIGH", {"type": "disabled"}, "none"),
            (5, {"type": "disabled"}, "none"),
            ({"effort": None}, {"type": "disabled"}, "none"),
            ("HIGH", {"type": "enabled", "budget_tokens": 1024}, "high"),
            ("HIGH", {"type": "adaptive"}, "high"),
            ("high", {"type": "disabled"}, "high"),
            ({"effort": "high", "summary": "auto"}, {"type": "disabled"}, "high"),
            ("default", {"type": "disabled"}, None),
            ({"effort": "default", "summary": "auto"}, {"type": "disabled"}, None),
        ),
    )
    def test_magistral_uses_thinking_only_when_effort_was_dropped(
        self,
        local_model_cost_map: None,
        requested: object,
        thinking: Mapping[str, object],
        sent: str | None,
        thinking_first: bool,
    ) -> None:
        params: Final = (
            {"thinking": thinking, "reasoning_effort": requested}
            if thinking_first
            else {"reasoning_effort": requested, "thinking": thinking}
        )
        result: Final = MistralConfig().map_openai_params(
            non_default_params=params,
            optional_params={},
            model="magistral-small-latest",
            drop_params=True,
        )
        expected: Final = {} if sent is None else {"reasoning_effort": sent}
        assert result == expected

    def test_magistral_prefers_reasoning_effort_over_thinking(self, local_model_cost_map: None) -> None:
        import litellm

        optional_params: Final = litellm.get_optional_params(
            model="magistral-small-latest",
            custom_llm_provider="mistral",
            reasoning_effort="none",
            thinking={"type": "enabled", "budget_tokens": 4096},
        )
        assert optional_params["reasoning_effort"] == "none"

    def test_magistral_thinking_without_a_type_sends_no_reasoning_effort(self, local_model_cost_map: None) -> None:
        import litellm

        optional_params: Final = litellm.get_optional_params(
            model="magistral-small-latest",
            custom_llm_provider="mistral",
            thinking={"budget_tokens": 4096},
        )
        assert "reasoning_effort" not in optional_params
        assert "thinking" not in optional_params

    @pytest.mark.parametrize(
        "reasoning", [{"reasoning_effort": "medium"}, {"thinking": {"type": "enabled", "budget_tokens": 1024}}]
    )
    def test_magistral_request_carries_reasoning_effort_and_the_callers_messages_only(
        self, local_model_cost_map: None, reasoning: Mapping[str, object]
    ) -> None:
        import litellm

        messages: Final[list[AllMessageValues]] = [{"role": "user", "content": "What is 17*23?"}]
        optional_params: Final = litellm.get_optional_params(
            model="magistral-small-latest", custom_llm_provider="mistral", **reasoning
        )

        request: Final = MistralConfig().transform_request(
            model="magistral-small-latest",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert request["reasoning_effort"] == "high"
        assert request["messages"] == [{"role": "user", "content": "What is 17*23?"}]

    def test_case_insensitive_magistral_detection(self):
        """Test that magistral model detection is case-insensitive."""
        mistral_config = MistralConfig()

        # Test various case combinations
        models_to_test = [
            "mistral/Magistral-medium-2506",
            "mistral/MAGISTRAL-MEDIUM-2506",
            "mistral/magistral-SMALL-2506",
            "MaGiStRaL-medium-2506",
        ]

        for model in models_to_test:
            supported_params = mistral_config.get_supported_openai_params(model)
            assert "reasoning_effort" in supported_params, f"Failed for model: {model}"


def test_mistral_streaming_chunk_preserves_thinking_blocks():
    """Ensure streaming chunks keep magistral reasoning content."""
    iterator = MistralChatResponseIterator(streaming_response=iter([]), sync_stream=True, json_mode=False)

    streamed_chunk = {
        "id": "chunk-1",
        "object": "chat.completion.chunk",
        "created": 123456,
        "model": "magistral-medium-2509",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": [{"type": "text", "text": "Working it out."}],
                        },
                        {"type": "text", "text": " Hello"},
                    ],
                },
                "finish_reason": None,
            }
        ],
    }

    parsed_chunk = iterator.chunk_parser(streamed_chunk)

    delta = parsed_chunk.choices[0].delta
    assert delta.thinking_blocks is not None
    assert delta.thinking_blocks[0]["thinking"] == "Working it out."
    assert delta.thinking_blocks[0]["signature"] == "mistral"
    assert delta.reasoning_content == "Working it out."
    assert delta.content == " Hello"


class TestMistralNameHandling:
    """Test suite for Mistral name handling in messages."""

    def test_handle_name_in_message_tool_role_empty_name_removes_name(self):
        """Test that empty name is removed for tool messages."""
        # Test with empty string
        tool_message = {"role": "tool", "content": "Function result", "name": ""}
        result = MistralConfig._handle_name_in_message(tool_message)
        assert "name" not in result
        assert result["role"] == "tool"
        assert result["content"] == "Function result"

    def test_handle_name_in_message_tool_role_valid_name_keeps_name(self):
        """Test that valid name is kept for tool messages."""
        # Test with normal function name
        tool_message = {
            "role": "tool",
            "content": "Function result",
            "name": "get_weather",
        }
        result = MistralConfig._handle_name_in_message(tool_message)
        assert "name" in result
        assert result["name"] == "get_weather"
        assert result["role"] == "tool"
        assert result["content"] == "Function result"

    def test_handle_name_in_message_no_name_field(self):
        """Test that messages without name field are unchanged."""
        # Test with user role
        user_message = {"role": "user", "content": "Hello"}
        result = MistralConfig._handle_name_in_message(user_message)
        assert "name" not in result
        assert result["role"] == "user"
        assert result["content"] == "Hello"


class TestMistralParallelToolCalls:
    """Test suite for Mistral parallel tool calls functionality."""

    def test_get_supported_openai_params_includes_parallel_tool_calls(self):
        """Test that parallel_tool_calls is in supported parameters."""
        mistral_config = MistralConfig()
        supported_params = mistral_config.get_supported_openai_params("mistral/mistral-large-latest")
        assert "parallel_tool_calls" in supported_params

    def test_transform_request_preserves_parallel_tool_calls(self):
        """Test that transform_request preserves parallel_tool_calls parameter."""
        mistral_config = MistralConfig()

        messages = [{"role": "user", "content": "What's the weather like?"}]
        optional_params = {"parallel_tool_calls": True}

        result = mistral_config.transform_request(
            model="mistral/mistral-large-latest",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert result.get("parallel_tool_calls") is True
        assert len(result["messages"]) == 1
        assert result["messages"][0]["role"] == "user"


class TestMistralThinkingContentHandling:
    """Test suite for Mistral thinking content response handling functionality."""

    def test_transform_response_with_thinking_content(self):
        """Test that Mistral responses with thinking content are correctly transformed."""
        import json
        from unittest.mock import Mock

        import litellm

        # Raw response from Mistral with thinking content
        raw_response_data = {
            "id": "12a18e1439f24f95b9812a016e0af235",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "logprobs": None,
                    "message": {
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [
                                    {
                                        "type": "text",
                                        "text": "Well, the capital of France is a well-known fact. It's Paris. But just to be sure, I recall that Paris is indeed the capital city of France. I don't need to look it up because it's a common knowledge fact. But if I were unsure, I would double-check using a reliable source or a knowledge base. Since I'm confident about this, I can provide the answer directly.",
                                    }
                                ],
                            },
                            {"type": "text", "text": "The capital of France is Paris."},
                        ],
                        "refusal": None,
                        "role": "assistant",
                        "annotations": None,
                        "audio": None,
                        "function_call": None,
                        "tool_calls": None,
                    },
                }
            ],
            "created": 1754654178,
            "model": "magistral-medium-2507",
            "object": "chat.completion",
            "service_tier": None,
            "system_fingerprint": None,
            "usage": {
                "completion_tokens": 93,
                "prompt_tokens": 11,
                "total_tokens": 104,
                "completion_tokens_details": None,
                "prompt_tokens_details": None,
            },
        }

        # Mock httpx response
        mock_response = Mock()
        mock_response.json.return_value = raw_response_data
        mock_response.headers = {}
        mock_response.text = json.dumps(raw_response_data)

        # Mock logging object with proper attributes
        mock_logging_obj = Mock()
        mock_logging_obj.model_call_details = {}

        # Test the transformation
        mistral_config = MistralConfig()
        model_response = litellm.ModelResponse()

        # Test transform_response method
        final_response = mistral_config.transform_response(
            model="mistral/magistral-medium-2507",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging_obj,
            request_data={},
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        # Verify the response structure
        assert final_response is not None
        assert len(final_response.choices) == 1
        choice = final_response.choices[0]

        # Verify message content
        message = choice.message
        assert message.role == "assistant"

        # The content should be processed - either as text or as thinking blocks
        # Content could be the text part or the full content list
        content_str = str(message.content) if message.content else ""

        # Verify the actual text content is preserved somewhere
        assert "The capital of France is Paris." in content_str or (
            hasattr(message, "thinking_blocks") and message.thinking_blocks
        )

        # Verify usage information
        assert final_response.usage.completion_tokens == 93
        assert final_response.usage.prompt_tokens == 11
        assert final_response.usage.total_tokens == 104

        # Verify model and metadata
        assert final_response.id == "12a18e1439f24f95b9812a016e0af235"
        assert final_response.created == 1754654178


class TestMistralEmptyContentHandling:
    """Test suite for Mistral empty content response handling functionality."""

    def test_handle_empty_content_response_converts_empty_string_to_none(self):
        """Test that empty string content is converted to None."""
        response_data = {
            "choices": [
                {
                    "message": {"content": "", "role": "assistant"},
                    "finish_reason": "stop",
                }
            ]
        }

        result = MistralConfig._handle_empty_content_response(response_data)

        assert result["choices"][0]["message"]["content"] is None

    def test_handle_empty_content_response_preserves_actual_content(self):
        """Test that actual content is preserved unchanged."""
        response_data = {
            "choices": [
                {
                    "message": {
                        "content": "Hello, how can I help you?",
                        "role": "assistant",
                    },
                    "finish_reason": "stop",
                }
            ]
        }

        result = MistralConfig._handle_empty_content_response(response_data)

        assert result["choices"][0]["message"]["content"] == "Hello, how can I help you?"

    def test_handle_empty_content_response_handles_multiple_choices(self):
        """Test that only the first choice is processed for empty content."""
        response_data = {
            "choices": [
                {
                    "message": {"content": "", "role": "assistant"},
                    "finish_reason": "stop",
                },
                {
                    "message": {"content": "", "role": "assistant"},
                    "finish_reason": "stop",
                },
            ]
        }

        result = MistralConfig._handle_empty_content_response(response_data)

        # Only first choice should be converted to None
        assert result["choices"][0]["message"]["content"] is None
        # Second choice should remain as empty string
        assert result["choices"][1]["message"]["content"] is None

    def test_is_empty_assistant_message(self):
        """Test that is_empty_assistant_message returns True for empty assistant message."""
        message = {"role": "assistant", "content": ""}
        assert MistralConfig._is_empty_assistant_message(message) is True

    def test_is_empty_assistant_message_with_content(self):
        """Test that is_empty_assistant_message returns False for assistant message with content."""
        message = {"role": "assistant", "content": "Hello"}
        assert MistralConfig._is_empty_assistant_message(message) is False


@pytest.mark.parametrize("body", [[], "ok"])
def test_transform_response_rejects_a_body_that_is_not_a_json_object(body: object) -> None:
    logging_obj: Final = MagicMock()
    logging_obj.model_call_details = {}

    with pytest.raises(AttributeError, match=f"^'{type(body).__name__}' object has no attribute 'get'$"):
        MistralConfig().transform_response(
            model="mistral/mistral-large-latest",
            raw_response=httpx.Response(200, json=body),
            model_response=ModelResponse(),
            logging_obj=logging_obj,
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )


class TestMistralFileHandling:
    """Test suite for Mistral file handling functionality."""

    def test_handle_file_message_with_file_id(self):
        """Test that file messages with file_id are handled correctly."""
        mistral_config = MistralConfig()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please review this file."},
                    {"type": "file", "file": {"file_id": "file-12345"}},
                ],
            }
        ]
        casted_message = cast(list[AllMessageValues], messages)
        result = mistral_config._handle_message_with_file(casted_message)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        # Check that content is transformed correctly
        assert isinstance(result[0]["content"], list)
        assert len(result[0]["content"]) == 2
        # Check that file type is preserved
        assert result[0]["content"][1]["type"] == "file"
        # Check that file_id is modified to match Mistral's expected format
        assert result[0]["content"][1]["file_id"] == "file-12345"  # type: ignore

    def test_handle_file_message_without_file_id(self):
        """Test that file messages without file_id are ignored."""
        mistral_config = MistralConfig()
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Please review this file."}],
            }
        ]
        casted_message = cast(list[AllMessageValues], messages)
        result = mistral_config._handle_message_with_file(casted_message)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert isinstance(result[0]["content"], list)
        assert len(result[0]["content"]) == 1  # Only text part remains

    def test_handle_message_with_file_multiple_files(self):
        """Test that multiple file messages are handled correctly."""
        mistral_config = MistralConfig()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please review these files."},
                    {"type": "file", "file": {"file_id": "file-12345"}},
                    {"type": "file", "file": {"file_id": "file-67890"}},
                ],
            }
        ]
        casted_message = cast(list[AllMessageValues], messages)
        result = mistral_config._handle_message_with_file(casted_message)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        # Check that content is transformed correctly
        assert isinstance(result[0]["content"], list)
        assert len(result[0]["content"]) == 3  # Text + 2 files
        # Check that file types are preserved
        assert result[0]["content"][1]["type"] == "file"
        assert result[0]["content"][2]["type"] == "file"
        # Check that file_ids are modified to match Mistral's expected format
        assert result[0]["content"][1]["file_id"] == "file-12345"  # type: ignore
        assert result[0]["content"][2]["file_id"] == "file-67890"  # type: ignore


class TestMistralStripsOutputOnlyFields:
    """Mistral rejects unknown input fields with a 422 ``extra_forbidden``.

    LiteLLM attaches ``reasoning_content`` / ``thinking_blocks`` to assistant
    responses, so replaying an assistant turn verbatim must not forward them.
    Regression for https://github.com/BerriAI/litellm/issues/30835.
    """

    def test_assistant_reasoning_content_is_sent_as_a_thinking_chunk(self):
        messages = cast(
            List[AllMessageValues],
            [
                {"role": "user", "content": "Question?"},
                {
                    "role": "assistant",
                    "content": "Follow-up",
                    "reasoning_content": "Some internal reasoning text.",
                    "thinking_blocks": [{"type": "thinking", "thinking": "step", "signature": "mistral"}],
                },
            ],
        )

        result = cast(
            List[AllMessageValues],
            MistralConfig().transform_messages(messages=messages, model="mistral-medium-3-5"),
        )

        assert result[-1] == {
            "role": "assistant",
            "content": [_think_chunk("Some internal reasoning text."), {"type": "text", "text": "Follow-up"}],
        }

    def test_tool_search_reply_drops_litellm_response_fields(self):
        tool_search_reply = {
            "role": "assistant",
            "content": "",
            "reasoning_items": [{"type": "reasoning", "id": "rs_1", "summary": []}],
            "provider_specific_fields": {"tool_search_items": [{"type": "tool_search_call", "id": "ts_1"}]},
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    "provider_specific_fields": {"namespace": "weather"},
                }
            ],
        }
        messages = cast(
            List[AllMessageValues],
            [
                {"role": "user", "content": "Weather in Paris?"},
                tool_search_reply,
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ],
        )

        result = cast(
            List[AllMessageValues],
            MistralConfig().transform_messages(messages=messages, model="mistral-medium-3-5"),
        )

        assert result[1] == {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        }

    def test_non_assistant_messages_are_untouched(self):
        messages = cast(
            List[AllMessageValues],
            [{"role": "user", "content": "Question?", "reasoning_content": "noise"}],
        )

        result = cast(
            List[AllMessageValues],
            MistralConfig().transform_messages(messages=messages, model="mistral-medium-3-5"),
        )

        assert result[0].get("reasoning_content") == "noise"

    def test_reasoning_content_dropped_when_image_present(self):
        """The image branch returns early, so stripping must run before it."""
        messages = cast(
            List[AllMessageValues],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/cat.png"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": "A cat.",
                    "reasoning_content": "leaked reasoning",
                },
            ],
        )

        with patch.object(
            MistralConfig,
            "_transform_messages_sync",
            side_effect=lambda transformed, model: transformed,
        ):
            result = cast(
                List[AllMessageValues],
                MistralConfig().transform_messages(messages=messages, model="mistral-medium-3-5", is_async=False),
            )

        assert "reasoning_content" not in result[-1]


def _think_chunk(text: str) -> dict[str, object]:
    return {"type": "thinking", "thinking": [{"type": "text", "text": text}], "closed": True}


def _mistral_request_messages(
    messages: list[dict[str, object]], config: MistralConfig | None = None, model: str = "mistral-medium-3-5"
) -> list[object]:
    request: Final = (config or MistralConfig()).transform_request(
        model=model,
        messages=cast(List[AllMessageValues], messages),
        optional_params={},
        litellm_params={},
        headers={},
    )
    return request["messages"]


@pytest.mark.parametrize("content", [None, ""], ids=["null", "empty"])
def test_mistral_sends_reasoning_of_a_tool_call_turn_as_a_thinking_chunk(content: str | None):
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}

    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": content,
                "reasoning_content": "I should call get_weather.",
                "tool_calls": [tool_call],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]
    )

    assert result[1] == {
        "role": "assistant",
        "content": [_think_chunk("I should call get_weather.")],
        "tool_calls": [tool_call],
    }
    assert result[2] == {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}


def test_mistral_sends_reasoning_ahead_of_a_text_part_list():
    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Question?"},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "First. "}, {"type": "text", "text": "Second."}],
                "reasoning_content": "Two parts.",
            },
            {"role": "user", "content": "And then?"},
        ]
    )

    assert result[1] == {
        "role": "assistant",
        "content": [_think_chunk("Two parts."), {"type": "text", "text": "First. Second."}],
    }


def test_mistral_drops_a_reasoning_only_assistant_turn_between_a_tool_call_and_its_reply():
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}

    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "read the log"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "assistant", "content": None, "reasoning_content": "The log is empty."},
            {"role": "tool", "tool_call_id": "call_1", "content": ""},
        ]
    )

    assert result == [
        {"role": "user", "content": "read the log"},
        {"role": "assistant", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call_1", "content": ""},
    ]


@pytest.mark.parametrize(
    "assistant_content, reasoning_fields, expected_content",
    [
        pytest.param(
            [{"type": "thinking", "thinking": "R", "signature": "c2ln"}, {"type": "text", "text": "A"}],
            {"reasoning_content": "R"},
            [_think_chunk("R"), {"type": "text", "text": "A"}],
            id="anthropic_thinking_part_with_reasoning_content",
        ),
        pytest.param(
            [{"type": "thinking", "thinking": "R", "signature": "c2ln"}, {"type": "text", "text": "A"}],
            {},
            "A",
            id="anthropic_thinking_part_alone",
        ),
        pytest.param(
            {"type": "text", "text": "A"},
            {"reasoning_content": "R"},
            {"type": "text", "text": "A"},
            id="content_that_is_not_a_list",
        ),
    ],
)
def test_mistral_never_forwards_a_thinking_part_mistral_cannot_read(
    assistant_content: object, reasoning_fields: dict[str, object], expected_content: object
):
    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": assistant_content, **reasoning_fields},
            {"role": "user", "content": "Bye"},
        ]
    )

    assert result[1] == {"role": "assistant", "content": expected_content}


@pytest.mark.parametrize(
    "reasoning_fields, expected_reasoning",
    [
        pytest.param(
            {
                "thinking_blocks": [
                    {"type": "thinking", "thinking": "Let", "signature": "mistral"},
                    {"type": "thinking", "thinking": " me", "signature": "mistral"},
                    {"type": "thinking", "thinking": " think", "signature": "mistral"},
                ]
            },
            "Let me think",
            id="mistral_stream_fragments",
        ),
        pytest.param(
            {
                "thinking_blocks": [
                    {"type": "thinking", "thinking": "Step one.", "signature": "c2lnLTE="},
                    {"type": "redacted_thinking", "data": "ZW5jcnlwdGVk"},
                    {"type": "thinking", "thinking": " Step two.", "signature": "c2lnLTI="},
                ]
            },
            "Step one. Step two.",
            id="anthropic_blocks_with_redacted",
        ),
        pytest.param(
            {"reasoning_content": "  ", "thinking_blocks": [{"type": "thinking", "thinking": "From blocks."}]},
            "From blocks.",
            id="blank_reasoning_content_falls_back_to_blocks",
        ),
    ],
)
def test_mistral_sends_replayed_thinking_blocks_as_one_thinking_chunk(
    reasoning_fields: dict[str, object], expected_reasoning: str
):
    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "Answer.", **reasoning_fields},
            {"role": "user", "content": "And then?"},
        ]
    )

    assert result[1] == {
        "role": "assistant",
        "content": [_think_chunk(expected_reasoning), {"type": "text", "text": "Answer."}],
    }


@pytest.mark.parametrize(
    "native_content, reasoning_fields",
    [
        pytest.param(
            [
                {"type": "thinking", "thinking": [{"type": "text", "text": "I pick 518362."}]},
                {"type": "text", "text": "I have picked it."},
            ],
            {},
            id="native_chunk",
        ),
        pytest.param(
            [
                {"type": "thinking", "thinking": [{"type": "text", "text": "I pick 518362."}]},
                {"type": "text", "text": "I have picked it."},
            ],
            {"reasoning_content": "I pick 518362.", "thinking_blocks": [{"type": "thinking", "thinking": "I pick"}]},
            id="native_chunk_and_reasoning_content",
        ),
        pytest.param(
            [
                {"type": "text", "text": "I have "},
                {"type": "thinking", "thinking": [{"type": "text", "text": "I pick 518362."}]},
                {"type": "text", "text": "picked it."},
            ],
            {},
            id="native_chunk_between_text_parts",
        ),
    ],
)
def test_mistral_keeps_a_native_thinking_chunk_once(
    native_content: list[dict[str, object]], reasoning_fields: dict[str, object]
):
    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Pick a number."},
            {"role": "assistant", "content": native_content, **reasoning_fields},
            {"role": "user", "content": "Which one?"},
        ]
    )

    assert result[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "I pick 518362."}]},
            {"type": "text", "text": "I have picked it."},
        ],
    }


def test_mistral_keeps_a_native_thinking_chunk_with_no_text_part():
    native_chunk: Final = {"type": "thinking", "thinking": [{"type": "text", "text": "I pick 518362."}], "closed": True}

    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Pick a number."},
            {"role": "assistant", "content": [native_chunk]},
            {"role": "user", "content": "Which one?"},
        ]
    )

    assert result[1] == {"role": "assistant", "content": [native_chunk]}


@pytest.mark.parametrize(
    ("inner_items", "expected_content"),
    [
        pytest.param(
            [{"type": "text", "text": "I pick 518362."}, {"type": "reference", "reference_ids": [1]}],
            [
                {"type": "thinking", "thinking": [{"type": "text", "text": "I pick 518362."}], "closed": True},
                {"type": "text", "text": "I have picked it."},
            ],
            id="text_and_reference",
        ),
        pytest.param(
            [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}],
            "I have picked it.",
            id="only_image_url",
        ),
        pytest.param([1, 2], "I have picked it.", id="not_items"),
    ],
)
def test_mistral_sends_only_the_text_items_of_a_native_thinking_chunk(
    inner_items: list[object], expected_content: object
):
    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Pick a number."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": inner_items, "closed": True},
                    {"type": "text", "text": "I have picked it."},
                ],
            },
            {"role": "user", "content": "Which one?"},
        ]
    )

    assert result[1] == {"role": "assistant", "content": expected_content}


def test_mistral_sends_only_the_text_items_of_a_native_thinking_chunk_beside_an_image():
    image_part: Final = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}

    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": [{"type": "text", "text": "What is this?"}, image_part]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": [
                            {"type": "text", "text": "It has whiskers."},
                            {"type": "reference", "reference_ids": [1]},
                        ],
                    },
                    {"type": "text", "text": "A cat."},
                ],
            },
            {"role": "user", "content": "What color?"},
        ]
    )

    assert result[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "It has whiskers."}]},
            {"type": "text", "text": "A cat."},
        ],
    }


_OPEN_THINK_CHUNK: Final = {
    "type": "thinking",
    "thinking": [{"type": "text", "text": "I pick 482913."}],
    "closed": False,
}
_THINK_CHUNK_WITHOUT_CLOSED: Final = {"type": "thinking", "thinking": [{"type": "text", "text": "I pick 482913."}]}
_PICKED_TEXT: Final = {"type": "text", "text": "I have picked it."}


@pytest.mark.parametrize(
    ("assistant_turn", "later_messages", "expected_turn"),
    [
        pytest.param(
            {"role": "assistant", "content": [_OPEN_THINK_CHUNK, _PICKED_TEXT]},
            [{"role": "user", "content": "Which one?"}],
            {"role": "assistant", "content": [_THINK_CHUNK_WITHOUT_CLOSED, _PICKED_TEXT]},
            id="history_turn",
        ),
        pytest.param(
            {"role": "assistant", "content": [_OPEN_THINK_CHUNK], "prefix": True},
            [],
            {"role": "assistant", "content": [_OPEN_THINK_CHUNK], "prefix": True},
            id="last_chunk_of_final_prefix_turn",
        ),
        pytest.param(
            {"role": "assistant", "content": [_OPEN_THINK_CHUNK, _PICKED_TEXT], "prefix": True},
            [],
            {"role": "assistant", "content": [_THINK_CHUNK_WITHOUT_CLOSED, _PICKED_TEXT], "prefix": True},
            id="final_prefix_turn_with_text_after_the_chunk",
        ),
        pytest.param(
            {"role": "assistant", "content": [_PICKED_TEXT, _OPEN_THINK_CHUNK], "prefix": True},
            [],
            {"role": "assistant", "content": [_THINK_CHUNK_WITHOUT_CLOSED, _PICKED_TEXT], "prefix": True},
            id="final_prefix_turn_with_text_before_the_chunk",
        ),
        pytest.param(
            {"role": "assistant", "content": [_OPEN_THINK_CHUNK]},
            [],
            {"role": "assistant", "content": [_THINK_CHUNK_WITHOUT_CLOSED]},
            id="final_turn_without_prefix",
        ),
    ],
)
def test_mistral_keeps_an_open_thinking_chunk_only_as_the_last_chunk_of_a_final_prefix_turn(
    assistant_turn: dict[str, object], later_messages: list[dict[str, object]], expected_turn: dict[str, object]
):
    result: Final = _mistral_request_messages(
        [{"role": "user", "content": "Pick a number."}, assistant_turn, *later_messages]
    )

    assert result[1] == expected_turn


@pytest.mark.parametrize(
    "reasoning_fields",
    [
        pytest.param({}, id="none"),
        pytest.param({"reasoning_content": None, "thinking_blocks": None}, id="null"),
        pytest.param({"reasoning_content": ""}, id="empty_reasoning_content"),
        pytest.param({"reasoning_content": " \n "}, id="blank_reasoning_content"),
        pytest.param({"thinking_blocks": []}, id="empty_thinking_blocks"),
        pytest.param({"thinking_blocks": [{"type": "redacted_thinking", "data": "ZW5j"}]}, id="only_redacted"),
        pytest.param({"thinking_blocks": [{"type": "thinking", "thinking": "  "}]}, id="blank_thinking_block"),
        pytest.param({"thinking_blocks": "not a list"}, id="thinking_blocks_not_a_list"),
    ],
)
def test_mistral_sends_an_assistant_turn_without_usable_reasoning_as_plain_text(reasoning_fields: dict[str, object]):
    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "Answer.", **reasoning_fields},
            {"role": "user", "content": "And then?"},
        ]
    )

    assert result[1] == {"role": "assistant", "content": "Answer."}


def test_mistral_still_flattens_text_part_lists_to_a_string():
    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "there"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "back"}]},
            {"role": "user", "content": "Bye"},
        ]
    )

    assert result == [
        {"role": "user", "content": "Hello there"},
        {"role": "assistant", "content": "Hi back"},
        {"role": "user", "content": "Bye"},
    ]


def test_mistral_sends_reasoning_as_a_thinking_chunk_when_the_request_carries_an_image():
    data_uri: Final = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="

    result: Final = _mistral_request_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
            {"role": "assistant", "content": "A cat.", "reasoning_content": "It has whiskers."},
            {"role": "user", "content": "What color?"},
        ]
    )

    assert result[1] == {
        "role": "assistant",
        "content": [_think_chunk("It has whiskers."), {"type": "text", "text": "A cat."}],
    }


@pytest.mark.parametrize(
    "config",
    [pytest.param(MistralConfig(), id="mistral"), pytest.param(VertexAIMistralConfig(), id="vertex_ai")],
)
@pytest.mark.parametrize(
    "assistant_message",
    [
        pytest.param(
            {"role": "assistant", "content": "I have picked it.", "reasoning_content": "I pick 518362."},
            id="reasoning_content",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "I have picked it.",
                "thinking_blocks": [{"type": "thinking", "thinking": "I pick 518362.", "signature": "mistral"}],
            },
            id="thinking_blocks",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [_think_chunk("I pick 518362."), {"type": "text", "text": "I have picked it."}],
            },
            id="native_chunk",
        ),
    ],
)
def test_mistral_drops_replayed_reasoning_for_a_model_without_reasoning(
    config: MistralConfig, assistant_message: dict[str, object]
):
    model: Final = "mistral-chat-model-without-reasoning"
    assert not supports_reasoning(model=model, custom_llm_provider=config.custom_llm_provider)

    result: Final = _mistral_request_messages(
        [{"role": "user", "content": "Pick a number."}, assistant_message, {"role": "user", "content": "Which one?"}],
        config=config,
        model=model,
    )

    assert result[1] == {"role": "assistant", "content": "I have picked it."}


@pytest.mark.parametrize(
    "config",
    [pytest.param(MistralConfig(), id="mistral"), pytest.param(VertexAIMistralConfig(), id="vertex_ai")],
)
def test_mistral_drops_a_native_chunk_without_text_for_a_model_without_reasoning(config: MistralConfig):
    tool_call: Final = {"id": "D681PevKs", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}

    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "What time is it?"},
            {"role": "assistant", "content": [_think_chunk("I should call get_time.")], "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "D681PevKs", "content": "12:00"},
        ],
        config=config,
        model="mistral-chat-model-without-reasoning",
    )

    assert result[1] == {"role": "assistant", "tool_calls": [tool_call]}


@pytest.mark.parametrize(
    "config",
    [pytest.param(MistralConfig(), id="mistral"), pytest.param(VertexAIMistralConfig(), id="vertex_ai")],
)
def test_mistral_drops_a_native_chunk_from_an_image_history_for_a_model_without_reasoning(config: MistralConfig):
    image_part: Final = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}

    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": [{"type": "text", "text": "What is this?"}, image_part]},
            {
                "role": "assistant",
                "content": [_think_chunk("It has whiskers."), {"type": "text", "text": "A cat."}],
            },
            {"role": "user", "content": "What color?"},
        ],
        config=config,
        model="mistral-chat-model-without-reasoning",
    )

    assert result[1] == {"role": "assistant", "content": [{"type": "text", "text": "A cat."}]}


def test_mistral_api_receives_the_callers_tool_call_ids():
    tool_call: Final = {"id": "call_abc123", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}

    result: Final = _mistral_request_messages(
        [
            {"role": "user", "content": "What time is it?"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call_abc123", "content": "12:00"},
        ]
    )

    assert result[1:] == [
        {"role": "assistant", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call_abc123", "content": "12:00"},
    ]


def test_mistral_transform_request_keeps_an_empty_tool_message_after_its_tool_call():
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "read the log"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": ""},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    result = request["messages"]
    assert [m.get("role") for m in result] == ["user", "assistant", "tool"]
    assert result[2].get("tool_call_id") == "call_1"


@pytest.mark.parametrize("reply", [{"content": None}, {}], ids=["null", "missing"])
def test_mistral_transform_request_sends_a_null_tool_reply_as_empty_text(reply):
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "read the log"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", **reply},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert request["messages"][2] == {"role": "tool", "tool_call_id": "call_1", "content": ""}


def test_mistral_transform_request_drops_an_empty_tool_message_no_tool_call_asked_for():
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "call_9", "content": ""},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert request["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("role", ["system", "user"])
def test_mistral_transform_request_drops_a_message_with_null_content(role):
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [{"role": role, "content": None}, {"role": "user", "content": "hi"}],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert request["messages"] == [{"role": "user", "content": "hi"}]


def test_mistral_transform_request_hoists_tool_message_image():
    """Images inside role:"tool" messages must be moved to a following user
    message (Mistral rejects/ignores non-text tool content), including when
    Mistral's own _transform_messages override takes its image handling path."""
    data_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "read the screenshot"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "image_url", "image_url": {"url": data_uri}}],
            },
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-medium-2508", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    result = request["messages"]
    assert [m.get("role") for m in result] == ["user", "assistant", "tool", "user"]
    tool_message = result[2]
    assert tool_message.get("tool_call_id") == "call_1"
    assert isinstance(tool_message.get("content"), str)
    assert result[3].get("content") == [
        {"type": "text", "text": TOOL_RESULT_IMAGE_BOUNDARY},
        {"type": "image_url", "image_url": {"url": data_uri}},
    ]


def test_mistral_transform_request_drops_an_empty_tool_message_for_a_call_already_answered_earlier():
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            {"role": "assistant", "content": "It is sunny"},
            {"role": "tool", "tool_call_id": "call_1", "content": ""},
            {"role": "user", "content": "thanks"},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert [m.get("role") for m in request["messages"]] == ["user", "assistant", "tool", "assistant", "user"]


def test_mistral_transform_request_drops_an_empty_tool_message_when_a_later_reply_carries_the_result():
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": ""},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            {"role": "user", "content": "thanks"},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert [m.get("role") for m in request["messages"]] == ["user", "assistant", "tool", "user"]
    assert request["messages"][2]["content"] == "sunny"


def test_mistral_transform_request_keeps_an_empty_tool_message_answering_a_call_in_the_first_message():
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": ""},
            {"role": "user", "content": "thanks"},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert [m.get("role") for m in request["messages"]] == ["assistant", "tool", "user"]
    assert request["messages"][1]["content"] == ""


@pytest.mark.parametrize("placeholder_role", ["assistant", "user"])
def test_mistral_transform_request_keeps_an_empty_tool_message_after_a_dropped_empty_placeholder(placeholder_role):
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
                ],
            },
            {"role": placeholder_role, "content": ""},
            {"role": "tool", "tool_call_id": "call_1", "content": ""},
            {"role": "user", "content": "thanks"},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert [m.get("role") for m in request["messages"]] == ["user", "assistant", "tool", "user"]
    assert request["messages"][2]["content"] == ""


def test_mistral_transform_request_drops_an_empty_tool_message_whose_call_id_is_not_a_string():
    messages: List[AllMessageValues] = cast(
        List[AllMessageValues],
        [
            {"role": "user", "content": "read the log"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": {"nested": "call_1"}, "type": "function", "function": {"name": "read", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": {"nested": "call_1"}, "content": ""},
        ],
    )

    request = MistralConfig().transform_request(
        model="mistral-small-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert [m.get("role") for m in request["messages"]] == ["user", "assistant"]


def test_mistral_request_drops_a_user_name_without_touching_the_callers_message() -> None:
    messages: Final = [{"role": "user", "content": "Hi"}, {"role": "user", "content": "", "name": "alice"}]
    messages_before: Final = copy.deepcopy(messages)

    body: Final = MistralConfig().transform_request(
        model="mistral-medium-latest", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert "name" not in json.dumps(body["messages"])
    assert messages == messages_before


def _warnings_naming(caplog: pytest.LogCaptureFixture, param: str) -> tuple[str, ...]:
    return tuple(
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and f"Dropping {param}=" in r.getMessage()
    )


@pytest.mark.parametrize(
    "param, value, sent",
    (
        ("reasoning_effort", "none", "none"),
        ("reasoning_effort", "xhigh", "high"),
        ("thinking", {"type": "disabled"}, "none"),
        ("thinking", {"type": "enabled", "budget_tokens": 1024}, "high"),
        ("thinking", {"type": "adaptive"}, "high"),
    ),
)
def test_magistral_reasoning_request_is_sent_as_a_level_without_a_drop_warning(
    fixed_reasoning_capabilities: None, param: str, value: object, sent: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = MistralConfig().map_openai_params(
            non_default_params={param: value},
            optional_params={},
            model="magistral-medium-latest",
            drop_params=False,
        )

    assert result["reasoning_effort"] == sent
    assert _warnings_naming(caplog, param) == ()


def test_magistral_thinking_budget_dropped_under_drop_params_warns_once_naming_the_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = MistralConfig().map_openai_params(
            non_default_params={"thinking": {"type": "enabled", "budget_tokens": "lots"}},
            optional_params={},
            model="magistral-small-latest",
            drop_params=True,
        )

    warnings: Final = _warnings_naming(caplog, "thinking.budget_tokens")
    assert "reasoning_effort" not in result
    assert len(warnings) == 1
    assert "model='magistral-small-latest'" in warnings[0]


def test_non_magistral_reasoning_effort_is_sent_without_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = MistralConfig().map_openai_params(
            non_default_params={"reasoning_effort": "high"},
            optional_params={},
            model="mistral-medium-latest",
            drop_params=False,
        )

    assert result["reasoning_effort"] == "high"
    assert _warnings_naming(caplog, "reasoning_effort") == ()


@pytest.mark.parametrize(
    "reasoning_effort", [5, {"effort": 5}, {"effort": 5, "summary": "auto"}, "HIGH", "auto", "", {"effort": "HIGH"}]
)
def test_mistral_warns_once_when_drop_params_drops_a_level_it_cannot_send(
    caplog: pytest.LogCaptureFixture, reasoning_effort: object
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = MistralConfig().map_openai_params(
            non_default_params={"reasoning_effort": reasoning_effort},
            optional_params={},
            model="mistral-medium-latest",
            drop_params=True,
        )

    assert "reasoning_effort" not in result
    warnings: Final = _warnings_naming(caplog, "reasoning_effort")
    assert len(warnings) == 1
    assert "model='mistral-medium-latest'" in warnings[0]
    assert "(drop_params=True)" in warnings[0]


@pytest.mark.parametrize(
    "reasoning_effort",
    [{"summary": "auto"}, {"effort": "high", "summary": "auto"}, {"effort": "default", "summary": "auto"}],
)
def test_mistral_stays_quiet_under_drop_params_when_no_level_is_lost(
    caplog: pytest.LogCaptureFixture, reasoning_effort: object
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        MistralConfig().map_openai_params(
            non_default_params={"reasoning_effort": reasoning_effort},
            optional_params={},
            model="mistral-medium-latest",
            drop_params=True,
        )

    assert _warnings_naming(caplog, "reasoning_effort") == ()


@pytest.mark.parametrize("reasoning_effort", ["HIGH", "auto", "", {"effort": "HIGH"}])
def test_magistral_rejects_a_reasoning_effort_that_is_not_a_level(
    local_model_cost_map: None, reasoning_effort: object
) -> None:
    import litellm

    with pytest.raises(litellm.UnsupportedParamsError, match=r"\['reasoning_effort'\]"):
        litellm.get_optional_params(
            model="magistral-small-latest",
            custom_llm_provider="mistral",
            reasoning_effort=reasoning_effort,
        )


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("reasoning_effort", ["default", {"effort": "default"}])
@pytest.mark.parametrize("model", ["magistral-small-latest", "mistral-medium-latest"])
def test_default_reasoning_effort_leaves_the_level_to_mistral(
    local_model_cost_map: None,
    caplog: pytest.LogCaptureFixture,
    model: str,
    reasoning_effort: object,
    drop_params: bool,
) -> None:
    import litellm

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        optional_params: Final = litellm.get_optional_params(
            model=model,
            custom_llm_provider="mistral",
            reasoning_effort=reasoning_effort,
            drop_params=drop_params,
        )

    assert "reasoning_effort" not in optional_params
    assert _warnings_naming(caplog, "reasoning_effort") == ()


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("mistral-large-latest", "mistral"),
        ("mistral-large-4", "mistral"),
        ("a-mistral-model-missing-from-the-cost-map", "mistral"),
        ("codestral-latest", "codestral"),
    ],
)
def test_prompt_cache_key_reaches_the_mistral_request_body(
    local_model_cost_map: None, model: str, custom_llm_provider: str
) -> None:
    import litellm

    optional_params: Final = litellm.get_optional_params(
        model=model, custom_llm_provider=custom_llm_provider, prompt_cache_key="session-1"
    )
    request: Final = MistralConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["prompt_cache_key"] == "session-1"


AZURE_HOSTED_MISTRAL_API_BASE: Final = "https://my-resource.services.ai.azure.com/openai/v1"


def _transform_with_prompt_cache_key(
    litellm_params: dict[str, object], prompt_cache_key: object = "session-1"
) -> Mapping[str, object]:
    return cast(
        Mapping[str, object],
        MistralConfig().transform_request(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"prompt_cache_key": prompt_cache_key, "temperature": 0.2},
            litellm_params=litellm_params,
            headers={},
        ),
    )


@pytest.mark.parametrize("api_base", ["https://api.mistral.ai/v1", "https://codestral.mistral.ai/v1"])
def test_prompt_cache_key_reaches_a_mistral_hosted_endpoint(api_base: str) -> None:
    request: Final = _transform_with_prompt_cache_key({"api_base": api_base})

    assert request["prompt_cache_key"] == "session-1"


@pytest.mark.parametrize("api_base", [AZURE_HOSTED_MISTRAL_API_BASE, "https://mistral.ai.example.com/v1"])
def test_prompt_cache_key_for_another_host_is_rejected_without_drop_params(api_base: str) -> None:
    import litellm

    with pytest.raises(litellm.UnsupportedParamsError, match="prompt_cache_key") as rejection:
        _transform_with_prompt_cache_key({"api_base": api_base})

    upstream_host: Final = urlparse(api_base).hostname or api_base
    assert upstream_host not in str(rejection.value)


UNSENDABLE_PROMPT_CACHE_KEYS: Final = ("Büro-Sitzung-42", "日本", 123, ["session-1"])


@pytest.mark.parametrize("prompt_cache_key", UNSENDABLE_PROMPT_CACHE_KEYS)
def test_prompt_cache_key_the_mistral_api_cannot_take_is_rejected_without_drop_params(
    prompt_cache_key: object,
) -> None:
    import litellm

    with pytest.raises(litellm.UnsupportedParamsError, match="ASCII"):
        _transform_with_prompt_cache_key({"api_base": "https://api.mistral.ai/v1"}, prompt_cache_key)


@pytest.mark.parametrize("prompt_cache_key", UNSENDABLE_PROMPT_CACHE_KEYS)
def test_prompt_cache_key_the_mistral_api_cannot_take_is_dropped_under_drop_params(prompt_cache_key: object) -> None:
    request: Final = _transform_with_prompt_cache_key(
        {"api_base": "https://api.mistral.ai/v1", "drop_params": True}, prompt_cache_key
    )

    assert "prompt_cache_key" not in request
    assert request["temperature"] == 0.2


def test_prompt_cache_key_with_ascii_punctuation_reaches_the_mistral_api() -> None:
    request: Final = _transform_with_prompt_cache_key({}, "team a/session:42")

    assert request["prompt_cache_key"] == "team a/session:42"


def test_prompt_cache_key_allowlisted_for_another_purpose_is_still_rejected_for_another_host() -> None:
    import litellm

    with pytest.raises(litellm.UnsupportedParamsError, match="allowed_openai_params"):
        _transform_with_prompt_cache_key(
            {"api_base": AZURE_HOSTED_MISTRAL_API_BASE, "allowed_openai_params": ["reasoning_effort"]}
        )


def _chat_completion_reply(finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "mistral-small-latest",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": finish_reason}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


@pytest.mark.parametrize("allowlist", [["prompt_cache_key"], "prompt_cache_key"], ids=["list", "bare-string"])
def test_allowlisted_prompt_cache_key_reaches_a_gateway_in_front_of_mistral(
    respx_mock: respx.MockRouter, allowlist: list[str] | str
) -> None:
    import litellm

    gateway_route: Final = respx_mock.post("https://gateway.example.com/mistral/v1/chat/completions").mock(
        return_value=_chat_completion_reply()
    )

    litellm.completion(
        model="mistral/mistral-small-latest",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://gateway.example.com/mistral/v1",
        api_key="gateway-key",
        prompt_cache_key="session-1",
        allowed_openai_params=allowlist,
        max_retries=0,
    )

    assert json.loads(gateway_route.calls.last.request.content)["prompt_cache_key"] == "session-1"


@pytest.mark.asyncio
async def test_prompt_cache_key_is_dropped_from_an_async_codestral_call_to_another_host(
    respx_mock: respx.MockRouter,
) -> None:
    import litellm

    azure_route: Final = respx_mock.post(f"{AZURE_HOSTED_MISTRAL_API_BASE}/chat/completions").mock(
        return_value=_chat_completion_reply()
    )

    await litellm.acompletion(
        model="codestral/codestral-latest",
        messages=[{"role": "user", "content": "hi"}],
        api_base=AZURE_HOSTED_MISTRAL_API_BASE,
        api_key="azure-key",
        prompt_cache_key="session-1",
        drop_params=True,
        max_retries=0,
        client=AsyncOpenAI(
            api_key="azure-key", base_url=AZURE_HOSTED_MISTRAL_API_BASE, http_client=httpx.AsyncClient()
        ),
    )

    assert "prompt_cache_key" not in json.loads(azure_route.calls.last.request.content)


@pytest.mark.asyncio
async def test_prompt_cache_key_rejection_for_an_async_codestral_call_names_codestral(
    respx_mock: respx.MockRouter,
) -> None:
    import litellm

    azure_route: Final = respx_mock.post(f"{AZURE_HOSTED_MISTRAL_API_BASE}/chat/completions").mock(
        return_value=_chat_completion_reply()
    )

    with pytest.raises(litellm.BadRequestError, match=r"codestral does not support parameters: \['prompt_cache_key'\]"):
        await litellm.acompletion(
            model="codestral/codestral-latest",
            messages=[{"role": "user", "content": "hi"}],
            api_base=AZURE_HOSTED_MISTRAL_API_BASE,
            api_key="azure-key",
            prompt_cache_key="session-1",
            max_retries=0,
            client=AsyncOpenAI(
                api_key="azure-key", base_url=AZURE_HOSTED_MISTRAL_API_BASE, http_client=httpx.AsyncClient()
            ),
        )

    assert not azure_route.called


@pytest.mark.asyncio
async def test_async_codestral_call_sends_an_uploaded_file_by_its_id(respx_mock: respx.MockRouter) -> None:
    import litellm

    codestral_api_base: Final = "https://codestral.mistral.ai/v1"
    codestral_route: Final = respx_mock.post(f"{codestral_api_base}/chat/completions").mock(
        return_value=_chat_completion_reply()
    )

    await litellm.acompletion(
        model="codestral/codestral-latest",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Review this file"},
                    {"type": "file", "file": {"file_id": "file-12345"}},
                ],
            }
        ],
        api_base=codestral_api_base,
        api_key="codestral-key",
        max_retries=0,
        client=AsyncOpenAI(api_key="codestral-key", base_url=codestral_api_base, http_client=httpx.AsyncClient()),
    )

    sent_content: Final = json.loads(codestral_route.calls.last.request.content)["messages"][0]["content"]
    assert sent_content[1] == {"type": "file", "file_id": "file-12345"}


def test_prompt_cache_key_rejection_for_a_sync_codestral_call_is_an_unsupported_params_error(
    respx_mock: respx.MockRouter,
) -> None:
    import litellm

    azure_route: Final = respx_mock.post(f"{AZURE_HOSTED_MISTRAL_API_BASE}/chat/completions").mock(
        return_value=_chat_completion_reply()
    )

    with pytest.raises(
        litellm.UnsupportedParamsError, match=r"^litellm.UnsupportedParamsError: codestral does not support"
    ) as rejection:
        litellm.completion(
            model="codestral/codestral-latest",
            messages=[{"role": "user", "content": "hi"}],
            api_base=AZURE_HOSTED_MISTRAL_API_BASE,
            api_key="azure-key",
            prompt_cache_key="session-1",
            max_retries=0,
        )

    assert not azure_route.called
    assert rejection.value.response.status_code == rejection.value.status_code == 400
    assert rejection.value.args == (rejection.value.message,)


def test_prompt_cache_key_for_another_host_is_dropped_under_drop_params() -> None:
    request: Final = _transform_with_prompt_cache_key({"api_base": AZURE_HOSTED_MISTRAL_API_BASE, "drop_params": True})

    assert "prompt_cache_key" not in request
    assert request["temperature"] == 0.2


def test_prompt_cache_key_for_the_azure_endpoint_set_in_the_environment_is_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MISTRAL_AZURE_API_BASE", "https://my-resource.services.ai.azure.com/openai")

    request: Final = _transform_with_prompt_cache_key({"drop_params": True})

    assert "prompt_cache_key" not in request


def test_prompt_cache_key_stays_unsupported_for_vertex_hosted_mistral(local_model_cost_map: None) -> None:
    import litellm

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.get_optional_params(model="mistral-medium-3", custom_llm_provider="vertex_ai", prompt_cache_key="s")

    dropped: Final = litellm.get_optional_params(
        model="mistral-medium-3", custom_llm_provider="vertex_ai", prompt_cache_key="s", drop_params=True
    )
    assert "prompt_cache_key" not in dropped


_PREDICTION: Final[Mapping[str, object]] = {"type": "content", "content": "ok"}
_LOGPROBS: Final[Mapping[str, object]] = {"logprobs": True, "top_logprobs": 2}


@pytest.fixture
def logprobs_capabilities(local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    for model, extra in (("with-logprobs", {"supports_logprobs": True}), ("without-logprobs", {})):
        monkeypatch.setitem(
            litellm.model_cost, f"mistral/{model}", {"litellm_provider": "mistral", "mode": "chat", **extra}
        )
    monkeypatch.setitem(
        litellm.model_cost,
        "another-provider-with-logprobs",
        {"litellm_provider": "openai", "mode": "chat", "supports_logprobs": True},
    )


@pytest.mark.parametrize("custom_llm_provider", ["mistral", "codestral"])
def test_prediction_is_sent_to_the_mistral_api(logprobs_capabilities: None, custom_llm_provider: str) -> None:
    import litellm

    sent: Final = litellm.get_optional_params(
        model="without-logprobs", custom_llm_provider=custom_llm_provider, prediction=_PREDICTION
    )

    assert sent["prediction"] == _PREDICTION


@pytest.mark.parametrize("registered_as", ["mistral/with-logprobs", "self-registered-with-logprobs"])
def test_logprobs_are_sent_for_a_model_that_returns_them(
    logprobs_capabilities: None, monkeypatch: pytest.MonkeyPatch, registered_as: str
) -> None:
    import litellm

    monkeypatch.setitem(
        litellm.model_cost, registered_as, {"litellm_provider": "mistral", "mode": "chat", "supports_logprobs": True}
    )
    model: Final = registered_as.removeprefix("mistral/")

    sent: Final = litellm.get_optional_params(model=model, custom_llm_provider="mistral", **_LOGPROBS)

    assert {param: sent.get(param) for param in _LOGPROBS} == _LOGPROBS


def test_logprobs_are_sent_for_a_deployment_whose_base_model_returns_them(logprobs_capabilities: None) -> None:
    import litellm

    sent: Final = litellm.get_optional_params(
        model="without-logprobs", custom_llm_provider="mistral", base_model="mistral/with-logprobs", **_LOGPROBS
    )

    assert {param: sent.get(param) for param in _LOGPROBS} == _LOGPROBS


@pytest.mark.parametrize(
    ("model", "requested"),
    [
        ("without-logprobs", _LOGPROBS),
        ("without-logprobs", {"logprobs": True}),
        ("not-in-the-cost-map", {"logprobs": True}),
        ("another-provider-with-logprobs", {"logprobs": True}),
        ("with-logprobs", {"top_logprobs": 2}),
        ("with-logprobs", {"logprobs": False, "top_logprobs": 2}),
    ],
)
def test_logprobs_params_mistral_would_refuse_are_rejected_or_dropped(
    logprobs_capabilities: None, model: str, requested: Mapping[str, object]
) -> None:
    import litellm

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.get_optional_params(model=model, custom_llm_provider="mistral", **requested)

    dropped: Final = litellm.get_optional_params(
        model=model, custom_llm_provider="mistral", drop_params=True, **requested
    )
    assert "top_logprobs" not in dropped
    assert dropped.get("logprobs") in (None, False)


@pytest.mark.parametrize(
    ("requested", "kept"),
    [
        # api.mistral.ai answered 200 for top_logprobs 0 to 20 and 500 for 21 on 2026-12-08
        ({"logprobs": True, "top_logprobs": 21}, {"logprobs": True}),
        ({"logprobs": True, "top_logprobs": -1}, {"logprobs": True}),
        ({"logprobs": True, "top_logprobs": "2"}, {"logprobs": True}),
        ({"logprobs": True, "top_logprobs": True}, {"logprobs": True}),
        ({"logprobs": 2}, {}),
        ({"logprobs": 2, "top_logprobs": 2}, {}),
    ],
)
def test_logprobs_values_mistral_cannot_take_are_rejected_or_dropped(
    logprobs_capabilities: None, requested: Mapping[str, object], kept: Mapping[str, object]
) -> None:
    import litellm

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.get_optional_params(model="with-logprobs", custom_llm_provider="mistral", **requested)

    sent: Final = litellm.get_optional_params(
        model="with-logprobs", custom_llm_provider="mistral", drop_params=True, **requested
    )
    assert {param: sent[param] for param in _LOGPROBS if param in sent} == kept


@pytest.mark.parametrize("model", ["with-logprobs", "without-logprobs"])
@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    "requested",
    [{"top_logprobs": 2}, {"logprobs": True, "top_logprobs": 25}, {"logprobs": 2}, {"logprobs": 2, "top_logprobs": 2}],
)
def test_logprobs_values_named_in_allowed_openai_params_are_sent_as_given(
    logprobs_capabilities: None, model: str, drop_params: bool, requested: Mapping[str, object]
) -> None:
    import litellm

    sent: Final = litellm.get_optional_params(
        model=model,
        custom_llm_provider="mistral",
        drop_params=drop_params,
        allowed_openai_params=["logprobs", "top_logprobs"],
        **requested,
    )

    assert {param: sent[param] for param in _LOGPROBS if param in sent} == requested


def test_only_the_logprobs_value_named_in_allowed_openai_params_skips_the_mistral_check(
    logprobs_capabilities: None,
) -> None:
    import litellm

    sent: Final = litellm.get_optional_params(
        model="with-logprobs",
        custom_llm_provider="mistral",
        drop_params=True,
        allowed_openai_params=["top_logprobs"],
        logprobs=2,
        top_logprobs=25,
    )

    assert {param: sent[param] for param in _LOGPROBS if param in sent} == {"top_logprobs": 25}


@pytest.mark.parametrize("top_logprobs", [0, 20])
def test_top_logprobs_within_the_mistral_range_is_sent(logprobs_capabilities: None, top_logprobs: int) -> None:
    import litellm

    sent: Final = litellm.get_optional_params(
        model="with-logprobs", custom_llm_provider="mistral", logprobs=True, top_logprobs=top_logprobs
    )

    assert sent["top_logprobs"] == top_logprobs


@pytest.mark.parametrize("requested", [_LOGPROBS, {"prediction": _PREDICTION}])
def test_logprobs_and_prediction_stay_unsupported_for_vertex_hosted_mistral(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, requested: Mapping[str, object]
) -> None:
    import litellm

    monkeypatch.setitem(
        litellm.model_cost,
        "vertex_ai/mistral-with-logprobs",
        {"litellm_provider": "vertex_ai-mistral_models", "mode": "chat", "supports_logprobs": True},
    )

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.get_optional_params(model="mistral-with-logprobs", custom_llm_provider="vertex_ai", **requested)


class TestMistralToolChoice:
    """Mistral takes tool_choice as an enum or as {"type": "function", "function": {"name": ...}}, per
    https://docs.mistral.ai/api/endpoint/chat (checked 2026-11-03)"""

    TOOLS: Final[Sequence[ChatCompletionToolParam]] = [
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
        }
    ]

    UNUSABLE_TOOL_CHOICES: Final[Sequence[str | Mapping[str, object]]] = (
        {"type": "function", "function": {}},
        {"type": "function", "function": {"name": ""}},
        {"type": "function", "function": {"name": 123}},
        {"type": "function"},
        "foo",
    )

    def _request_body(
        self,
        tool_choice: str | Mapping[str, object],
        drop_params: bool = False,
        tools: Sequence[ChatCompletionToolParam] | None = TOOLS,
    ) -> Mapping[str, object]:
        import litellm

        optional_params: Final = litellm.get_optional_params(
            model="mistral-large-latest",
            custom_llm_provider="mistral",
            tools=None if tools is None else list(tools),
            tool_choice=tool_choice,
            drop_params=drop_params,
        )
        return MistralConfig().transform_request(
            model="mistral-large-latest",
            messages=[{"role": "user", "content": "what is the weather in Madrid"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

    def test_named_function_is_forwarded_to_mistral(self, local_model_cost_map: None) -> None:
        body: Final = self._request_body({"type": "function", "function": {"name": "get_weather"}})

        assert body["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}

    @pytest.mark.parametrize(
        "custom_llm_provider, model",
        [("mistral", "mistral-large-latest"), ("codestral", "codestral-latest"), ("vertex_ai", "mistral-small-2503")],
    )
    def test_named_function_is_kept_on_every_mistral_route(
        self, local_model_cost_map: None, custom_llm_provider: str, model: str
    ) -> None:
        import litellm

        optional_params: Final = litellm.get_optional_params(
            model=model,
            custom_llm_provider=custom_llm_provider,
            tools=list(self.TOOLS),
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )

        assert optional_params["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}

    def test_keys_mistral_does_not_define_are_not_replayed(self, local_model_cost_map: None) -> None:
        body: Final = self._request_body(
            {
                "type": "function",
                "function": {"name": "get_weather", "strict": True},
                "cache_control": {"type": "ephemeral"},
            }
        )

        assert body["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}

    @pytest.mark.parametrize(
        "tool_choice, expected",
        [("auto", "auto"), ("none", "none"), ("required", "any"), ("any", "any")],
    )
    def test_enum_tool_choice_is_mapped(self, local_model_cost_map: None, tool_choice: str, expected: str) -> None:
        assert self._request_body(tool_choice)["tool_choice"] == expected

    @pytest.mark.parametrize("tool_choice", UNUSABLE_TOOL_CHOICES)
    def test_unusable_tool_choice_is_rejected_without_drop_params(
        self, local_model_cost_map: None, tool_choice: str | Mapping[str, object]
    ) -> None:
        import litellm

        with pytest.raises(litellm.UnsupportedParamsError, match="tool_choice"):
            self._request_body(tool_choice)

    @pytest.mark.parametrize("tools", [None, ()])
    @pytest.mark.parametrize("tool_choice", UNUSABLE_TOOL_CHOICES)
    def test_unusable_tool_choice_without_tools_is_not_sent(
        self,
        local_model_cost_map: None,
        tool_choice: str | Mapping[str, object],
        tools: Sequence[ChatCompletionToolParam] | None,
    ) -> None:
        assert "tool_choice" not in self._request_body(tool_choice, tools=tools)

    @pytest.mark.parametrize("tool_choice", UNUSABLE_TOOL_CHOICES)
    def test_unusable_tool_choice_is_dropped_with_a_warning_under_drop_params(
        self, local_model_cost_map: None, tool_choice: str | Mapping[str, object], caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            body: Final = self._request_body(tool_choice, drop_params=True)

        assert "tool_choice" not in body
        assert len(_warnings_naming(caplog, "tool_choice")) == 1

    def test_unusable_tool_choice_is_dropped_under_proxy_wide_drop_params(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "drop_params", True)

        assert "tool_choice" not in self._request_body({"type": "function", "function": {}})


def test_mistral_api_chat_leaves_n_out_of_the_body() -> None:
    import litellm

    optional_params: Final = litellm.get_optional_params(
        model="mistral-large-latest", custom_llm_provider="mistral", n=1
    )

    assert "n" not in optional_params


COPILOT_FOLLOW_UP_TURN: Final = (
    {"role": "system", "content": "You are an AI programming assistant.", "metadata": {"source": "client"}},
    {"role": "user", "content": "Read main.py", "metadata": {"source": "client"}},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        "cot_id": "cot_7f3a1c2e9b",
        "cot_summary": "The user wants the file contents.",
    },
    {"role": "tool", "content": "print('hi')", "tool_call_id": "call00001", "name": "read_file", "metadata": {}},
    {"role": "assistant", "content": "It prints hi.", "cot_id": "cot_8e4b2d3f0c"},
    {"role": "user", "content": "Now make it print bye."},
    {"role": "assistant", "content": "print(", "prefix": True},
)


def _transform_copilot_turn(litellm_params: dict[str, object]) -> Sequence[Mapping[str, object]]:
    request: Final = MistralConfig().transform_request(
        model="mistral-small-latest",
        messages=cast(list[AllMessageValues], copy.deepcopy(list(COPILOT_FOLLOW_UP_TURN))),
        optional_params={},
        litellm_params=litellm_params,
        headers={},
    )
    return cast(Sequence[Mapping[str, object]], request["messages"])


@pytest.mark.parametrize(
    "litellm_params", [{"drop_params": True}, {"drop_params": True, "api_base": AZURE_HOSTED_MISTRAL_API_BASE}]
)
def test_mistral_sends_only_the_message_fields_its_schema_accepts_under_drop_params(
    litellm_params: dict[str, object],
) -> None:
    sent: Final = _transform_copilot_turn(litellm_params)

    # Mistral chat message schemas, https://docs.mistral.ai/api/#tag/chat, checked live 2026-11-23
    assert [sorted(message) for message in sent] == [
        ["content", "role"],
        ["content", "role"],
        ["role", "tool_calls"],
        ["content", "name", "role", "tool_call_id"],
        ["content", "role"],
        ["content", "role"],
        ["content", "prefix", "role"],
    ]


def test_mistral_honors_the_global_drop_params_for_message_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    monkeypatch.setattr(litellm, "drop_params", True)

    assert "cot_id" not in json.dumps(_transform_copilot_turn({}))


@pytest.mark.parametrize("litellm_params", [{}, {"api_base": AZURE_HOSTED_MISTRAL_API_BASE}])
def test_mistral_sends_unaccepted_message_fields_unchanged_without_drop_params(
    litellm_params: dict[str, object],
) -> None:
    sent: Final = _transform_copilot_turn(litellm_params)

    assert sent[2]["cot_id"] == "cot_7f3a1c2e9b"
    assert sent[2]["cot_summary"] == "The user wants the file contents."
    assert sent[0]["metadata"] == {"source": "client"}


def _model_length_stream_reply() -> httpx.Response:
    chunks: Final = (
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "mistral-small-latest",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "cut"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "mistral-small-latest",
            "choices": [{"index": 0, "delta": {"content": " off"}, "finish_reason": "model_length"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        },
    )
    body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def test_mistral_model_length_stop_is_reported_as_length(respx_mock: respx.MockRouter) -> None:
    import litellm

    respx_mock.post("https://mock.invalid/v1/chat/completions").mock(
        return_value=_chat_completion_reply(finish_reason="model_length")
    )

    response: Final = litellm.completion(
        model="mistral/mistral-small-latest",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://mock.invalid/v1",
        api_key="test-key",
        max_retries=0,
    )

    assert response.choices[0].finish_reason == "length"


def test_mistral_streamed_model_length_stop_is_reported_as_length(respx_mock: respx.MockRouter) -> None:
    import litellm

    respx_mock.post("https://mock.invalid/v1/chat/completions").mock(return_value=_model_length_stream_reply())

    chunks: Final = list(
        litellm.completion(
            model="mistral/mistral-small-latest",
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://mock.invalid/v1",
            api_key="test-key",
            max_retries=0,
            stream=True,
        )
    )

    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason] == ["length"]


def test_mistral_cited_answer_keeps_the_text_on_both_sides_of_a_reference_chunk(respx_mock: respx.MockRouter) -> None:
    import litellm

    respx_mock.post("https://mock.invalid/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "mistral-medium-latest",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "The sky is blue during the day"},
                                {"type": "reference", "reference_ids": [0]},
                                {"type": "text", "text": ". It turns red at sunset"},
                                {"type": "reference", "reference_ids": [1]},
                                {"type": "text", "text": "."},
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
            },
        )
    )

    response: Final = litellm.completion(
        model="mistral/mistral-medium-latest",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://mock.invalid/v1",
        api_key="test-key",
        max_retries=0,
    )

    assert response.choices[0].message.content == "The sky is blue during the day. It turns red at sunset."


@pytest.mark.parametrize(
    ("chunks", "content", "reasoning"),
    [
        ([], "", None),
        (["Paris", {"type": "text", "text": "."}], "Paris.", None),
        ([{"type": "text", "text": None}, {"type": "text", "text": "Paris."}], "Paris.", None),
        (
            [{"type": "thinking", "thinking": "Recall capitals."}, {"type": "text", "text": "Paris."}],
            "Paris.",
            "Recall capitals.",
        ),
        (
            [
                {
                    "type": "thinking",
                    "thinking": [
                        {"type": "text", "text": "Recall"},
                        {"type": "reference", "reference_ids": [0]},
                        {"type": "text", "text": "capitals."},
                    ],
                },
                {"type": "thinking", "thinking": [{"type": "text", "text": "France is in Europe."}]},
                {"type": "text", "text": "Paris."},
            ],
            "Paris.",
            "Recall\ncapitals.\nFrance is in Europe.",
        ),
    ],
    ids=["empty-list", "plain-string-chunk", "null-text-chunk", "string-thinking-chunk", "two-thinking-chunks"],
)
def test_mistral_returns_an_answer_for_a_chunk_list_with_an_unusual_shape(
    chunks: list[object], content: str, reasoning: str | None
):
    def reply(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "chat.completion",
                "created": 1754654178,
                "model": "mistral-medium-latest",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": chunks}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    response: Final = litellm.completion(
        model="mistral/mistral-medium-latest",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        api_key="unused",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(reply))),
    )

    message: Final = response.choices[0].message
    assert (message.content, getattr(message, "reasoning_content", None)) == (content, reasoning)
