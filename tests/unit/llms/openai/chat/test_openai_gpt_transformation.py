"""
Tests for OpenAI GPT transformation (litellm/llms/openai/chat/gpt_transformation.py)
"""
import asyncio
import base64
import copy
import json
import threading
from collections.abc import Callable, Mapping
from typing import Final

import httpx
import pytest
import respx
from httpx import Request, Response

import litellm
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    TOOL_RESULT_IMAGE_BOUNDARY,
    TOOL_RESULT_MEDIA_BOUNDARY,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import in_memory_cache
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import CONVERTED_SYSTEM_NOTE
from litellm.llms.bedrock.chat.chat_completions.transformation import AmazonBedrockRuntimeChatCompletionsConfig
from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig
from litellm.llms.deepseek.chat.transformation import DeepSeekChatConfig
from litellm.llms.docker_model_runner.chat.transformation import DockerModelRunnerChatConfig
from litellm.llms.heroku.chat.transformation import HerokuChatConfig
from litellm.llms.openai.chat.gpt_reasoning_transformation import OpenAIGPT5Config
from litellm.llms.openai.chat.gpt_transformation import (
    OpenAIChatCompletionStreamingHandler,
    OpenAIGPTConfig,
)
from litellm.llms.openai.chat.o_series_transformation import OpenAIOSeriesConfig
from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import SimpleProviderConfig
from litellm.llms.sambanova.chat import SambanovaConfig
from litellm.llms.vertex_ai.vertex_gemma_models.transformation import VertexGemmaConfig
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager
from tests.thinking_after_text import FORWARDED_TURN, assistant_turn_sent_upstream


class TestOpenAIGPTConfig:
    """Tests for OpenAIGPTConfig class"""

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    def test_user_param_supported_for_regular_models(self):
        """Test that 'user' param is in supported params for regular OpenAI models."""
        supported_params = self.config.get_supported_openai_params("gpt-4o")
        assert "user" in supported_params

        supported_params = self.config.get_supported_openai_params("gpt-4.1-mini")
        assert "user" in supported_params

    def test_user_param_supported_for_responses_api_models(self):
        """Test that 'user' param is in supported params for responses API models.

        Regression test for: https://github.com/BerriAI/litellm/issues/17633
        When using model="openai/responses/gpt-4.1", the 'user' parameter should
        be included in supported params so it reaches OpenAI and SpendLogs.
        """
        # responses/gpt-4.1-mini should support 'user' just like gpt-4.1-mini
        supported_params = self.config.get_supported_openai_params(
            "responses/gpt-4.1-mini"
        )
        assert "user" in supported_params

        supported_params = self.config.get_supported_openai_params("responses/gpt-4o")
        assert "user" in supported_params

        supported_params = self.config.get_supported_openai_params("responses/gpt-4.1")
        assert "user" in supported_params

    def test_model_normalization_for_responses_prefix(self):
        """Test that models with 'responses/' prefix are normalized correctly.

        The fix normalizes 'responses/gpt-4.1' to 'gpt-4.1' when checking
        if the model is in the list of supported OpenAI models.
        """
        # Both should have the same supported params
        regular_params = self.config.get_supported_openai_params("gpt-4.1-mini")
        responses_params = self.config.get_supported_openai_params(
            "responses/gpt-4.1-mini"
        )

        # 'user' should be in both
        assert "user" in regular_params
        assert "user" in responses_params

    def test_base_params_always_included(self):
        """Test that base params are always included regardless of model."""
        base_expected_params = [
            "frequency_penalty",
            "max_tokens",
            "temperature",
            "top_p",
            "stream",
            "tools",
            "tool_choice",
        ]

        supported_params = self.config.get_supported_openai_params(
            "responses/gpt-4.1-mini"
        )

        for param in base_expected_params:
            assert param in supported_params, f"Expected '{param}' in supported params"

    def test_prompt_cache_key_supported(self):
        """Test that 'prompt_cache_key' is in supported params for OpenAI chat completion models.

        OpenAI's Chat Completions API supports prompt_cache_key for cache routing optimization.
        """
        supported_params = self.config.get_supported_openai_params("gpt-4.1-nano")
        assert "prompt_cache_key" in supported_params

        supported_params = self.config.get_supported_openai_params("gpt-4.1")
        assert "prompt_cache_key" in supported_params


@pytest.mark.respx(assert_all_called=True)
def test_o3_reasoning_effort_is_sent_in_chat_request(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "chatcmpl-o3",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "o3-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            },
        )
    )
    response: Final = litellm.completion(
        model="o3-mini",
        messages=[{"role": "user", "content": "Hello"}],
        reasoning_effort="high",
        api_key="sk-openai-test",
    )
    request_body: Final = json.loads(route.calls[0].request.content)

    assert route.call_count == 1
    assert request_body == {
        "model": "o3-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "reasoning_effort": "high",
    }
    assert response.choices[0].message.content == "Hello"


class TestGetOptionalParamsIntegration:
    """Integration tests using litellm.get_optional_params()"""

    def test_user_in_optional_params_for_responses_model(self):
        """Test that 'user' ends up in optional_params when using responses API models.

        Regression test for: https://github.com/BerriAI/litellm/issues/17633
        This verifies the full flow through get_optional_params().
        """
        from litellm.utils import get_optional_params

        # Test with responses model
        optional_params = get_optional_params(
            model="responses/gpt-4.1-mini",
            custom_llm_provider="openai",
            user="test-user-123",
        )
        assert optional_params.get("user") == "test-user-123"

    def test_user_in_optional_params_for_regular_model(self):
        """Test that 'user' ends up in optional_params for regular OpenAI models."""
        from litellm.utils import get_optional_params

        optional_params = get_optional_params(
            model="gpt-4o",
            custom_llm_provider="openai",
            user="test-user-456",
        )
        assert optional_params.get("user") == "test-user-456"

    def test_user_param_consistency_between_regular_and_responses(self):
        """Test that 'user' param behavior is consistent between regular and responses models."""
        from litellm.utils import get_optional_params

        regular_params = get_optional_params(
            model="gpt-4.1-mini",
            custom_llm_provider="openai",
            user="my-end-user",
        )

        responses_params = get_optional_params(
            model="responses/gpt-4.1-mini",
            custom_llm_provider="openai",
            user="my-end-user",
        )

        # Both should include user
        assert regular_params.get("user") == "my-end-user"
        assert responses_params.get("user") == "my-end-user"

    def test_reasoning_effort_supported_for_unknown_model_alias(self):
        """An openai/-routed model litellm doesn't recognize is likely a proxy alias:
        reasoning_effort must be forwarded so the server decides support."""
        from litellm.llms.openai.openai import OpenAIConfig

        supported_params = OpenAIConfig().get_supported_openai_params(
            "my-claude-alias"
        )
        assert "reasoning_effort" in supported_params

    def test_reasoning_effort_not_supported_for_known_non_reasoning_models(self):
        """Known OpenAI models keep failing closed client-side."""
        from litellm.llms.openai.openai import OpenAIConfig

        config = OpenAIConfig()
        assert "reasoning_effort" not in config.get_supported_openai_params("gpt-4o")
        assert "reasoning_effort" not in config.get_supported_openai_params(
            "responses/gpt-4.1-mini"
        )

    def test_reasoning_effort_not_inherited_by_openai_compatible_subclasses(self):
        """Providers subclassing either openai config keep their own reasoning_effort gating
        for their models, which are all unknown to the openai catalog."""
        from litellm.llms.openai.openai import OpenAIConfig

        class InheritingDispatcherConfig(OpenAIConfig):
            pass

        class InheritingGPTConfig(OpenAIGPTConfig):
            pass

        assert "reasoning_effort" not in InheritingDispatcherConfig().get_supported_openai_params(
            "some-unknown-model"
        )
        assert "reasoning_effort" not in InheritingGPTConfig().get_supported_openai_params(
            "some-unknown-model"
        )

    def test_reasoning_effort_forwarded_in_optional_params_for_unknown_model_alias(
        self,
    ):
        """Regression test for reasoning_effort raising UnsupportedParamsError
        client-side for openai/-prefixed proxy aliases before any HTTP request."""
        from litellm.utils import get_optional_params

        optional_params = get_optional_params(
            model="my-claude-alias",
            custom_llm_provider="openai",
            reasoning_effort="low",
        )
        assert optional_params.get("reasoning_effort") == "low"

    def test_reasoning_effort_still_rejected_for_known_non_reasoning_model(self):
        """A real OpenAI model that doesn't reason still rejects the param client-side."""
        from litellm.utils import get_optional_params

        with pytest.raises(litellm.utils.UnsupportedParamsError):
            get_optional_params(
                model="gpt-4o",
                custom_llm_provider="openai",
                reasoning_effort="low",
            )


class TestOpenAIChatCompletionStreamingHandler:
    """Tests for OpenAIChatCompletionStreamingHandler.chunk_parser()"""

    def test_chunk_parser_preserves_usage(self):
        """
        Test that chunk_parser preserves the usage field from streaming chunks.

        """
        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        usage_chunk = {
            "id": "gen-123",
            "created": 1234567890,
            "model": "openai/gpt-4o-mini",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
            "usage": {
                "prompt_tokens": 13797,
                "completion_tokens": 350,
                "total_tokens": 14147,
            },
        }

        result = handler.chunk_parser(usage_chunk)

        assert result.usage is not None
        assert result.usage.prompt_tokens == 13797
        assert result.usage.completion_tokens == 350
        assert result.usage.total_tokens == 14147

    def test_chunk_parser_leaves_out_vllm_prompt_fields_unless_the_provider_passes_them_through(self):
        handler = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)

        result = handler.chunk_parser(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                "prompt_token_ids": [151644, 872],
                "prompt_text": "<|im_start|>user",
            }
        )

        assert result.model_dump(include={"prompt_token_ids", "prompt_text"}) == {}

    def test_chunk_parser_preserves_service_tier(self):
        """OpenAI-compatible upstreams serve a service_tier on every streamed
        chunk; chunk_parser must keep it on the emitted ModelResponseStream so
        disconnect billing and the reassembled response see the served tier."""
        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        tiered_chunk = {
            "id": "gen-123",
            "created": 1234567890,
            "model": "openai/gpt-4o-mini",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
            "service_tier": "priority",
        }
        plain_chunk = {key: value for key, value in tiered_chunk.items() if key != "service_tier"}

        assert handler.chunk_parser(tiered_chunk).model_dump().get("service_tier") == "priority"
        assert handler.chunk_parser(plain_chunk).model_dump().get("service_tier") is None

    def test_chunk_parser_raises_on_in_body_error_payload(self):
        """vLLM/sglang return HTTP 200 streams whose body carries the error,
        e.g. data: {"error": {..., "code": 400}}. chunk_parser must surface it
        as a provider error instead of parsing an empty chunk that silently
        ends the stream (https://github.com/BerriAI/litellm/issues/25492)."""
        from litellm.llms.openai.common_utils import OpenAIError

        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        error_chunk = {
            "error": {
                "object": "error",
                "message": "The model is not multimodal. Please remove image inputs.",
                "type": "BadRequestError",
                "param": None,
                "code": 400,
            }
        }

        with pytest.raises(OpenAIError) as excinfo:
            handler.chunk_parser(error_chunk)

        assert excinfo.value.status_code == 400
        assert "not multimodal" in excinfo.value.message

    def test_chunk_parser_error_payload_without_usable_code_maps_to_500(self):
        """OpenAI-style error payloads may carry a string code (e.g.
        "invalid_api_key") or none at all; those must map to 500, not crash."""
        from litellm.llms.openai.common_utils import OpenAIError

        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        with pytest.raises(OpenAIError) as excinfo:
            handler.chunk_parser(
                {"error": {"message": "engine crashed", "code": "server_error"}}
            )
        assert excinfo.value.status_code == 500
        assert "engine crashed" in excinfo.value.message

        with pytest.raises(OpenAIError) as excinfo:
            handler.chunk_parser({"error": "plain string error"})
        assert excinfo.value.status_code == 500
        assert "plain string error" in excinfo.value.message

        with pytest.raises(OpenAIError) as excinfo:
            handler.chunk_parser({"error": {"type": "overloaded", "code": 503}})
        assert excinfo.value.status_code == 503
        assert excinfo.value.message == '{"type": "overloaded", "code": 503}'

    def test_chunk_parser_tolerates_null_error_field(self):
        """A chunk that carries "error": null alongside real data must parse
        normally, not raise."""
        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        chunk = {
            "id": "gen-123",
            "created": 1234567890,
            "model": "openai/gpt-4o-mini",
            "object": "chat.completion.chunk",
            "error": None,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello"},
                    "finish_reason": None,
                }
            ],
        }

        result = handler.chunk_parser(chunk)
        assert result.choices[0].delta.content == "Hello"

    def test_chunk_parser_without_usage(self):
        """Test that chunk_parser works normally for chunks without usage."""
        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        chunk = {
            "id": "gen-123",
            "created": 1234567890,
            "model": "openai/gpt-4o-mini",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello"},
                    "finish_reason": None,
                }
            ],
        }

        result = handler.chunk_parser(chunk)

        assert result.id == "gen-123"
        assert result.choices[0].delta.content == "Hello"
        assert not hasattr(result, "usage") or result.usage is None

    def test_chunk_parser_maps_reasoning_to_reasoning_content(self):
        """
        Test that chunk_parser maps 'reasoning' field to 'reasoning_content'.

        Some OpenAI-compatible providers (e.g., GLM-5, hosted_vllm) return
        delta.reasoning, but LiteLLM expects delta.reasoning_content.

        Regression test for: Streaming responses with delta.reasoning field
        coming back empty when using openai/ or hosted_vllm/ providers.
        """
        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        # Simulate a chunk with reasoning field (as returned by GLM-5)
        chunk = {
            "id": "chatcmpl-8e3d624de9b12528",
            "object": "chat.completion.chunk",
            "created": 1771411455,
            "model": "glm-5",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "reasoning": "The capital of France",
                        "role": None,
                    },
                    "finish_reason": None,
                }
            ],
        }

        # Parse the chunk
        parsed_chunk = handler.chunk_parser(chunk)

        # Verify that reasoning was mapped to reasoning_content
        assert (
            parsed_chunk.choices[0].delta.reasoning_content == "The capital of France"
        )
        # Verify that the original 'reasoning' field was removed
        assert not hasattr(parsed_chunk.choices[0].delta, "reasoning")

    def test_chunk_parser_reasoning_field_not_present(self):
        """
        Test that chunks without reasoning field still work correctly.
        """
        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        # Simulate a chunk without reasoning field
        chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1769511767,
            "model": "gpt-4o",
            "choices": [
                {
                    "delta": {
                        "content": "Regular content",
                        "role": "assistant",
                    },
                    "finish_reason": None,
                    "index": 0,
                }
            ],
        }

        # Parse the chunk
        parsed_chunk = handler.chunk_parser(chunk)

        # Verify that content is present
        assert parsed_chunk.choices[0].delta.content == "Regular content"
        assert parsed_chunk.choices[0].delta.role == "assistant"
        # Verify that reasoning_content is not set (it should be deleted by Delta.__init__)
        assert not hasattr(parsed_chunk.choices[0].delta, "reasoning_content")

    def test_chunk_parser_without_id_field(self):
        """
        Test that chunk_parser works when chunk is missing the 'id' field.

        Some OpenAI-compatible providers (e.g., MiniMax) return streaming chunks
        without an 'id' field in certain cases. This should not raise KeyError.

        Regression test for: KeyError: 'id' when using MiniMax m2.5 model
        """
        handler = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        # Simulate a chunk without 'id' field (as returned by MiniMax)
        chunk = {
            "object": "chat.completion.chunk",
            "created": 1769511767,
            "model": "minimax/m2.5",
            "choices": [
                {
                    "delta": {
                        "content": "Hello",
                        "role": "assistant",
                    },
                    "finish_reason": None,
                    "index": 0,
                }
            ],
        }

        # Parse the chunk - should not raise KeyError
        parsed_chunk = handler.chunk_parser(chunk)

        # Verify that content is present and id was auto-generated
        assert parsed_chunk.choices[0].delta.content == "Hello"
        assert parsed_chunk.choices[0].delta.role == "assistant"
        # ModelResponseStream auto-generates an id when None is passed
        assert parsed_chunk.id is not None


class TestPromptCacheKeyIntegration:
    """Tests for prompt_cache_key support"""

    def test_prompt_cache_key_in_optional_params(self):
        """Test that 'prompt_cache_key' flows through get_optional_params for OpenAI models."""
        from litellm.utils import get_optional_params

        optional_params = get_optional_params(
            model="gpt-4.1-nano",
            custom_llm_provider="openai",
            prompt_cache_key="test-cache-key-123",
        )
        assert optional_params.get("prompt_cache_key") == "test-cache-key-123"


class TestPromptCacheParams:
    """Tests for prompt_cache_key and prompt_cache_retention support."""

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    def test_prompt_cache_key_in_supported_params(self):
        """Test that prompt_cache_key is in supported params for OpenAI models."""
        supported_params = self.config.get_supported_openai_params("gpt-4o")
        assert "prompt_cache_key" in supported_params

    def test_prompt_cache_retention_in_supported_params(self):
        """Test that prompt_cache_retention is in supported params for OpenAI models."""
        supported_params = self.config.get_supported_openai_params("gpt-4o")
        assert "prompt_cache_retention" in supported_params

    def test_prompt_cache_params_passed_through(self):
        """Test that prompt_cache_key and prompt_cache_retention are passed through by map_openai_params."""
        optional_params = self.config.map_openai_params(
            non_default_params={
                "prompt_cache_key": "my-cache-key",
                "prompt_cache_retention": "24h",
            },
            optional_params={},
            model="gpt-4o",
            drop_params=False,
        )
        assert optional_params.get("prompt_cache_key") == "my-cache-key"
        assert optional_params.get("prompt_cache_retention") == "24h"


class TestGPT5ReasoningEffortPreservation:
    """Tests for GPT-5 reasoning_effort dict preservation for Responses API."""

    def setup_method(self):
        self.config = OpenAIGPT5Config()

    def test_reasoning_effort_string_preserved(self):
        """Test that reasoning_effort as string is preserved."""
        non_default_params = {"reasoning_effort": "high"}
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.4",
            drop_params=False,
        )

        # String format should be preserved
        assert non_default_params.get("reasoning_effort") == "high"

    def test_reasoning_effort_dict_with_only_effort_normalized(self):
        """Test that reasoning_effort dict with only 'effort' key is normalized to string."""
        non_default_params = {"reasoning_effort": {"effort": "high"}}
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.4",
            drop_params=False,
        )

        # Dict with only 'effort' should be normalized to string
        assert non_default_params.get("reasoning_effort") == "high"

    def test_reasoning_effort_dict_with_summary_normalized(self):
        """Test that reasoning_effort dict with 'summary' is normalized for Chat Completions API.

        map_openai_params normalizes all dicts to string. Full dict is restored in main.py
        when routing to Responses API (test_gpt_5_4_responses_bridge_preserves_reasoning_summary_dict).
        """
        non_default_params = {
            "reasoning_effort": {"effort": "high", "summary": "detailed"}
        }
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.4",
            drop_params=False,
        )

        # Dict is normalized to string for Chat Completions API
        assert non_default_params.get("reasoning_effort") == "high"

    def test_reasoning_effort_dict_with_generate_summary_normalized(self):
        """Test that reasoning_effort dict with 'generate_summary' is normalized for Chat Completions API."""
        non_default_params = {
            "reasoning_effort": {"effort": "medium", "generate_summary": "auto"}
        }
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.4",
            drop_params=False,
        )

        # Dict is normalized to string for Chat Completions API
        assert non_default_params.get("reasoning_effort") == "medium"

    def test_reasoning_effort_dict_with_all_fields_normalized(self):
        """Test that reasoning_effort dict with all fields is normalized to effort string."""
        non_default_params = {
            "reasoning_effort": {
                "effort": "high",
                "summary": "detailed",
                "generate_summary": "concise",
            }
        }
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.4",
            drop_params=False,
        )

        # Dict is normalized to string for Chat Completions API
        assert non_default_params.get("reasoning_effort") == "high"

    def test_reasoning_effort_dict_xhigh_triggers_validation(self):
        """xhigh-dict: effective effort is extracted for model-support validation.

        When reasoning_effort={"effort": "xhigh", "summary": "detailed"} is passed to a model
        that doesn't support xhigh (e.g. gpt-5.1), the xhigh guard must fire.
        """
        import litellm

        non_default_params = {
            "reasoning_effort": {"effort": "xhigh", "summary": "detailed"}
        }
        optional_params = {}

        with pytest.raises(litellm.utils.UnsupportedParamsError):
            self.config.map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model="gpt-5.1",
                drop_params=False,
            )

    def test_reasoning_effort_dict_xhigh_dropped_when_requested(self):
        """xhigh-dict with drop_params=True: reasoning_effort is dropped."""
        non_default_params = {
            "reasoning_effort": {"effort": "xhigh", "summary": "detailed"}
        }
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.1",
            drop_params=True,
        )

        assert "reasoning_effort" not in non_default_params

    def test_reasoning_effort_dict_none_passed_through_for_gpt5_4_with_tools(self):
        """none-dict with tools on gpt-5.4: reasoning_effort is passed through (routing to Responses at completion level)."""
        tools = [
            {"type": "function", "function": {"name": "test", "description": "test"}}
        ]
        non_default_params = {
            "reasoning_effort": {"effort": "none", "summary": "detailed"},
            "tools": tools,
        }
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.4",
            drop_params=False,
        )

        # Normalized to "none", passed through; routing to Responses API happens at completion()
        assert non_default_params.get("reasoning_effort") == "none"
        assert non_default_params.get("tools") == tools

    def test_reasoning_effort_dict_none_treated_as_none_for_sampling(self):
        """none-dict: {"effort": "none", "summary": "detailed"} allows logprobs/top_p.

        effective_effort='none' is used for sampling guard; logprobs should be kept.
        Dict is normalized to "none" for Chat Completions API.
        """
        non_default_params = {
            "reasoning_effort": {"effort": "none", "summary": "detailed"},
            "logprobs": True,
        }
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.1",
            drop_params=False,
        )

        assert non_default_params.get("reasoning_effort") == "none"
        assert non_default_params.get("logprobs") is True

    def test_reasoning_effort_dict_none_allows_temperature(self):
        """none-dict: {"effort": "none", "summary": "detailed"} allows non-default temperature.

        effective_effort='none' is used for temperature guard. Dict is normalized to "none".
        """
        non_default_params = {
            "reasoning_effort": {"effort": "none", "summary": "detailed"},
            "temperature": 0.5,
        }
        optional_params = {}

        self.config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="gpt-5.1",
            drop_params=False,
        )

        assert optional_params.get("temperature") == 0.5
        assert non_default_params.get("reasoning_effort") == "none"


class _StoredSecrets(CustomSecretManager):
    def __init__(self, secrets: Mapping[str, str]) -> None:
        super().__init__(secret_manager_name="stored-secrets")
        self.secrets: Final = secrets

    async def async_read_secret(
        self, secret_name: str, optional_params: Mapping[str, object] | None = None, timeout: object = None
    ) -> str | None:
        return self.secrets.get(secret_name)

    def sync_read_secret(
        self, secret_name: str, optional_params: Mapping[str, object] | None = None, timeout: object = None
    ) -> str | None:
        return self.secrets.get(secret_name)


class TestCacheControlPreservationForCustomEndpoint:
    """
    Regression tests for https://github.com/BerriAI/litellm/issues/30319

    The AnthropicCacheControlHook injects cache_control when a user passes
    cache_control_injection_points, but the base OpenAIGPTConfig used to strip
    it unconditionally, making the feature a guaranteed no-op for the generic
    openai provider pointed at a cache_control-aware endpoint (a LiteLLM proxy,
    vLLM, an Anthropic-compatible gateway). cache_control must survive there
    while still being stripped for real api.openai.com.
    """

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    @pytest.fixture(autouse=True)
    def _clean_openai_base_env(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr(litellm, "api_base", None, raising=False)

    @staticmethod
    def _cache_controlled_messages():
        return [
            {
                "role": "system",
                "content": "You are helpful.",
                "cache_control": {"type": "ephemeral"},
            },
            {
                "role": "user",
                "content": "Hello",
                "cache_control": {"type": "ephemeral"},
            },
        ]

    def _transform(self, custom_llm_provider, api_base, optional_params=None):
        return self.config.transform_request(
            model="claude-sonnet-4",
            messages=self._cache_controlled_messages(),
            optional_params=optional_params or {},
            litellm_params={
                "custom_llm_provider": custom_llm_provider,
                "api_base": api_base,
            },
            headers={},
        )

    def test_predicate_openai_provider_custom_api_base_preserves(self):
        assert (
            self.config._should_preserve_cache_control_for_endpoint(
                "openai", "http://localhost:4000/v1"
            )
            is True
        )

    def test_predicate_real_openai_no_api_base_strips(self):
        assert (
            self.config._should_preserve_cache_control_for_endpoint("openai", None)
            is False
        )

    def test_predicate_explicit_openai_host_strips(self):
        assert (
            self.config._should_preserve_cache_control_for_endpoint(
                "openai", "https://api.openai.com/v1"
            )
            is False
        )

    def test_predicate_non_openai_provider_strips(self):
        assert (
            self.config._should_preserve_cache_control_for_endpoint(
                "deepseek", "https://api.deepseek.com"
            )
            is False
        )

    def test_predicate_resolves_openai_base_url_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:4000/v1")
        assert (
            self.config._should_preserve_cache_control_for_endpoint("openai", None)
            is True
        )

    def test_predicate_resolves_openai_api_base_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:4000/v1")
        assert (
            self.config._should_preserve_cache_control_for_endpoint("openai", None)
            is True
        )

    def test_predicate_lookalike_host_is_not_treated_as_openai(self):
        assert (
            self.config._should_preserve_cache_control_for_endpoint(
                "openai", "https://api.openai.com.evil.example/v1"
            )
            is True
        )

    def test_predicate_openai_subdomain_strips(self):
        assert (
            self.config._should_preserve_cache_control_for_endpoint(
                "openai", "https://eu.api.openai.com/v1"
            )
            is False
        )

    def test_transform_request_preserves_for_custom_api_base(self):
        body = self._transform("openai", "http://localhost:4000/v1")
        assert all("cache_control" in m for m in body["messages"])

    def test_transform_request_strips_for_real_openai(self):
        body = self._transform("openai", None)
        assert all("cache_control" not in m for m in body["messages"])

    @pytest.mark.parametrize("model", ["claude-sonnet-4", "gpt-5.6"])
    @pytest.mark.parametrize("secret_name", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
    def test_transform_request_preserves_for_custom_api_base_kept_in_a_secret_manager(
        self, monkeypatch, model, secret_name
    ):
        monkeypatch.setattr(litellm, "secret_manager_client", _StoredSecrets({secret_name: "http://localhost:4000/v1"}))
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
        monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
        config = ProviderConfigManager.get_provider_chat_config(model=model, provider=LlmProviders.OPENAI)

        body = config.transform_request(
            model=model,
            messages=self._cache_controlled_messages(),
            optional_params={},
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )

        assert body["messages"] == self._cache_controlled_messages()

    def test_transform_request_strips_for_non_openai_provider(self):
        body = self._transform("fireworks_ai", "https://api.fireworks.ai/inference/v1")
        assert all("cache_control" not in m for m in body["messages"])

    def test_transform_request_preserves_tool_cache_control(self):
        tools = [
            {
                "type": "function",
                "function": {"name": "f", "parameters": {}},
                "cache_control": {"type": "ephemeral"},
            }
        ]
        body = self._transform(
            "openai", "http://localhost:4000/v1", optional_params={"tools": tools}
        )
        assert "cache_control" in body["tools"][0]

    @pytest.mark.asyncio
    async def test_async_transform_request_preserves_for_custom_api_base(self):
        body = await self.config.async_transform_request(
            model="claude-sonnet-4",
            messages=self._cache_controlled_messages(),
            optional_params={},
            litellm_params={
                "custom_llm_provider": "openai",
                "api_base": "http://localhost:4000/v1",
            },
            headers={},
        )
        assert all("cache_control" in m for m in body["messages"])

    @pytest.mark.asyncio
    async def test_async_transform_request_strips_for_real_openai(self):
        body = await self.config.async_transform_request(
            model="gpt-4o",
            messages=self._cache_controlled_messages(),
            optional_params={},
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )
        assert all("cache_control" not in m for m in body["messages"])


_EPHEMERAL: Final[dict[str, str]] = {"type": "ephemeral"}
_EXPLICIT: Final[dict[str, str]] = {"mode": "explicit"}
_LOOKUP_TOOL: Final[dict[str, object]] = {"type": "function", "function": {"name": "lookup", "parameters": {}}}


def _text(value: str) -> dict[str, object]:
    return {"type": "text", "text": value}


def _marked(part: dict[str, object], mark: dict[str, str] = _EPHEMERAL) -> dict[str, object]:
    return {**part, "cache_control": mark}


def _breakpoint(part: dict[str, object]) -> dict[str, object]:
    return {**part, "prompt_cache_breakpoint": _EXPLICIT}


class TestCacheControlAsPromptCacheBreakpoint:
    """
    A deployment that reads OpenAI's prompt_cache_breakpoint (gpt-5.6+ on api.openai.com,
    or one opted in through prompt_cache_options) gets each Anthropic cache_control mark
    rewritten on the same part instead of stripped, so the cache the caller asked for is
    still written. Every other endpoint keeps or strips the marks exactly as before.
    """

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    @pytest.fixture(autouse=True)
    def _clean_openai_base_env(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr(litellm, "api_base", None, raising=False)

    @staticmethod
    def _marked_messages() -> list[dict[str, object]]:
        return [
            {"role": "system", "content": [_text("Answer briefly"), _marked(_text("Stable rules"))]},
            {
                "role": "user",
                "content": [
                    _marked(_text("Describe this"), {"type": "ephemeral", "ttl": "1h"}),
                    _marked({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
                    _text("and nothing else"),
                ],
            },
            {"role": "assistant", "content": [_marked(_text("earlier answer"))]},
            {"role": "user", "content": "and again"},
        ]

    @staticmethod
    def _rewritten_messages() -> list[dict[str, object]]:
        return [
            {"role": "system", "content": [_text("Answer briefly"), _breakpoint(_text("Stable rules"))]},
            {
                "role": "user",
                "content": [
                    _breakpoint(_text("Describe this")),
                    _breakpoint({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
                    _text("and nothing else"),
                ],
            },
            {"role": "assistant", "content": [_text("earlier answer")]},
            {"role": "user", "content": "and again"},
        ]

    def _transform(
        self,
        model: str,
        messages: list[dict[str, object]],
        *,
        custom_llm_provider: str = "openai",
        api_base: str | None = None,
        optional_params: dict[str, object] | None = None,
    ) -> dict[str, object]:
        return self.config.transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params or {},
            litellm_params={"custom_llm_provider": custom_llm_provider, "api_base": api_base},
            headers={},
        )

    def test_gpt_5_6_rewrites_system_and_user_marks_and_drops_the_assistant_mark(self):
        body = self._transform("gpt-5.6", self._marked_messages())
        assert body["messages"] == self._rewritten_messages()

    @pytest.mark.asyncio
    async def test_async_gpt_5_6_rewrites_the_same_way(self):
        body = await self.config.async_transform_request(
            model="gpt-5.6",
            messages=self._marked_messages(),
            optional_params={},
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )
        assert body["messages"] == self._rewritten_messages()

    def test_gpt_5_6_turns_a_marked_string_message_into_one_marked_text_part(self):
        messages: list[dict[str, object]] = [
            {"role": "system", "content": "You are helpful.", "cache_control": _EPHEMERAL},
            {"role": "user", "content": "Hello", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            {"role": "user", "content": "unmarked"},
        ]
        body = self._transform("gpt-5.6", messages)
        assert body["messages"] == [
            {"role": "system", "content": [_breakpoint(_text("You are helpful."))]},
            {"role": "user", "content": [_breakpoint(_text("Hello"))]},
            {"role": "user", "content": "unmarked"},
        ]

    def test_gpt_5_6_message_level_mark_on_list_content_marks_the_last_part(self):
        messages: list[dict[str, object]] = [
            {"role": "user", "content": [_text("first"), _text("last")], "cache_control": _EPHEMERAL},
        ]
        body = self._transform("gpt-5.6", messages)
        assert body["messages"] == [{"role": "user", "content": [_text("first"), _breakpoint(_text("last"))]}]

    def test_gpt_5_6_marked_message_with_null_content_still_goes_out_with_the_mark_stripped(self):
        messages: list[dict[str, object]] = [
            {"role": "user", "content": None, "cache_control": _EPHEMERAL},
            {"role": "user", "content": "Hello"},
        ]
        body = self._transform("gpt-5.6", messages)
        assert body["messages"] == [{"role": "user", "content": None}, {"role": "user", "content": "Hello"}]

    def test_gpt_5_6_keeps_the_mark_on_a_tool_message_and_drops_the_tool_definition_mark(self):
        messages: list[dict[str, object]] = [
            {"role": "user", "content": "look it up"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": [_marked(_text("found it"))]},
            {"role": "tool", "tool_call_id": "call_1", "content": "found it again", "cache_control": _EPHEMERAL},
        ]
        body = self._transform("gpt-5.6", messages, optional_params={"tools": [_marked(dict(_LOOKUP_TOOL))]})
        assert body["messages"][2:] == [
            {"role": "tool", "tool_call_id": "call_1", "content": [_breakpoint(_text("found it"))]},
            {"role": "tool", "tool_call_id": "call_1", "content": [_breakpoint(_text("found it again"))]},
        ], "a breakpoint on a tool message part writes the cache on live gpt-5.6 Chat Completions (2026-10-12)"
        assert body["tools"] == [_LOOKUP_TOOL]

    def test_gpt_4o_on_openai_still_strips_every_mark(self):
        body = self._transform(
            "gpt-4o", self._marked_messages(), optional_params={"tools": [_marked(dict(_LOOKUP_TOOL))]}
        )
        assert body["messages"] == [
            {"role": "system", "content": [_text("Answer briefly"), _text("Stable rules")]},
            {
                "role": "user",
                "content": [
                    _text("Describe this"),
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    _text("and nothing else"),
                ],
            },
            {"role": "assistant", "content": [_text("earlier answer")]},
            {"role": "user", "content": "and again"},
        ]
        assert body["tools"] == [_LOOKUP_TOOL]

    def test_custom_api_base_without_opt_in_keeps_cache_control_untouched(self):
        body = self._transform("gpt-5.6", self._marked_messages(), api_base="http://localhost:4000/v1")
        assert body["messages"] == self._marked_messages()

    def test_custom_api_base_opted_in_through_prompt_cache_options_rewrites(self):
        body = self._transform(
            "gpt-5.6",
            self._marked_messages(),
            api_base="http://localhost:4000/v1",
            optional_params={"extra_body": {"prompt_cache_options": {"mode": "explicit"}}},
        )
        assert body["messages"] == self._rewritten_messages()
        assert body["extra_body"] == {"prompt_cache_options": {"mode": "explicit"}}

    def test_non_openai_provider_still_strips(self):
        body = self._transform(
            "gpt-5.6",
            self._marked_messages(),
            custom_llm_provider="fireworks_ai",
            api_base="https://api.fireworks.ai/inference/v1",
        )
        assert body["messages"] == [
            {"role": "system", "content": [_text("Answer briefly"), _text("Stable rules")]},
            {
                "role": "user",
                "content": [
                    _text("Describe this"),
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    _text("and nothing else"),
                ],
            },
            {"role": "assistant", "content": [_text("earlier answer")]},
            {"role": "user", "content": "and again"},
        ]


class TestToolChoiceWithoutToolsDropped:
    def setup_method(self):
        self.config = OpenAIGPTConfig()

    @staticmethod
    def _pi_compact_summarization_messages():
        return [
            {
                "role": "system",
                "content": "You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<conversation>\n[User]: Reply with exactly: ok-1\n\n[Assistant]: ok-1\n</conversation>\n\nThe messages above are a conversation to summarize.",
                    }
                ],
            },
        ]

    def _transform(self, optional_params, config=None, model="gpt-5.6-sol"):
        return (config or self.config).transform_request(
            model=model,
            messages=self._pi_compact_summarization_messages(),
            optional_params=optional_params,
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )

    def test_pi_compact_shape_drops_tool_choice_none_without_tools(self):
        body = self._transform(
            {
                "stream": True,
                "stream_options": {"include_usage": True},
                "store": False,
                "max_completion_tokens": 13107,
                "tool_choice": "none",
            }
        )
        assert "tool_choice" not in body
        assert "tools" not in body
        assert body["model"] == "gpt-5.6-sol"
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert body["store"] is False
        assert body["max_completion_tokens"] == 13107

    def test_drops_tool_choice_auto_without_tools(self):
        body = self._transform({"tool_choice": "auto"})
        assert "tool_choice" not in body

    def test_drops_named_function_tool_choice_without_tools(self):
        body = self._transform(
            {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
        )
        assert "tool_choice" not in body

    def test_drops_tool_choice_but_keeps_empty_tools_array(self):
        body = self._transform({"tools": [], "tool_choice": "none"})
        assert "tool_choice" not in body
        assert body["tools"] == []

    def test_gpt5_config_drops_tool_choice_without_tools(self):
        body = self._transform({"tool_choice": "none"}, config=OpenAIGPT5Config())
        assert "tool_choice" not in body

    @pytest.mark.parametrize(
        "tool_choice",
        [
            "none",
            "auto",
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ],
    )
    def test_preserves_tool_choice_when_tools_present(self, tool_choice):
        tools = [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {}},
            }
        ]
        body = self._transform({"tools": tools, "tool_choice": tool_choice})
        assert body["tool_choice"] == tool_choice
        assert body["tools"] == tools

    def test_preserves_tool_choice_with_legacy_functions(self):
        functions = [{"name": "get_weather", "parameters": {}}]
        body = self._transform({"functions": functions, "tool_choice": "auto"})
        assert body["tool_choice"] == "auto"
        assert body["functions"] == functions

    def test_preserves_function_call_without_functions(self):
        body = self._transform({"function_call": "none"})
        assert body["function_call"] == "none"

    @pytest.mark.asyncio
    async def test_async_transform_drops_tool_choice_without_tools(self):
        body = await self.config.async_transform_request(
            model="gpt-5.6-sol",
            messages=self._pi_compact_summarization_messages(),
            optional_params={"stream": True, "tool_choice": "none"},
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )
        assert "tool_choice" not in body

    @pytest.mark.asyncio
    async def test_async_transform_preserves_tool_choice_when_tools_present(self):
        tools = [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {}},
            }
        ]
        body = await self.config.async_transform_request(
            model="gpt-5.6-sol",
            messages=self._pi_compact_summarization_messages(),
            optional_params={"tools": tools, "tool_choice": "auto"},
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )
        assert body["tool_choice"] == "auto"
        assert body["tools"] == tools


_OPENAI_CHAT_REPLY: Final = {
    "id": "chatcmpl-media",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "seen"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("tool_result", [False, True])
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
async def test_openai_media_download_preserves_supported_chat_fields(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, sync_mode: bool, tool_result: bool
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    pdf_url: Final = "https://files.example.test/pdf-url-download.pdf"
    pdf_content: Final = b"%PDF-1.7\nmock-pdf"
    image_url: Final = "data:image/png;base64,aW1hZ2U="
    in_memory_cache.delete_cache(pdf_url)
    download: Final = respx_mock.get(pdf_url).mock(
        return_value=Response(200, headers={"content-type": "application/pdf"}, content=pdf_content)
    )
    chat: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    text_part: Final = {"type": "text", "text": "What is the first page of the PDF?"}
    audio_part: Final = {"type": "input_audio", "input_audio": {"data": "YXVkaW8=", "format": "wav"}}
    media_parts: Final = [
        {"type": "file", "file": {
            "file_id": pdf_url, "format": "application/pdf", "detail": "high", "video_metadata": {"fps": 2},
        }},
        {"type": "image_url", "image_url": {
            "url": image_url, "format": "image/png", "detail": "high", "video_metadata": {"fps": 2},
        }},
        audio_part,
    ]
    tool_call: Final = {
        "role": "assistant",
        "tool_calls": [{"id": "call_asset", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
    }
    messages: Final = (
        [tool_call, {"role": "tool", "tool_call_id": "call_asset", "content": [text_part, *media_parts]}]
        if tool_result else [{"role": "user", "content": [text_part, *media_parts]}]
    )
    if sync_mode:
        litellm.completion(model="gpt-4o", messages=messages, api_key="sk-openai-test")
    else:
        await litellm.acompletion(model="gpt-4o", messages=messages, api_key="sk-openai-test")

    assert download.call_count == 1
    expected_content: Final = [
        {"type": "text", "text": TOOL_RESULT_MEDIA_BOUNDARY} if tool_result else text_part,
        {
            "type": "file",
            "file": {
                "file_data": f"data:application/pdf;base64,{base64.b64encode(pdf_content).decode('utf-8')}",
                "filename": "my_file.pdf",
            },
        },
        {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
        audio_part,
    ]
    expected_messages: Final = (
        [tool_call, {"role": "tool", "tool_call_id": "call_asset", "content": [text_part]},
         {"role": "user", "content": expected_content}]
        if tool_result else [{"role": "user", "content": expected_content}]
    )
    assert json.loads(chat.calls[0].request.content)["messages"] == expected_messages



_PDF_BYTES: Final = b"%PDF-1.7\nmock-pdf"
_PDF_DATA_URL: Final = f"data:application/pdf;base64,{base64.b64encode(_PDF_BYTES).decode('utf-8')}"
_DOWNLOADED_PDF_PART: Final = {"type": "file", "file": {"file_data": _PDF_DATA_URL, "filename": "my_file.pdf"}}


def _pdf_url_part(url: str) -> dict[str, object]:
    return {"type": "file", "file": {"file_id": url}}


async def _serve_pdf_to_async_clients_only(request: Request) -> Response:
    return Response(200, headers={"content-type": "application/pdf"}, content=_PDF_BYTES)


def _tool_result_messages(*content: object) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "read the report"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "fetch_report", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": list(content)},
    ]


@pytest.fixture
def pdf_urls_reachable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


_SUMMARIZE: Final = {"type": "text", "text": "Summarize the report."}
_UPLOADED_FILE_PART: Final = {"type": "file", "file": {"file_id": "file-uploaded"}}
_ONCE_URL: Final = "https://files.example.test/download-once.pdf"


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "expected_messages"),
    [
        pytest.param(
            [{"role": "user", "content": [_SUMMARIZE, _UPLOADED_FILE_PART, _pdf_url_part(_ONCE_URL)]}],
            [{"role": "user", "content": [_SUMMARIZE, _UPLOADED_FILE_PART, _DOWNLOADED_PDF_PART]}],
            id="user_message",
        ),
        pytest.param(
            _tool_result_messages(_SUMMARIZE, _pdf_url_part(_ONCE_URL)),
            [
                *_tool_result_messages(_SUMMARIZE)[:2],
                {"role": "tool", "tool_call_id": "call_1", "content": [_SUMMARIZE]},
                {"role": "user", "content": [{"type": "text", "text": TOOL_RESULT_MEDIA_BOUNDARY}, _DOWNLOADED_PDF_PART]},
            ],
            id="tool_result",
        ),
    ],
)
async def test_async_transform_request_downloads_a_pdf_url_once_with_the_async_client(
    respx_mock: respx.MockRouter, messages: list[dict[str, object]], expected_messages: list[dict[str, object]]
) -> None:
    in_memory_cache.delete_cache(_ONCE_URL)
    download: Final = respx_mock.get(_ONCE_URL).mock(side_effect=_serve_pdf_to_async_clients_only)

    request: Final = await OpenAIGPTConfig().async_transform_request(
        model="gpt-4.1",
        messages=copy.deepcopy(messages),
        optional_params={},
        litellm_params={"custom_llm_provider": "openai"},
        headers={},
    )

    assert download.call_count == 1
    assert request["messages"] == expected_messages


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
async def test_async_transform_request_downloads_a_pdf_too_large_for_the_url_cache_once(
    respx_mock: respx.MockRouter,
) -> None:
    pdf_url: Final = "https://files.example.test/too-large-to-cache.pdf"
    large_pdf: Final = _PDF_BYTES + b"0" * in_memory_cache.max_size_per_item * 1024

    async def serve_large_pdf_to_async_clients_only(request: Request) -> Response:
        return Response(200, headers={"content-type": "application/pdf"}, content=large_pdf)

    download: Final = respx_mock.get(pdf_url).mock(side_effect=serve_large_pdf_to_async_clients_only)

    request: Final = await OpenAIGPTConfig().async_transform_request(
        model="gpt-4.1",
        messages=[{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(pdf_url)]}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert download.call_count == 1
    assert request["messages"][0]["content"][1]["file"] == {
        "file_data": f"data:application/pdf;base64,{base64.b64encode(large_pdf).decode('utf-8')}",
        "filename": "my_file.pdf",
    }


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
async def test_async_transform_request_downloads_pdf_urls_one_at_a_time_for_a_host_that_refuses_bursts(
    respx_mock: respx.MockRouter,
) -> None:
    pdf_urls: Final = tuple(f"https://files.example.test/in-turn-{index}.pdf" for index in range(3))
    for pdf_url in pdf_urls:
        in_memory_cache.delete_cache(pdf_url)
    download_running: Final = asyncio.Lock()

    async def refuse_a_second_download_at_once(request: Request) -> Response:
        if download_running.locked():
            return Response(429)
        async with download_running:
            await asyncio.sleep(0.05)
            return await _serve_pdf_to_async_clients_only(request)

    downloads: Final = respx_mock.route(method="GET", host="files.example.test").mock(
        side_effect=refuse_a_second_download_at_once
    )

    request: Final = await OpenAIGPTConfig().async_transform_request(
        model="gpt-4.1",
        messages=[{"role": "user", "content": [_SUMMARIZE, *map(_pdf_url_part, pdf_urls)]}],
        optional_params={},
        litellm_params={"custom_llm_provider": "openai"},
        headers={},
    )

    assert request["messages"] == [{"role": "user", "content": [_SUMMARIZE, *[_DOWNLOADED_PDF_PART] * 3]}]
    assert downloads.call_count == len(pdf_urls)


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
async def test_streamed_completion_downloads_its_pdf_url_with_the_async_client(respx_mock: respx.MockRouter) -> None:
    pdf_url: Final = "https://files.example.test/streamed.pdf"
    in_memory_cache.delete_cache(pdf_url)
    download: Final = respx_mock.get(pdf_url).mock(side_effect=_serve_pdf_to_async_clients_only)
    chunk: Final = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4.1",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "seen"}, "finish_reason": "stop"}],
    }
    chat: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
        )
    )

    stream: Final = await litellm.acompletion(
        model="gpt-4.1",
        messages=[{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(pdf_url)]}],
        api_key="sk-openai-test",
        stream=True,
    )
    text: Final = "".join([part.choices[0].delta.content or "" async for part in stream])

    assert text == "seen"
    assert download.call_count == 1
    assert json.loads(chat.calls[0].request.content)["messages"] == [
        {"role": "user", "content": [_SUMMARIZE, _DOWNLOADED_PDF_PART]}
    ]


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unreadable_part", "error"),
    [
        pytest.param(
            {"type": "file", "file": None},
            "Content block has type='file' but is missing the required 'file' field",
            id="file_part_without_its_file",
        ),
        pytest.param(
            {"type": "file", "file": "file-uploaded"}, "has no attribute 'items'", id="file_that_is_not_an_object"
        ),
        pytest.param(
            {"type": "file", "file": {"file_id": 123}}, "has no attribute 'startswith'", id="file_id_not_a_string"
        ),
        pytest.param("Summarize the report.", "has no attribute 'get'", id="part_that_is_not_an_object"),
    ],
)
async def test_async_transform_request_rejects_an_unreadable_part_like_the_sync_transform_before_a_later_pdf_url(
    respx_mock: respx.MockRouter, unreadable_part: object, error: str
) -> None:
    pdf_url: Final = "https://files.example.test/after-a-broken-part.pdf"
    in_memory_cache.delete_cache(pdf_url)
    download: Final = respx_mock.get(pdf_url).mock(return_value=Response(200, content=b"%PDF-1.4"))
    messages: Final = [{"role": "user", "content": [_SUMMARIZE, unreadable_part, _pdf_url_part(pdf_url)]}]

    with pytest.raises((litellm.BadRequestError, AttributeError), match=error) as sync_error:
        OpenAIGPTConfig().transform_request(
            model="gpt-4.1", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
        )
    with pytest.raises(type(sync_error.value), match=error):
        await OpenAIGPTConfig().async_transform_request(
            model="gpt-4.1",
            messages=copy.deepcopy(messages),
            optional_params={},
            litellm_params={"custom_llm_provider": "openai"},
            headers={},
        )

    assert not download.called


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [OpenAIGPTConfig(), DeepInfraConfig()], ids=["openai", "deepinfra"])
async def test_async_transform_request_sends_a_plain_string_tool_result_part_like_the_sync_transform(
    config: OpenAIGPTConfig,
) -> None:
    messages: Final = _tool_result_messages("plain string result")

    request: Final = await config.async_transform_request(
        model="test-model", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
    )

    assert request == config.transform_request(
        model="test-model", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
    )


def _json_provider_config(special_handling: dict[str, bool]) -> OpenAIGPTConfig:
    provider: Final = SimpleProviderConfig(
        "test-json-provider",
        {
            "base_url": "https://json-provider.example.test/v1",
            "api_key_env": "TEST_JSON_PROVIDER_API_KEY",
            "special_handling": special_handling,
        },
    )
    return create_config_class(provider)()


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(SambanovaConfig(), id="sambanova"),
        pytest.param(HerokuChatConfig(), id="heroku"),
        pytest.param(DockerModelRunnerChatConfig(), id="docker_model_runner"),
        pytest.param(_json_provider_config({"convert_content_list_to_string": True}), id="json_provider"),
        pytest.param(DeepSeekChatConfig(), id="deepseek"),
    ],
)
async def test_async_transform_request_does_not_download_a_pdf_url_for_a_provider_that_sends_only_text(
    respx_mock: respx.MockRouter, config: OpenAIGPTConfig
) -> None:
    pdf_url: Final = "https://files.example.test/dropped.pdf"
    in_memory_cache.delete_cache(pdf_url)
    download: Final = respx_mock.get(pdf_url).mock(side_effect=_serve_pdf_to_async_clients_only)

    request: Final = await config.async_transform_request(
        model="test-model",
        messages=[{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(pdf_url)]}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert download.call_count == 0
    assert request["messages"] == [{"role": "user", "content": "Summarize the report."}]


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "messages", "expected_messages"),
    [
        pytest.param(
            HerokuChatConfig(),
            [{"role": "user", "content": [_pdf_url_part(_ONCE_URL)]}],
            [{"role": "user", "content": [_DOWNLOADED_PDF_PART]}],
            id="pdf_only_message_for_a_provider_that_sends_only_text",
        ),
    ],
)
async def test_async_transform_request_downloads_a_pdf_the_sync_transform_reaches_off_the_event_loop(
    respx_mock: respx.MockRouter,
    config: OpenAIGPTConfig,
    messages: list[dict[str, object]],
    expected_messages: list[dict[str, object]],
) -> None:
    in_memory_cache.delete_cache(_ONCE_URL)
    event_loop_thread: Final = threading.get_ident()

    def serve_pdf_off_the_event_loop_only(request: Request) -> Response:
        if threading.get_ident() == event_loop_thread:
            return Response(503)
        return Response(200, headers={"content-type": "application/pdf"}, content=_PDF_BYTES)

    respx_mock.get(_ONCE_URL).mock(side_effect=serve_pdf_off_the_event_loop_only)

    request: Final = await config.async_transform_request(
        model="test-model-without-system-messages",
        messages=copy.deepcopy(messages),
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["messages"] == expected_messages


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
async def test_async_transform_request_downloads_a_system_pdf_with_the_async_client_for_a_model_without_system_messages(
    respx_mock: respx.MockRouter,
) -> None:
    in_memory_cache.delete_cache(_ONCE_URL)
    download: Final = respx_mock.get(_ONCE_URL).mock(side_effect=_serve_pdf_to_async_clients_only)

    request: Final = await OpenAIOSeriesConfig().async_transform_request(
        model="test-model-without-system-messages",
        messages=[{"role": "system", "content": [_pdf_url_part(_ONCE_URL)]}, {"role": "user", "content": [_SUMMARIZE]}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert download.call_count == 1
    assert request["messages"] == [
        {"role": "user", "content": [_DOWNLOADED_PDF_PART]},
        {"role": "user", "content": [_SUMMARIZE]},
    ]


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
async def test_async_transform_request_downloads_a_pdf_url_with_the_async_client_for_a_json_provider_that_keeps_lists(
    respx_mock: respx.MockRouter,
) -> None:
    in_memory_cache.delete_cache(_ONCE_URL)
    respx_mock.get(_ONCE_URL).mock(side_effect=_serve_pdf_to_async_clients_only)

    request: Final = await _json_provider_config({}).async_transform_request(
        model="test-model",
        messages=[{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(_ONCE_URL)]}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["messages"] == [{"role": "user", "content": [_SUMMARIZE, _DOWNLOADED_PDF_PART]}]


def _serve_pdf(request: Request) -> Response:
    return Response(200, headers={"content-type": "application/pdf"}, content=_PDF_BYTES)


def _answer_not_found(request: Request) -> Response:
    return Response(404)


def _answer_too_many_requests(request: Request) -> Response:
    return Response(429)


def _refuse_connection(request: Request) -> Response:
    raise httpx.ConnectError("connection refused", request=request)


_PARITY_URL: Final = "https://files.example.test/parity.pdf"


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(_PARITY_URL)]}], id="user_message"),
        pytest.param(
            [
                {
                    "role": "user",
                    "content": [_SUMMARIZE, {"type": "file", "file": {"file_id": _PARITY_URL, "filename": "report.pdf"}}],
                }
            ],
            id="named_file",
        ),
        pytest.param(_tool_result_messages(_SUMMARIZE, _pdf_url_part(_PARITY_URL)), id="tool_result"),
        pytest.param(
            [
                {"role": "system", "content": [_pdf_url_part(_PARITY_URL)]},
                {"role": "user", "content": [_SUMMARIZE]},
                {"role": "assistant", "content": [_pdf_url_part(_PARITY_URL)]},
                {"role": "user", "content": "Go on."},
            ],
            id="system_and_assistant_messages",
        ),
    ],
)
@pytest.mark.parametrize(
    ("config", "model"),
    [
        pytest.param(OpenAIGPTConfig(), "gpt-4.1", id="openai"),
        pytest.param(AmazonBedrockRuntimeChatCompletionsConfig(), "us.xai.grok-4.6", id="bedrock_chat_completions"),
        pytest.param(VertexGemmaConfig(), "gemma-3-27b-it", id="vertex_gemma"),
    ],
)
async def test_async_transform_request_matches_the_sync_request_downloads_and_callers_messages(
    respx_mock: respx.MockRouter, messages: list[dict[str, object]], config: OpenAIGPTConfig, model: str
) -> None:
    download: Final = respx_mock.get(_PARITY_URL).mock(side_effect=_serve_pdf)
    sync_messages: Final = copy.deepcopy(messages)
    async_messages: Final = copy.deepcopy(messages)

    in_memory_cache.delete_cache(_PARITY_URL)
    sync_request: Final = config.transform_request(
        model=model, messages=sync_messages, optional_params={}, litellm_params={}, headers={}
    )
    sync_downloads: Final = download.call_count
    in_memory_cache.delete_cache(_PARITY_URL)
    async_request: Final = await config.async_transform_request(
        model=model, messages=async_messages, optional_params={}, litellm_params={}, headers={}
    )

    assert async_request == sync_request
    assert async_messages == sync_messages
    assert download.call_count - sync_downloads == sync_downloads


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dead_url_answer",
    [
        pytest.param(_answer_not_found, id="not_found"),
        pytest.param(_answer_too_many_requests, id="rate_limited"),
        pytest.param(_refuse_connection, id="refused"),
    ],
)
async def test_async_transform_request_fails_a_dead_pdf_url_with_the_sync_error_and_download_count(
    respx_mock: respx.MockRouter, dead_url_answer: Callable[[Request], Response]
) -> None:
    healthy_url: Final = "https://files.example.test/healthy.pdf"
    dead_url: Final = "https://files.example.test/dead.pdf"
    healthy: Final = respx_mock.get(healthy_url).mock(side_effect=_serve_pdf)
    dead: Final = respx_mock.get(dead_url).mock(side_effect=dead_url_answer)
    messages: Final = [{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(healthy_url), _pdf_url_part(dead_url)]}]

    in_memory_cache.delete_cache(healthy_url)
    with pytest.raises(litellm.ImageFetchError) as sync_error:
        OpenAIGPTConfig().transform_request(
            model="gpt-4.1", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
        )
    sync_downloads: Final = healthy.call_count + dead.call_count
    in_memory_cache.delete_cache(healthy_url)
    with pytest.raises(litellm.ImageFetchError) as async_error:
        await OpenAIGPTConfig().async_transform_request(
            model="gpt-4.1", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
        )

    assert str(async_error.value) == str(sync_error.value)
    assert healthy.call_count + dead.call_count - sync_downloads == sync_downloads


_DEAD_URL: Final = "https://files.example.test/dead-first.pdf"
_AFTER_DEAD_URL: Final = "https://files.example.test/after-dead.pdf"
_WWW_FILE_ID: Final = "www.files.example.test/no-scheme.pdf"


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "model", "messages"),
    [
        pytest.param(
            OpenAIGPTConfig(),
            "gpt-4.1",
            [{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(_DEAD_URL), _pdf_url_part(_AFTER_DEAD_URL)]}],
            id="dead_url",
        ),
        pytest.param(
            OpenAIGPTConfig(),
            "gpt-4.1",
            [{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(_WWW_FILE_ID), _pdf_url_part(_AFTER_DEAD_URL)]}],
            id="www_file_id",
        ),
        pytest.param(
            OpenAIOSeriesConfig(),
            "test-model-without-system-messages",
            [
                {"role": "system", "content": [_pdf_url_part(_DEAD_URL)]},
                {"role": "user", "content": [_SUMMARIZE, _pdf_url_part(_AFTER_DEAD_URL)]},
            ],
            id="system_message_for_a_model_without_system_messages",
        ),
    ],
)
async def test_async_transform_request_fails_a_dead_pdf_url_without_downloading_the_pdf_urls_after_it(
    respx_mock: respx.MockRouter, config: OpenAIGPTConfig, model: str, messages: list[dict[str, object]]
) -> None:
    in_memory_cache.delete_cache(_AFTER_DEAD_URL)
    respx_mock.get(_DEAD_URL).mock(return_value=Response(404))
    later: Final = respx_mock.get(_AFTER_DEAD_URL).mock(side_effect=_serve_pdf_to_async_clients_only)

    with pytest.raises(litellm.ImageFetchError):
        await config.async_transform_request(
            model=model, messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
        )
    await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()})), timeout=5)

    assert later.call_count == 0


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_async_transform_request_downloads_a_moved_system_pdf_first_when_system_messages_go_first(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "openai_system_messages_first", True)
    in_memory_cache.delete_cache(_AFTER_DEAD_URL)
    respx_mock.get(_DEAD_URL).mock(return_value=Response(404))
    later: Final = respx_mock.get(_AFTER_DEAD_URL).mock(side_effect=_serve_pdf_to_async_clients_only)

    with pytest.raises(litellm.ImageFetchError):
        await OpenAIOSeriesConfig().async_transform_request(
            model="test-model-without-system-messages",
            messages=[
                {"role": "user", "content": [_SUMMARIZE, _pdf_url_part(_AFTER_DEAD_URL)]},
                {"role": "system", "content": [_pdf_url_part(_DEAD_URL)]},
            ],
            optional_params={},
            litellm_params={"custom_llm_provider": "openai"},
            headers={},
        )

    assert later.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["system", "assistant", "developer"])
@pytest.mark.parametrize("part_type", [pytest.param(["text"], id="list"), pytest.param({"kind": "text"}, id="dict")])
async def test_async_transform_request_passes_a_part_with_a_non_string_type_through_like_the_sync_request(
    role: str, part_type: object
) -> None:
    messages: Final = [
        {"role": role, "content": [{"type": part_type, "text": "Answer briefly."}]},
        {"role": "user", "content": "hi"},
    ]

    sync_request: Final = OpenAIGPTConfig().transform_request(
        model="gpt-4.1", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
    )
    async_request: Final = await OpenAIGPTConfig().async_transform_request(
        model="gpt-4.1", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
    )

    assert async_request == sync_request


@pytest.mark.usefixtures("pdf_urls_reachable")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
async def test_a_pdf_url_that_failed_in_an_async_request_downloads_again_in_a_later_request_of_the_same_task(
    respx_mock: respx.MockRouter,
) -> None:
    in_memory_cache.delete_cache(_ONCE_URL)
    respx_mock.get(_ONCE_URL).mock(side_effect=[Response(404), _serve_pdf(Request("GET", _ONCE_URL))])
    messages: Final = [{"role": "user", "content": [_SUMMARIZE, _pdf_url_part(_ONCE_URL)]}]

    with pytest.raises(litellm.ImageFetchError):
        await OpenAIGPTConfig().async_transform_request(
            model="gpt-4.1", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
        )
    request: Final = OpenAIGPTConfig().transform_request(
        model="gpt-4.1", messages=copy.deepcopy(messages), optional_params={}, litellm_params={}, headers={}
    )

    assert request["messages"] == [{"role": "user", "content": [_SUMMARIZE, _DOWNLOADED_PDF_PART]}]


@pytest.mark.respx(assert_all_called=True)
def test_vision_with_custom_model_preserves_base64_image_in_request(respx_mock: respx.MockRouter) -> None:
    image_uri: Final = f"data:image/png;base64,{base64.b64encode(b'test-image').decode('utf-8')}"
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {"type": "image_url", "image_url": {"url": image_uri}},
            ],
        }
    ]
    route: Final = respx_mock.post("https://my-custom.api.openai.com/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model="openai/my-custom-model",
        max_tokens=10,
        api_base="https://my-custom.api.openai.com",
        messages=messages,
        api_key="sk-openai-test",
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "my-custom-model",
        "messages": messages,
        "max_tokens": 10,
    }


@pytest.mark.parametrize("model", ["custom_openai/gemini-3.8-flash", "openai/gemini-3.8-flash"])
@pytest.mark.parametrize(
    ("api_base", "sent_pdf_part"),
    [
        pytest.param(
            "https://generativelanguage.googleapis.com/v1beta/openai",
            {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}},
            id="gemini_openai_compatible",
        ),
        pytest.param(
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
            {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}},
            id="vertex_ai_global_openai_compatible",
        ),
        pytest.param(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi",
            {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}},
            id="vertex_ai_regional_openai_compatible",
        ),
        pytest.param(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/1234567890",
            {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}},
            id="vertex_ai_tuned_model_endpoint",
        ),
        pytest.param(
            "https://gateway.example.test/v1beta/openai",
            {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}},
            id="gateway_in_front_of_gemini",
        ),
    ],
)
def test_completion_sends_a_gemini_tool_result_pdf_as_an_image_url_on_google_and_gateway_hosts(
    respx_mock: respx.MockRouter, model: str, api_base: str, sent_pdf_part: dict[str, object]
) -> None:
    route: Final = respx_mock.post(f"{api_base}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model=model,
        api_base=api_base,
        api_key="fake-key",
        messages=_tool_result_messages(_SUMMARIZE, _DOWNLOADED_PDF_PART),
    )

    sent_turn: Final = json.loads(route.calls[0].request.content)["messages"][-1]
    assert sent_turn["role"] == "user"
    assert sent_turn["content"][-1] == sent_pdf_part


@pytest.mark.asyncio
async def test_messages_tool_result_pdf_reaches_gemini_behind_a_gateway_as_an_image_url(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    gateway_base: Final = "https://gateway.example.test/v1beta/openai"
    route: Final = respx_mock.post(f"{gateway_base}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    await litellm.anthropic_messages(
        model="openai/gemini-3.8-flash",
        api_base=gateway_base,
        api_key="fake-key",
        max_tokens=64,
        messages=[
            {"role": "user", "content": "Read a.pdf"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "a.pdf"}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "text", "text": "PDF file read"},
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": base64.b64encode(_PDF_BYTES).decode("utf-8"),
                                },
                            },
                        ],
                    }
                ],
            },
        ],
        tools=[{"name": "Read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
    )

    sent_turn: Final = json.loads(route.calls[0].request.content)["messages"][-1]
    assert sent_turn["role"] == "user"
    assert sent_turn["content"][-1] == {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}}


@pytest.mark.parametrize(
    ("model", "api_base"),
    [
        pytest.param("openai/gpt-4.1-mini", "https://gateway.example.test/v1", id="openai_model_behind_a_gateway"),
        pytest.param("custom_openai/my-model", "https://gateway.example.test/v1", id="custom_model_behind_a_gateway"),
    ],
)
def test_completion_keeps_a_tool_result_pdf_as_a_file_for_other_models_behind_a_gateway(
    respx_mock: respx.MockRouter, model: str, api_base: str
) -> None:
    route: Final = respx_mock.post(f"{api_base}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model=model,
        api_base=api_base,
        api_key="fake-key",
        messages=_tool_result_messages(_SUMMARIZE, _DOWNLOADED_PDF_PART),
    )

    assert json.loads(route.calls[0].request.content)["messages"][-1]["content"][-1] == _DOWNLOADED_PDF_PART


def test_completion_keeps_a_user_turn_pdf_as_a_file_for_gemini_behind_a_gateway(respx_mock: respx.MockRouter) -> None:
    gateway_base: Final = "https://gateway.example.test/v1beta/openai"
    route: Final = respx_mock.post(f"{gateway_base}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model="openai/gemini-3.8-flash",
        api_base=gateway_base,
        api_key="fake-key",
        messages=[{"role": "user", "content": [_SUMMARIZE, _DOWNLOADED_PDF_PART]}],
    )

    assert json.loads(route.calls[0].request.content)["messages"][0]["content"][-1] == _DOWNLOADED_PDF_PART


def test_hosted_vllm_keeps_sending_videos_as_video_url_on_a_vertex_ai_host(respx_mock: respx.MockRouter) -> None:
    vertex_endpoint: Final = (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/1234567890"
    )
    video_data_url: Final = f"data:video/mp4;base64,{base64.b64encode(b'not really a video').decode()}"
    route: Final = respx_mock.post(f"{vertex_endpoint}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model="hosted_vllm/qwen3-vl",
        api_base=vertex_endpoint,
        api_key="fake-key",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Where was this clip filmed?"},
                    {"type": "file", "file": {"file_data": video_data_url}},
                ],
            }
        ],
    )

    assert json.loads(route.calls[0].request.content)["messages"][0]["content"][-1] == {
        "type": "video_url",
        "video_url": {"url": video_data_url},
    }


def test_transform_request_does_not_take_a_schemeless_api_base_for_googles_endpoint() -> None:
    transformed: Final = OpenAIGPTConfig().transform_request(
        model="gemini-3.8-flash",
        messages=[{"role": "user", "content": [_SUMMARIZE, _DOWNLOADED_PDF_PART]}],
        optional_params={},
        litellm_params={"custom_llm_provider": "openai", "api_base": "generativelanguage.googleapis.com/v1beta/openai"},
        headers={},
    )

    assert transformed["messages"][0]["content"][-1] == _DOWNLOADED_PDF_PART


def test_completion_finds_googles_endpoint_through_openai_base_url(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemini_base: Final = "https://generativelanguage.googleapis.com/v1beta/openai"
    monkeypatch.setenv("OPENAI_BASE_URL", gemini_base)
    route: Final = respx_mock.post(f"{gemini_base}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model="openai/gemini-3.8-flash",
        api_key="fake-key",
        messages=_tool_result_messages(_SUMMARIZE, _DOWNLOADED_PDF_PART),
    )

    sent_turn: Final = json.loads(route.calls[0].request.content)["messages"][-1]
    assert sent_turn["content"][-1] == {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}}


def test_completion_finds_googles_endpoint_through_an_openai_base_url_kept_in_a_secret_manager(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemini_base: Final = "https://generativelanguage.googleapis.com/v1beta/openai"
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "secret_manager_client", _StoredSecrets({"OPENAI_BASE_URL": gemini_base}))
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    route: Final = respx_mock.post(f"{gemini_base}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model="openai/gemini-3.8-flash",
        api_key="fake-key",
        messages=_tool_result_messages(_SUMMARIZE, _DOWNLOADED_PDF_PART),
    )

    sent_turn: Final = json.loads(route.calls[0].request.content)["messages"][-1]
    assert sent_turn["content"][-1] == {"type": "image_url", "image_url": {"url": _PDF_DATA_URL}}


def test_completion_sends_every_inline_file_to_googles_endpoint_as_an_image_url(respx_mock: respx.MockRouter) -> None:
    gemini_base: Final = "https://generativelanguage.googleapis.com/v1beta/openai"
    csv_data_url: Final = f"data:text/csv;base64,{base64.b64encode(b'codeword,HERON-4410').decode()}"
    route: Final = respx_mock.post(f"{gemini_base}/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )

    litellm.completion(
        model="openai/gemini-3.8-flash",
        api_base=gemini_base,
        api_key="fake-key",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is the codeword?"},
                    {"type": "file", "file": {"file_data": csv_data_url, "filename": "codes.csv"}},
                ],
            }
        ],
    )

    assert json.loads(route.calls[0].request.content)["messages"][0]["content"] == [
        {"type": "text", "text": "What is the codeword?"},
        {"type": "image_url", "image_url": {"url": csv_data_url}},
    ]


class TestToolMessageImageHoisting:
    """transform_request moves tool-message images into a following user message
    (OpenAI-compatible APIs only accept text in role:"tool" messages)."""

    DATA_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
    HOISTED_USER_CONTENT = [
        {"type": "text", "text": TOOL_RESULT_IMAGE_BOUNDARY},
        {"type": "image_url", "image_url": {"url": DATA_URI}},
    ]

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    def _messages_with_image_part_in_tool(self):
        return [
            {"role": "user", "content": "read the screenshot"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "image_url", "image_url": {"url": self.DATA_URI}}],
            },
        ]

    def test_transform_request_hoists_image_part_from_tool_message(self):
        request = self.config.transform_request(
            model="gpt-5.4-mini",
            messages=self._messages_with_image_part_in_tool(),
            optional_params={},
            litellm_params={},
            headers={},
        )

        result = request["messages"]
        assert [m.get("role") for m in result] == ["user", "assistant", "tool", "user"]
        tool_message = result[2]
        assert isinstance(tool_message["content"], str)
        assert "image" in tool_message["content"]
        assert result[3]["content"] == self.HOISTED_USER_CONTENT

    @pytest.mark.asyncio
    async def test_async_transform_request_hoists_image_part_from_tool_message(self):
        request = await self.config.async_transform_request(
            model="gpt-5.4-mini",
            messages=self._messages_with_image_part_in_tool(),
            optional_params={},
            litellm_params={},
            headers={},
        )

        result = request["messages"]
        assert [m.get("role") for m in result] == ["user", "assistant", "tool", "user"]
        assert result[3]["content"] == self.HOISTED_USER_CONTENT


class TestToolReferenceStripping:
    """transform_request drops tool_reference parts from tool messages: OpenAI's
    chat API rejects them, and the reference names an already-declared tool
    rather than carrying content (#37462 round trip)."""

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    def _messages_with_tool_reference(self, extra_parts=()):
        return [
            {"role": "user", "content": "load the WebFetch tool"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "ToolSearch", "arguments": "{}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [*extra_parts, {"type": "tool_reference", "tool_name": "WebFetch"}],
            },
        ]

    def test_transform_request_keeps_text_and_drops_reference(self):
        request = self.config.transform_request(
            model="gpt-4.1",
            messages=self._messages_with_tool_reference(extra_parts=({"type": "text", "text": "loaded"},)),
            optional_params={},
            litellm_params={},
            headers={},
        )

        tool_message = request["messages"][2]
        assert tool_message["content"] == [{"type": "text", "text": "loaded"}]
        assert tool_message["tool_call_id"] == "call_1"

    def test_transform_request_reference_only_keeps_tool_message_with_empty_text(self):
        request = self.config.transform_request(
            model="gpt-4.1",
            messages=self._messages_with_tool_reference(),
            optional_params={},
            litellm_params={},
            headers={},
        )

        assert [m.get("role") for m in request["messages"]] == ["user", "assistant", "tool"]
        assert request["messages"][2]["content"] == ""

    @pytest.mark.asyncio
    async def test_async_transform_request_drops_reference(self):
        request = await self.config.async_transform_request(
            model="gpt-4.1",
            messages=self._messages_with_tool_reference(),
            optional_params={},
            litellm_params={},
            headers={},
        )

        assert request["messages"][2]["content"] == ""


class TestSystemMessagesFirst:
    """With litellm.openai_system_messages_first on, requests bound for OpenAI put system and
    developer messages ahead of the conversation, keeping each group's order, so the instruction
    prefix stays byte-stable for OpenAI's prefix-matched prompt cache."""

    MESSAGES: Final = (
        {"role": "user", "content": "first turn"},
        {"role": "system", "content": "sys 1"},
        {"role": "assistant", "content": "reply"},
        {"role": "developer", "content": "dev"},
        {"role": "user", "content": "second turn"},
        {"role": "system", "content": "sys 2"},
    )
    ORIGINAL_ORDER: Final = ("first turn", "sys 1", "reply", "dev", "second turn", "sys 2")
    ORDERED: Final = ("sys 1", "dev", "sys 2", "first turn", "reply", "second turn")

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    def _messages(self):
        return [dict(m) for m in self.MESSAGES]

    def _transform(self, provider):
        return self.config.transform_request(
            model="gpt-4.1",
            messages=self._messages(),
            optional_params={},
            litellm_params={"custom_llm_provider": provider},
            headers={},
        )

    def test_default_off_keeps_caller_order(self, monkeypatch):
        monkeypatch.setattr(litellm, "openai_system_messages_first", False)
        assert tuple(m["content"] for m in self._transform("openai")["messages"]) == self.ORIGINAL_ORDER

    def test_moves_system_and_developer_messages_first_for_openai(self, monkeypatch):
        monkeypatch.setattr(litellm, "openai_system_messages_first", True)
        assert tuple(m["content"] for m in self._transform("openai")["messages"]) == self.ORDERED

    def test_leaves_openai_compatible_providers_alone(self, monkeypatch):
        monkeypatch.setattr(litellm, "openai_system_messages_first", True)
        assert tuple(m["content"] for m in self._transform("deepseek")["messages"]) == self.ORIGINAL_ORDER

    def test_does_not_mutate_caller_messages(self, monkeypatch):
        monkeypatch.setattr(litellm, "openai_system_messages_first", True)
        messages = self._messages()
        self.config.transform_request(
            model="gpt-4.1",
            messages=messages,
            optional_params={},
            litellm_params={"custom_llm_provider": "openai"},
            headers={},
        )
        assert tuple(m["content"] for m in messages) == self.ORIGINAL_ORDER

    @pytest.mark.asyncio
    async def test_async_transform_request_moves_system_messages_first(self, monkeypatch):
        monkeypatch.setattr(litellm, "openai_system_messages_first", True)
        request = await self.config.async_transform_request(
            model="gpt-4.1",
            messages=self._messages(),
            optional_params={},
            litellm_params={"custom_llm_provider": "openai"},
            headers={},
        )
        assert tuple(m["content"] for m in request["messages"]) == self.ORDERED


class TestOpenAIPromptCacheBreakpointChatPath:
    """Chat-path shape for OpenAI explicit prompt caching (#37509)."""

    EXPLICIT = {"mode": "explicit"}

    def test_prompt_cache_options_travels_in_extra_body(self):
        optional_params = litellm.get_optional_params(
            model="gpt-5.6", custom_llm_provider="openai", prompt_cache_options=self.EXPLICIT
        )
        assert optional_params["extra_body"]["prompt_cache_options"] == self.EXPLICIT
        assert "prompt_cache_options" not in optional_params

    def test_prompt_cache_options_is_not_a_supported_chat_param(self):
        assert "prompt_cache_options" not in OpenAIGPT5Config().get_supported_openai_params("gpt-5.6")
        assert "prompt_cache_options" not in OpenAIGPTConfig().get_supported_openai_params("gpt-4.1")

    def test_block_breakpoint_survives_transform_request(self):
        request = OpenAIGPT5Config().transform_request(
            model="gpt-5.6",
            messages=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "sys",
                            "prompt_cache_breakpoint": self.EXPLICIT,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                {"role": "user", "content": [{"type": "text", "text": "hi", "prompt_cache_breakpoint": self.EXPLICIT}]},
            ],
            optional_params={"extra_body": {"prompt_cache_options": self.EXPLICIT}},
            litellm_params={},
            headers={},
        )
        assert request["messages"][0]["content"] == [
            {"type": "text", "text": "sys", "prompt_cache_breakpoint": self.EXPLICIT}
        ]
        assert request["messages"][1]["content"] == [{"type": "text", "text": "hi", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert request["extra_body"] == {"prompt_cache_options": self.EXPLICIT}
        assert "prompt_cache_options" not in request

    @pytest.mark.parametrize(
        ("model", "drop_params", "sent"),
        [("gpt-4.1", True, False), ("gpt-4.1", False, True), ("gpt-5.6", True, True)],
        ids=["unread-dropped", "unread-sent-through", "read-kept"],
    )
    def test_drop_params_strips_breakpoints_only_where_the_model_cannot_read_them(
        self, model: str, drop_params: bool, sent: bool
    ):
        marked_part: Final = {"type": "text", "text": "hi", "prompt_cache_breakpoint": self.EXPLICIT}
        part: Final = {"type": "text", "text": "hi"}
        call: Final = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        function: Final = {"name": "f", "parameters": {"type": "object"}}
        marked: Final = {"prompt_cache_breakpoint": self.EXPLICIT}

        request = OpenAIGPTConfig().transform_request(
            model=model,
            messages=[
                {"role": "user", "content": [marked_part]},
                {"role": "assistant", "content": "ok", **marked, "tool_calls": [{**call, **marked}]},
                {"role": "tool", "tool_call_id": "c1", "content": "done"},
            ],
            optional_params={"tools": [{"type": "function", "function": {**function, **marked}}, {"type": "function", "function": function, **marked}]},
            litellm_params={"custom_llm_provider": "openai", "drop_params": drop_params},
            headers={},
        )

        mark: Final = marked if sent else {}
        assert request["messages"] == [
            {"role": "user", "content": [marked_part if sent else part]},
            {"role": "assistant", "content": "ok", **mark, "tool_calls": [{**call, **mark}]},
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ]
        assert request["tools"] == [
            {"type": "function", "function": {**function, **mark}},
            {"type": "function", "function": function, **mark},
        ]


_CLIENT_BREAKPOINTS_AND_THEIR_CHAT_WIRE_FORM: Final = (
    ({"mode": "explicit", "ttl": "1h"}, {"mode": "explicit"}),
    ({"mode": "explicit", "ttl": "30m"}, {"mode": "explicit"}),
    ({"mode": "explicit"}, {"mode": "explicit"}),
    ({"mode": "implicit"}, None),
    ({}, None),
    ("explicit", None),
)
_CLIENT_BREAKPOINT_IDS: Final = ("ttl-1h", "ttl-30m", "explicit", "implicit", "empty", "string")


class TestChatCompletionsClientBreakpointUnderDropParams:
    """
    Live OpenAI Chat Completions (gpt-6.1-sol, gpt-6.1-terra, gpt-6-sol, gpt-5.6, 2026-10-28) answers 400 on a
    content part's prompt_cache_breakpoint carrying any ttl or a mode other than "explicit".
    """

    @staticmethod
    def _request(marker: object, drop_params: bool) -> dict[str, object]:
        return OpenAIGPTConfig().transform_request(
            model="gpt-5.6",
            messages=[
                {"role": "system", "content": "Answer briefly"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this", "prompt_cache_breakpoint": marker},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                        {"type": "text", "text": "and nothing else"},
                    ],
                },
            ],
            optional_params={},
            litellm_params={"custom_llm_provider": "openai", "drop_params": drop_params},
            headers={},
        )

    @pytest.mark.parametrize(
        ("marker", "wire_marker"), _CLIENT_BREAKPOINTS_AND_THEIR_CHAT_WIRE_FORM, ids=_CLIENT_BREAKPOINT_IDS
    )
    def test_drop_params_cuts_the_breakpoint_down_to_what_chat_completions_accepts(
        self, marker: object, wire_marker: dict[str, str] | None
    ):
        text_part: Final = {"type": "text", "text": "Describe this"}

        assert self._request(marker, drop_params=True)["messages"] == [
            {"role": "system", "content": "Answer briefly"},
            {
                "role": "user",
                "content": [
                    text_part if wire_marker is None else {**text_part, "prompt_cache_breakpoint": wire_marker},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {"type": "text", "text": "and nothing else"},
                ],
            },
        ]

    @pytest.mark.parametrize(
        "marker", [marker for marker, _ in _CLIENT_BREAKPOINTS_AND_THEIR_CHAT_WIRE_FORM], ids=_CLIENT_BREAKPOINT_IDS
    )
    def test_without_drop_params_the_client_breakpoint_reaches_openai_unchanged(self, marker: object):
        assert self._request(marker, drop_params=False)["messages"][1]["content"][0] == {
            "type": "text",
            "text": "Describe this",
            "prompt_cache_breakpoint": marker,
        }

    def test_cache_control_still_marks_a_part_whose_client_breakpoint_was_dropped(self):
        request: Final = OpenAIGPTConfig().transform_request(
            model="gpt-5.6",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe this",
                            "cache_control": {"type": "ephemeral"},
                            "prompt_cache_breakpoint": {"mode": "implicit"},
                        }
                    ],
                }
            ],
            optional_params={},
            litellm_params={"custom_llm_provider": "openai", "drop_params": True},
            headers={},
        )

        assert request["messages"] == [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Describe this", "prompt_cache_breakpoint": {"mode": "explicit"}}],
            }
        ]


    @pytest.mark.parametrize("stray_part", ["Answer briefly", None], ids=["string", "null"])
    def test_drop_params_leaves_a_part_that_is_not_an_object_for_openai_to_reject(self, stray_part: object):
        assert OpenAIGPTConfig().transform_request(
            model="gpt-5.6",
            messages=[
                {
                    "role": "system",
                    "content": [
                        stray_part,
                        {"type": "text", "text": "and nothing else", "prompt_cache_breakpoint": {"mode": "implicit"}},
                    ],
                },
                {"role": "user", "content": "Describe this"},
            ],
            optional_params={},
            litellm_params={"custom_llm_provider": "openai", "drop_params": True},
            headers={},
        )["messages"] == [
            {"role": "system", "content": [stray_part, {"type": "text", "text": "and nothing else"}]},
            {"role": "user", "content": "Describe this"},
        ]


_ARTIFACT_FIELD_PATTERN: Final = r'^(?!__.*__$)[^\p{Cc}\p{Cf}\p{Zl}\p{Zp}"\\./[\]]{1,200}$'


class TestToolSchemaCombinatorFlatteningForOpenAI:
    """
    Regression tests for LIT-6488: OpenAI's chat completions validator rejects
    tool parameters carrying a top-level anyOf/oneOf/allOf for every model
    family, GPT-5 included, unlike the Responses API.
    """

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    @pytest.fixture(autouse=True)
    def _clean_openai_base_env(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr(litellm, "api_base", None, raising=False)

    @staticmethod
    def _anyof_tool():
        return {
            "type": "function",
            "function": {
                "name": "automation_update",
                "description": "Update an automation",
                "parameters": {
                    "type": "object",
                    "anyOf": [
                        {
                            "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                            "required": ["id", "enabled"],
                        },
                        {
                            "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                            "required": ["id", "schedule"],
                        },
                    ],
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            },
        }

    def _transform(self, config, model, litellm_params, tools):
        return config.transform_request(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"tools": tools},
            litellm_params=litellm_params,
            headers={},
        )

    def test_flattens_top_level_anyof_for_hosted_openai(self):
        request = self._transform(
            self.config, "gpt-4o", {"custom_llm_provider": "openai", "api_base": None}, [self._anyof_tool()]
        )
        parameters = request["tools"][0]["function"]["parameters"]
        assert "anyOf" not in parameters
        assert parameters["type"] == "object"
        assert set(parameters["properties"]) == {"id", "enabled", "schedule"}
        assert parameters["required"] == ["id"]
        assert request["tools"][0]["function"]["name"] == "automation_update"

    def test_gpt5_family_flattens_on_chat_completions(self):
        request = self._transform(
            OpenAIGPT5Config(), "gpt-5.6", {"custom_llm_provider": "openai", "api_base": None}, [self._anyof_tool()]
        )
        assert "anyOf" not in request["tools"][0]["function"]["parameters"]

    def test_custom_api_base_keeps_union(self):
        tool = self._anyof_tool()
        request = self._transform(
            self.config,
            "gpt-4o",
            {"custom_llm_provider": "openai", "api_base": "http://localhost:8000/v1"},
            [tool],
        )
        assert request["tools"][0]["function"]["parameters"] == self._anyof_tool()["function"]["parameters"]

    def test_non_openai_provider_keeps_union(self):
        request = self._transform(
            self.config, "some-oss-model", {"custom_llm_provider": "groq", "api_base": None}, [self._anyof_tool()]
        )
        assert request["tools"][0]["function"]["parameters"] == self._anyof_tool()["function"]["parameters"]

    def test_caller_tool_dict_is_not_mutated(self):
        tool = self._anyof_tool()
        self._transform(self.config, "gpt-4o", {"custom_llm_provider": "openai", "api_base": None}, [tool])
        assert tool == self._anyof_tool()

    def test_clean_object_schema_passes_through_as_same_object(self):
        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
            },
        }
        request = self._transform(
            self.config, "gpt-4o", {"custom_llm_provider": "openai", "api_base": None}, [tool]
        )
        assert request["tools"][0] is tool

    @pytest.mark.asyncio
    async def test_async_transform_request_flattens_for_hosted_openai(self):
        request = await self.config.async_transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"tools": [self._anyof_tool()]},
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )
        parameters = request["tools"][0]["function"]["parameters"]
        assert "anyOf" not in parameters
        assert set(parameters["properties"]) == {"id", "enabled", "schedule"}

    @staticmethod
    def _artifact_tool():
        return {
            "type": "function",
            "function": {
                "name": "Artifact",
                "parameters": {
                    "type": "object",
                    "properties": {"field": {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN}},
                    "required": ["field"],
                },
            },
        }

    def test_drops_non_python_regex_pattern_for_hosted_openai(self):
        tool = self._artifact_tool()

        request = self._transform(self.config, "gpt-4o", {"custom_llm_provider": "openai", "api_base": None}, [tool])

        assert request["tools"][0]["function"]["parameters"] == {
            "type": "object",
            "properties": {"field": {"type": "string"}},
            "required": ["field"],
        }
        assert tool == self._artifact_tool()

    def test_custom_api_base_drops_non_python_regex_pattern_but_keeps_union(self):
        tool = self._anyof_tool()
        tool["function"]["parameters"]["properties"]["id"]["pattern"] = _ARTIFACT_FIELD_PATTERN

        request = self._transform(
            self.config, "gpt-4o", {"custom_llm_provider": "openai", "api_base": "http://localhost:8000/v1"}, [tool]
        )

        parameters = request["tools"][0]["function"]["parameters"]
        assert parameters["properties"]["id"] == {"type": "string"}
        assert parameters["anyOf"] == self._anyof_tool()["function"]["parameters"]["anyOf"]

    def test_non_openai_provider_keeps_non_python_regex_pattern(self):
        tool = self._artifact_tool()

        request = self._transform(
            self.config, "some-oss-model", {"custom_llm_provider": "groq", "api_base": None}, [tool]
        )

        assert request["tools"][0] is tool


class TestCacheControlStrippingDoesNotMutateCallerInput:
    """
    Stripping cache_control for a provider that cannot use it must not reach back
    into the caller's own message and tool objects.

    filter_value_from_dict deletes the key in place and recurses into nested dicts
    and lists, and remove_cache_control_flag_from_messages_and_tools assigned the
    result back into the caller's list, so one call to any OpenAI-compatible
    provider permanently stripped cache_control from a list the caller still holds.
    Reusing that list on Anthropic or Bedrock afterwards then silently lost prompt
    caching, with no error and full-price billing.
    """

    def setup_method(self):
        self.config = OpenAIGPTConfig()

    @pytest.fixture(autouse=True)
    def _clean_openai_base_env(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr(litellm, "api_base", None, raising=False)

    @staticmethod
    def _messages():
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "a long cached system prompt",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "content": "Hello",
                "cache_control": {"type": "ephemeral"},
            },
        ]

    @staticmethod
    def _tools():
        return [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def _transform(self, messages, tools):
        return self.config.transform_request(
            model="gpt-4o",
            messages=messages,
            optional_params={"tools": tools},
            litellm_params={"custom_llm_provider": "openai", "api_base": None},
            headers={},
        )

    def test_caller_messages_and_tools_keep_cache_control(self):
        messages, tools = self._messages(), self._tools()
        messages_before, tools_before = copy.deepcopy(messages), copy.deepcopy(tools)

        request = self._transform(messages, tools)

        assert "cache_control" not in json.dumps(request)
        assert messages == messages_before
        assert tools == tools_before

    def test_a_later_anthropic_call_still_sees_cache_control(self):
        """The user-visible consequence: the same message list reused on a provider
        that does support caching must still carry the cache breakpoints."""
        messages = self._messages()

        self._transform(messages, self._tools())

        anthropic_body = litellm.AnthropicConfig().transform_request(
            model="claude-3-5-sonnet-20240620",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )
        assert "cache_control" in json.dumps(anthropic_body)


def _developer_message_after_a_user_turn() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "developer", "content": "Answer with exactly one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]


@pytest.mark.parametrize(
    ("config", "custom_llm_provider", "api_base", "declared", "expected_roles"),
    [
        (OpenAIGPTConfig(), "openai", "https://api.openai.com/v1", False, ["system", "user", "assistant", "system", "user"]),
        (OpenAIGPT5Config(), "openai", "https://api.openai.com/v1", False, ["system", "user", "assistant", "system", "user"]),
        (OpenAIGPTConfig(), "openai", "http://vllm.internal:8000/v1", None, ["system", "user", "assistant", "system", "user"]),
        (OpenAIGPTConfig(), "openai", "http://vllm.internal:8000/v1", False, ["system", "user", "assistant", "user"]),
        (OpenAIGPTConfig(), "groq", None, None, ["system", "user", "assistant", "system", "user"]),
        (OpenAIGPTConfig(), "groq", None, False, ["system", "user", "assistant", "user"]),
    ],
)
def test_translate_developer_role_hoists_a_later_developer_message_only_for_a_model_off_openai_that_rejects_it(
    declare_mid_conversation_system: Callable[[str, bool], None],
    config: OpenAIGPTConfig,
    custom_llm_provider: str,
    api_base: str | None,
    declared: bool | None,
    expected_roles: list[str],
) -> None:
    if declared is not None:
        declare_mid_conversation_system(f"{custom_llm_provider}/system-first-model", declared)
    messages: Final = config.translate_developer_role_to_system_role(
        messages=_developer_message_after_a_user_turn(),
        model="system-first-model",
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        model_info=None,
    )
    assert [message["role"] for message in messages] == expected_roles
    assert "Answer with exactly one word." in [message["content"] for message in messages if message["role"] == "system"][-1]


@pytest.mark.parametrize("role", [["user"], {"name": "user"}])
@pytest.mark.parametrize(
    ("declared", "expected_order"),
    [(None, ("caller", "instruction")), (False, ("instruction", "caller"))],
)
def test_translate_developer_role_places_a_message_with_a_non_string_role_like_any_conversation_turn(
    declare_mid_conversation_system: Callable[[str, bool], None],
    role: object,
    declared: bool | None,
    expected_order: tuple[str, str],
) -> None:
    if declared is not None:
        declare_mid_conversation_system("groq/system-first-model", declared)
    caller_turn: Final = {"role": role, "content": "Hi there"}
    by_name: Final = {"caller": caller_turn, "instruction": {"role": "system", "content": "Answer in one word."}}
    messages: Final = OpenAIGPTConfig().translate_developer_role_to_system_role(
        messages=[caller_turn, {"role": "developer", "content": "Answer in one word."}],
        model="system-first-model",
        custom_llm_provider="groq",
        api_base=None,
        model_info=None,
    )
    assert list(messages) == [by_name[name] for name in expected_order]


@pytest.mark.respx(assert_all_called=True)
def test_completion_leaves_the_callers_closing_developer_message_unchanged_on_a_system_first_deployment(
    respx_mock: respx.MockRouter,
) -> None:
    chat: Final = respx_mock.post("http://vllm.internal:8000/v1/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )
    messages: Final = [
        {"role": "user", "content": "Describe the image."},
        {"role": "assistant", "content": "Send it."},
        {
            "role": "developer",
            "content": [{"type": "text", "text": "Look at this."}, {"type": "image_url", "image_url": "data:image/png;base64,aW1hZ2U="}],
        },
    ]
    sent: Final = copy.deepcopy(messages)
    litellm.completion(
        model="openai/system-first-model",
        api_base="http://vllm.internal:8000/v1",
        api_key="sk-test",
        messages=messages,
        model_info={"id": "deployment-1", "supports_mid_conversation_system": False},
    )
    assert json.loads(chat.calls.last.request.content)["messages"][-1]["role"] == "user"
    assert messages == sent


_SYSTEM_FIRST_DEPLOYMENT: Final = {"id": "deployment-1", "supports_mid_conversation_system": False}
_LEADING_SYSTEM: Final = {"role": "system", "content": "You are terse."}
_FIRST_USER_TURN: Final = {"role": "user", "content": "Hi there"}
_ASSISTANT_TURN: Final = {"role": "assistant", "content": "Hello!"}
_NEXT_USER_TURN: Final = {"role": "user", "content": "What is the capital of France?"}
_TOOL_CALL_TURN: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
}
_TOOL_RESULT: Final = {"role": "tool", "tool_call_id": "call_1", "content": "21C"}
_CACHED_REMINDER_PART: Final = {"type": "text", "text": "Reply in French.", "cache_control": {"type": "ephemeral"}}


def _reminder_as_user_turn(*parts: dict[str, object]) -> dict[str, object]:
    return {"role": "user", "content": [{"type": "text", "text": CONVERTED_SYSTEM_NOTE}, *parts]}


_REMINDER_AS_USER_TURN: Final = _reminder_as_user_turn({"type": "text", "text": "Reply in French."})


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        pytest.param(
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _ASSISTANT_TURN, {"role": "system", "content": "Reply in French."}, _NEXT_USER_TURN],
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _ASSISTANT_TURN, _REMINDER_AS_USER_TURN, _NEXT_USER_TURN],
            id="string-content",
        ),
        pytest.param(
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _ASSISTANT_TURN, {"role": "system", "content": [_CACHED_REMINDER_PART]}, _NEXT_USER_TURN],
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _ASSISTANT_TURN, _reminder_as_user_turn(_CACHED_REMINDER_PART), _NEXT_USER_TURN],
            id="list-content-keeps-cache-control",
        ),
        pytest.param(
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _ASSISTANT_TURN, {"role": "system", "content": "Reply in French."}],
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _ASSISTANT_TURN, _REMINDER_AS_USER_TURN],
            id="closing-after-the-assistant",
        ),
        pytest.param(
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _TOOL_CALL_TURN, {"role": "system", "content": "Reply in French."}, _TOOL_RESULT],
            [_LEADING_SYSTEM, _FIRST_USER_TURN, _TOOL_CALL_TURN, _TOOL_RESULT, _REMINDER_AS_USER_TURN],
            id="between-a-tool-call-and-its-result",
        ),
        pytest.param(
            [
                _LEADING_SYSTEM,
                _FIRST_USER_TURN,
                _ASSISTANT_TURN,
                {"role": "developer", "content": "Answer with exactly one word."},
                {"role": "system", "content": "Reply in French."},
                _NEXT_USER_TURN,
            ],
            [
                {"role": "system", "content": "You are terse.\n\nAnswer with exactly one word."},
                _FIRST_USER_TURN,
                _ASSISTANT_TURN,
                _REMINDER_AS_USER_TURN,
                _NEXT_USER_TURN,
            ],
            id="with-a-leading-system-and-a-later-developer",
        ),
        pytest.param(
            [_FIRST_USER_TURN, {"role": "system", "content": "Reply in French."}, _NEXT_USER_TURN],
            [_FIRST_USER_TURN, _REMINDER_AS_USER_TURN, _NEXT_USER_TURN],
            id="without-a-leading-system",
        ),
    ],
)
def test_translate_developer_role_sends_a_later_system_message_as_a_user_turn_in_place_on_a_system_first_deployment(
    messages: list[dict[str, object]], expected: list[dict[str, object]]
) -> None:
    sent: Final = copy.deepcopy(messages)
    placed: Final = OpenAIGPTConfig().translate_developer_role_to_system_role(
        messages=messages,
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="hosted_vllm",
        api_base="http://vllm.internal:8000/v1",
        model_info=_SYSTEM_FIRST_DEPLOYMENT,
    )
    assert list(placed) == expected
    assert messages == sent


@pytest.mark.parametrize(
    ("custom_llm_provider", "api_base", "model_info"),
    [
        pytest.param("hosted_vllm", "http://vllm.internal:8000/v1", None, id="undeclared"),
        pytest.param(
            "hosted_vllm",
            "http://vllm.internal:8000/v1",
            {"id": "deployment-1", "supports_mid_conversation_system": True},
            id="declared-true",
        ),
        pytest.param("openai", "https://api.openai.com/v1", _SYSTEM_FIRST_DEPLOYMENT, id="openai-hosted"),
    ],
)
def test_translate_developer_role_keeps_a_later_system_message_unless_the_deployment_is_system_first_off_openai(
    custom_llm_provider: str, api_base: str, model_info: dict[str, object] | None
) -> None:
    messages: Final = [
        _LEADING_SYSTEM,
        _FIRST_USER_TURN,
        _TOOL_CALL_TURN,
        {"role": "system", "content": "Reply in French."},
        _TOOL_RESULT,
        _ASSISTANT_TURN,
        {"role": "system", "content": [_CACHED_REMINDER_PART]},
    ]
    placed: Final = OpenAIGPTConfig().translate_developer_role_to_system_role(
        messages=copy.deepcopy(messages),
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        model_info=model_info,
    )
    assert list(placed) == messages


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([_FIRST_USER_TURN, _ASSISTANT_TURN, _NEXT_USER_TURN], id="no-system-message"),
        pytest.param([_LEADING_SYSTEM, _FIRST_USER_TURN, _TOOL_CALL_TURN, _TOOL_RESULT], id="leading-system-only"),
    ],
)
def test_translate_developer_role_leaves_a_request_without_a_later_system_message_unchanged_on_a_system_first_deployment(
    messages: list[dict[str, object]],
) -> None:
    placed: Final = OpenAIGPTConfig().translate_developer_role_to_system_role(
        messages=copy.deepcopy(messages),
        model="Qwen/Qwen3.8-27B",
        custom_llm_provider="hosted_vllm",
        api_base="http://vllm.internal:8000/v1",
        model_info=_SYSTEM_FIRST_DEPLOYMENT,
    )
    assert list(placed) == messages


@pytest.mark.respx(assert_all_called=True)
def test_completion_sends_a_later_system_message_as_a_user_turn_to_a_system_first_hosted_vllm_deployment(
    respx_mock: respx.MockRouter,
) -> None:
    chat: Final = respx_mock.post("http://vllm.internal:8000/v1/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )
    litellm.completion(
        model="hosted_vllm/Qwen/Qwen3.8-27B",
        api_base="http://vllm.internal:8000/v1",
        messages=[_LEADING_SYSTEM, _FIRST_USER_TURN, _ASSISTANT_TURN, {"role": "system", "content": "Reply in French."}, _NEXT_USER_TURN],
        model_info=_SYSTEM_FIRST_DEPLOYMENT,
    )
    sent: Final = json.loads(chat.calls.last.request.content)["messages"]
    assert [message["role"] for message in sent] == ["system", "user", "assistant", "user", "user"]
    assert sent[3]["content"] == _REMINDER_AS_USER_TURN["content"]


def _user_turn_with_litellm_only_media_fields() -> list[dict[str, object]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe these"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png", "format": "image/png"}},
                {"type": "image_url", "image_url": "https://example.com/dog.png"},
                {
                    "type": "file",
                    "file": {"file_data": "data:application/pdf;base64,JVBERi0=", "format": "application/pdf"},
                },
            ],
        }
    ]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_openai_request_rewrites_media_parts_without_touching_the_callers_message(
    is_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None, raising=False)
    config: Final = OpenAIGPTConfig()
    messages: Final = _user_turn_with_litellm_only_media_fields()
    messages_before: Final = copy.deepcopy(messages)
    request_kwargs: Final = {
        "model": "gpt-5.5",
        "messages": messages,
        "optional_params": {},
        "litellm_params": {"custom_llm_provider": "openai", "api_base": None},
        "headers": {},
    }

    body: Final = (
        await config.async_transform_request(**request_kwargs)
        if is_async
        else config.transform_request(**request_kwargs)
    )

    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "Describe these"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        {"type": "image_url", "image_url": {"url": "https://example.com/dog.png"}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0=", "filename": "my_file.pdf"}},
    ]
    assert messages == messages_before


_OPENAI_DEPLOYMENT_FLAGS: Final = {"opted-in": {"supports_prompt_cache_breakpoint": True}}


@pytest.mark.parametrize("registration_order", [("opted-in", "flagless"), ("flagless", "opted-in")])
async def test_chat_sends_a_breakpoint_by_the_deployments_own_flag_not_a_siblings_on_the_same_model(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, registration_order: tuple[str, str]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    catalog_row_without_a_flag: Final = {"litellm_provider": "openai", "mode": "chat"}
    monkeypatch.setitem(litellm.model_cost, "qa-openai-shared", catalog_row_without_a_flag)
    chat: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(200, json=_OPENAI_CHAT_REPLY)
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/qa-openai-shared",
                    "api_base": "https://api.openai.com/v1",
                    "api_key": "openai-test-key",
                    "cache_control_injection_points": [{"location": "message", "role": "system"}],
                },
                "model_info": {"id": f"{name}-id", **_OPENAI_DEPLOYMENT_FLAGS.get(name, {})},
            }
            for name in registration_order
        ],
        num_retries=0,
    )

    async def sends_a_breakpoint(name: str) -> bool:
        await router.acompletion(
            model=name, messages=[{"role": "system", "content": "stable"}, {"role": "user", "content": "hi"}]
        )
        return b"prompt_cache_breakpoint" in chat.calls.last.request.content

    assert {name: await sends_a_breakpoint(name) for name in registration_order} == {
        "opted-in": True,
        "flagless": False,
    }


def test_mid_stream_error_chunk_keeps_the_provider_fields_and_the_logged_code() -> None:
    from litellm.litellm_core_utils.exception_mapping_utils import exception_type
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler
    from litellm.llms.openai.common_utils import OpenAIError
    from litellm.proxy.common_utils.openai_error_payload import relayed_provider_specific_fields

    handler: Final = OpenAIChatCompletionStreamingHandler(streaming_response=iter(()), sync_stream=True)
    with pytest.raises(OpenAIError) as raised:
        handler.chunk_parser({"error": {"message": "bad", "code": 400, "param": "temperature", "detail": "kept"}})
    with pytest.raises(litellm.BadRequestError) as mapped:
        exception_type(model="qwen", original_exception=raised.value, custom_llm_provider="hosted_vllm")

    assert mapped.value.param == "temperature"
    assert relayed_provider_specific_fields(mapped.value) == {"detail": "kept"}
    assert mapped.value.code is None


_REPLAYED_REASONING: Final = "The user asks a simple sum."
_REPLAY_QUESTION: Final = {"role": "user", "content": "What is 2+2?"}
_REPLAY_FOLLOW_UP: Final = {"role": "user", "content": "Answer in one word."}


def _local_chat_completion() -> Response:
    return Response(
        200,
        json={
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "qwen3",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Four"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        },
    )


def _assistant_message_sent_for(
    respx_mock: respx.MockRouter, assistant_message: dict[str, object], model: str = "openai/qwen3"
) -> object:
    route: Final = respx_mock.post("http://llama.invalid/v1/chat/completions").mock(
        return_value=_local_chat_completion()
    )
    litellm.completion(
        model=model,
        api_base="http://llama.invalid/v1",
        api_key="none",
        messages=[_REPLAY_QUESTION, assistant_message, _REPLAY_FOLLOW_UP],
    )
    return json.loads(route.calls[0].request.content)["messages"][1]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("assistant_message", "reasoning_field"),
    [
        pytest.param(
            {"role": "assistant", "content": None, "reasoning_content": _REPLAYED_REASONING},
            "reasoning_content",
            id="null-content",
        ),
        pytest.param(
            {"role": "assistant", "reasoning_content": _REPLAYED_REASONING}, "reasoning_content", id="no-content"
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": None,
                "thinking_blocks": [{"type": "thinking", "thinking": _REPLAYED_REASONING, "signature": "sig-one"}],
            },
            "thinking_blocks",
            id="thinking-blocks",
        ),
    ],
)
def test_a_reasoning_only_assistant_turn_reaches_the_server_with_empty_content(
    respx_mock: respx.MockRouter, assistant_message: dict[str, object], reasoning_field: str
) -> None:
    sent: Final = _assistant_message_sent_for(respx_mock, assistant_message)

    assert isinstance(sent, dict)
    assert sent["content"] == ""
    assert sent[reasoning_field] == assistant_message[reasoning_field]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("model", "api_base", "expected_url"),
    [
        pytest.param("openai/gpt-4o", None, "https://api.openai.com/v1/chat/completions", id="openai-default"),
        pytest.param(
            "openai/gpt-4o",
            "https://api.openai.com/v1",
            "https://api.openai.com/v1/chat/completions",
            id="openai-explicit-host",
        ),
        pytest.param(
            "publicai/qwen3",
            "http://llama.invalid/v1",
            "http://llama.invalid/v1/chat/completions",
            id="openai-like-provider",
        ),
        pytest.param(
            "streamlake/qwen3",
            "http://llama.invalid/v1",
            "http://llama.invalid/v1/chat/completions",
            id="openai-like-provider-that-keeps-cache-control",
        ),
    ],
)
def test_litellm_reply_fields_are_stripped_from_openai_chat_messages_while_preserving_reasoning_content(
    respx_mock: respx.MockRouter,
    model: str,
    api_base: str | None,
    expected_url: str,
) -> None:
    tool_calls: Final = [
        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
    ]
    route: Final = respx_mock.post(expected_url).mock(return_value=_local_chat_completion())
    litellm.completion(
        model=model,
        api_base=api_base,
        api_key="none",
        messages=[
            _REPLAY_QUESTION,
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": _REPLAYED_REASONING,
                "thinking_blocks": [{"type": "thinking", "thinking": _REPLAYED_REASONING, "signature": "sig-one"}],
                "reasoning_items": [{"type": "reasoning", "id": "rs_1", "summary": []}],
                "provider_specific_fields": {"citations": None, "thinking_blocks": None},
                "tool_calls": [
                    {
                        **tool_calls[0],
                        "index": 2,
                        "caller": {"type": "direct"},
                        "provider_specific_fields": {"thought_signature": "sig-two"},
                    }
                ],
            },
            _REPLAY_FOLLOW_UP,
        ],
    )
    sent: Final = json.loads(route.calls[0].request.content)["messages"][1]

    assert sent == {
        "role": "assistant",
        "content": "",
        "reasoning_content": _REPLAYED_REASONING,
        "tool_calls": tool_calls,
    }


_REPLAYED_REFERENCES: Final = [{"type": "reference", "reference_ids": [1], "text_offset": 6}]
_REPLAYED_CITATIONS: Final = [[{"type": "char_location", "cited_text": "sun", "text_offset": 0, "text_length": 6}]]
_REPLAYED_TOOL_INVOCATIONS: Final = [{"id": "srvtool_1", "name": "google_search"}]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("model", ["openai/qwen3", "custom_openai/qwen3"])
@pytest.mark.parametrize(
    ("provider_specific_fields", "expected_fields"),
    [
        pytest.param({"references": _REPLAYED_REFERENCES}, None, id="references"),
        pytest.param({"citations": _REPLAYED_CITATIONS}, None, id="citations"),
        pytest.param(
            {"references": _REPLAYED_REFERENCES, "server_side_tool_invocations": _REPLAYED_TOOL_INVOCATIONS},
            {"server_side_tool_invocations": _REPLAYED_TOOL_INVOCATIONS},
            id="replay-state-kept",
        ),
    ],
)
def test_custom_api_base_sends_a_replayed_reply_without_its_references_and_citations(
    respx_mock: respx.MockRouter,
    model: str,
    provider_specific_fields: dict[str, object],
    expected_fields: dict[str, object] | None,
) -> None:
    sent: Final = _assistant_message_sent_for(
        respx_mock, {"role": "assistant", "content": "Sunny.", "provider_specific_fields": provider_specific_fields}, model
    )

    assert sent == {
        "role": "assistant",
        "content": "Sunny.",
        **({"provider_specific_fields": expected_fields} if expected_fields else {}),
    }


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("model", ["openai/qwen3", "custom_openai/qwen3", "litellm_proxy/claude-sonnet-4-6"])
def test_custom_api_base_preserves_litellm_reply_fields_for_proxy_forwarding(
    respx_mock: respx.MockRouter, model: str
) -> None:
    blocks: Final = [{"type": "thinking", "thinking": _REPLAYED_REASONING, "signature": "sig-one"}]
    tool_calls: Final = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
            "index": 2,
            "caller": {"type": "direct"},
        }
    ]
    sent: Final = _assistant_message_sent_for(
        respx_mock,
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": _REPLAYED_REASONING,
            "thinking_blocks": blocks,
            "tool_calls": tool_calls,
        },
        model,
    )

    assert sent == {
        "role": "assistant",
        "content": "",
        "reasoning_content": _REPLAYED_REASONING,
        "thinking_blocks": blocks,
        "tool_calls": tool_calls,
    }


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "assistant_message",
    [
        pytest.param(
            {
                "role": "assistant",
                "reasoning_content": _REPLAYED_REASONING,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 2}'}}
                ],
            },
            id="tool-call",
        ),
        pytest.param(
            {
                "role": "assistant",
                "reasoning_content": _REPLAYED_REASONING,
                "function_call": {"name": "add", "arguments": '{"a": 2, "b": 2}'},
            },
            id="legacy-function-call",
        ),
        pytest.param(
            {"role": "assistant", "content": "4", "reasoning_content": _REPLAYED_REASONING}, id="answer-text"
        ),
        pytest.param({"role": "assistant"}, id="no-content-and-no-reasoning"),
    ],
)
def test_an_assistant_turn_with_an_answer_or_tool_call_reaches_the_server_as_sent(
    respx_mock: respx.MockRouter, assistant_message: dict[str, object]
) -> None:
    assert _assistant_message_sent_for(respx_mock, assistant_message) == assistant_message


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        (None, "https://api.openai.com/v1/models"),
        ("", "https://api.openai.com/v1/models"),
        ("https://third-party.example", "https://third-party.example/v1/models"),
        ("http://gw.test:8317/subpath/v1", "http://gw.test:8317/subpath/v1/models"),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "https://generativelanguage.googleapis.com/v1beta/openai/models",
        ),
        ("http://gw.test:8317/subpath/v1/chat/completions", "http://gw.test:8317/subpath/v1/models"),
        ("http://gw.test:8317/subpath/v1?api-version=2025-01", "http://gw.test:8317/subpath/v1/models?api-version=2025-01"),
    ],
)
def test_openai_discover_models_preserves_subpath_and_query_params(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    api_base: str | None,
    expected_url: str,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    route: Final = respx_mock.get(expected_url).mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    models: Final = OpenAIGPTConfig().discover_models(
        {
            "api_base": api_base,
            "api_key": "gw-key",
            "extra_headers": {"X-Custom-Tenant": "tenant-1"},
        }
    )

    assert models == ["gemini-4-example"]
    assert route.called
    assert route.calls.last.request.headers["authorization"] == "Bearer gw-key"
    assert route.calls.last.request.headers["x-custom-tenant"] == "tenant-1"


@pytest.mark.parametrize("header_name", ["Authorization", "authorization"])
def test_openai_discover_models_sends_the_gateway_token_set_in_extra_headers(
    respx_mock: respx.MockRouter, header_name: str
) -> None:
    route: Final = respx_mock.get("http://gw.test:8317/gw/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    models: Final = OpenAIGPTConfig().discover_models(
        {
            "api_base": "http://gw.test:8317/gw/v1",
            "api_key": "sk-deploy",
            "extra_headers": {header_name: "Bearer gw-token"},
        }
    )

    assert models == ["gemini-4-example"]
    assert route.calls.last.request.headers.get_list("authorization") == ["Bearer gw-token"]


def test_openai_discover_models_sends_both_headers_and_extra_headers(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.get("http://gw.test:8317/gw/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    OpenAIGPTConfig().discover_models(
        {
            "api_base": "http://gw.test:8317/gw/v1",
            "api_key": "gw-key",
            "headers": {"X-Tenant": "t1"},
            "extra_headers": {"X-Other": "o1"},
        }
    )

    sent: Final = route.calls.last.request.headers
    assert (sent["x-tenant"], sent["x-other"], sent["authorization"]) == ("t1", "o1", "Bearer gw-key")


def test_openai_discover_models_sends_the_oauth_token_instead_of_static_key_headers(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://idp.example.com/oauth/token").mock(
        return_value=Response(200, json={"access_token": "oauth-access-token", "expires_in": 300})
    )
    route: Final = respx_mock.get("https://gw.example.com/openai/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    models: Final = OpenAIGPTConfig().discover_models(
        {
            "api_base": "https://gw.example.com/openai/v1",
            "oauth_client_credentials": True,
            "oauth_token_url": "https://idp.example.com/oauth/token",
            "oauth_client_id": "discovery-client",
            "oauth_client_secret": "discovery-secret",
            "extra_headers": {"api-key": "stale-static-key", "X-Tenant": "t1"},
        }
    )

    sent: Final = route.calls.last.request.headers
    assert models == ["gemini-4-example"]
    assert (sent["authorization"], sent.get("api-key"), sent["x-tenant"]) == ("Bearer oauth-access-token", None, "t1")


def test_openai_discover_models_sends_the_global_api_key_like_chat(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "api_key", "proxy-global-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-key")
    route: Final = respx_mock.get("http://gw.test:8317/gw/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    OpenAIGPTConfig().discover_models({"api_base": "http://gw.test:8317/gw/v1"})

    assert route.calls.last.request.headers["authorization"] == "Bearer proxy-global-key"


def test_openai_discover_models_lets_extra_headers_override_headers_of_any_case(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.get("http://gw.test:8317/gw/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    OpenAIGPTConfig().discover_models(
        {
            "api_base": "http://gw.test:8317/gw/v1",
            "headers": {"Authorization": "Bearer stale-token", "X-Tenant": "t1"},
            "extra_headers": {"authorization": "Bearer gw-token"},
        }
    )

    sent: Final = route.calls.last.request.headers
    assert (sent.get_list("authorization"), sent["x-tenant"]) == (["Bearer gw-token"], "t1")


def test_openai_discover_models_sends_the_global_headers_like_chat(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "headers", {"X-Tenant": "global-tenant"})
    route: Final = respx_mock.get("http://gw.test:8317/gw/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    OpenAIGPTConfig().discover_models({"api_base": "http://gw.test:8317/gw/v1", "api_key": "gw-key"})

    assert route.calls.last.request.headers["x-tenant"] == "global-tenant"


def test_openai_discover_models_skips_the_global_headers_when_the_deployment_sets_extra_headers_like_chat(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "headers", {"X-Global-Secret": "global-only"})
    route: Final = respx_mock.get("http://gw.test:8317/gw/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    OpenAIGPTConfig().discover_models(
        {"api_base": "http://gw.test:8317/gw/v1", "api_key": "gw-key", "extra_headers": {"X-Tenant": "t1"}}
    )

    sent: Final = route.calls.last.request.headers
    assert (sent["x-tenant"], "x-global-secret" in sent) == ("t1", False)


def test_openai_discover_models_sends_no_oauth_token_without_an_explicit_api_base(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gw.example.com/openai/v1")
    token_route: Final = respx_mock.post("https://idp.example.com/oauth/token").mock(
        return_value=Response(200, json={"access_token": "oauth-access-token", "expires_in": 300})
    )
    models_route: Final = respx_mock.get("https://gw.example.com/openai/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    with pytest.raises(litellm.AuthenticationError):
        OpenAIGPTConfig().discover_models(
            {
                "oauth_client_credentials": True,
                "oauth_token_url": "https://idp.example.com/oauth/token",
                "oauth_client_id": "discovery-client",
                "oauth_client_secret": "discovery-secret",
            }
        )

    assert (token_route.called, models_route.called) == (False, False)


@pytest.mark.parametrize("env_var", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
def test_openai_discover_models_asks_the_gateway_set_in_the_env(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, env_var: str
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setenv(env_var, "http://gw.test:8317/gw/v1")
    route: Final = respx_mock.get("http://gw.test:8317/gw/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )

    models: Final = OpenAIGPTConfig().discover_models({"api_key": "gw-key"})

    assert models == ["gemini-4-example"]
    assert route.calls.last.request.headers["authorization"] == "Bearer gw-key"


@pytest.mark.parametrize("model", ["openai/claude", "custom_openai/claude"])
def test_custom_openai_endpoint_gets_the_thinking_order_outside_the_blocks(model: str) -> None:
    assert assistant_turn_sent_upstream(model) == FORWARDED_TURN


@pytest.mark.parametrize(
    ("model", "expected_part_type"),
    [
        pytest.param("gemini-3.8-flash", "image_url", id="gemini_in_the_cost_map"),
        pytest.param("google/gemini-unlisted-preview", "image_url", id="gemini_name_missing_from_the_cost_map"),
        pytest.param("gpt-4.1-mini", "file", id="openai_model_in_the_cost_map"),
        pytest.param("my-team-alias", "file", id="alias_missing_from_the_cost_map"),
        pytest.param("team-pdf-reader", "image_url", id="alias_without_the_name_listed_as_gemini"),
        pytest.param("vertex_ai/gemini-3-pro-preview", "image_url", id="gemini_name_listed_under_vertex_ai"),
    ],
)
def test_gateway_tool_result_pdf_part_follows_the_cost_map_provider_before_the_model_name(
    model: str, expected_part_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "team-pdf-reader", {"litellm_provider": "gemini"})
    sent: Final = OpenAIGPTConfig().transform_request(
        model=model,
        messages=[
            {"role": "user", "content": "Read a.pdf"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "file", "file": {"file_data": _PDF_DATA_URL}}],
            },
        ],
        optional_params={},
        litellm_params={"custom_llm_provider": "openai", "api_base": "https://gateway.example.test/v1"},
        headers={},
    )

    assert sent["messages"][-1]["content"][-1]["type"] == expected_part_type


_DESCRIBED_REF_SCHEMA: Final = {
    "type": "object",
    "properties": {"address": {"$ref": "#/$defs/Address", "description": "Head office"}},
    "$defs": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


def _strict_described_ref_params() -> dict[str, object]:
    return {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "company", "strict": True, "schema": copy.deepcopy(_DESCRIBED_REF_SCHEMA)},
        }
    }


def _sent_address_schema(request: Mapping[str, object]) -> object:
    node: object = request
    for key in ("response_format", "json_schema", "schema", "properties", "address"):
        assert isinstance(node, Mapping)
        node = node[key]
    return node


_ADDRESS_UNDER_ANY_OF: Final = {"anyOf": [{"$ref": "#/$defs/Address"}], "description": "Head office"}


@pytest.mark.parametrize(
    ("litellm_params", "sent_address"),
    [
        pytest.param({"custom_llm_provider": "openai"}, _ADDRESS_UNDER_ANY_OF, id="openai"),
        pytest.param(
            {"custom_llm_provider": "openai", "api_base": "https://api.openai.com/v1"},
            _ADDRESS_UNDER_ANY_OF,
            id="openai host",
        ),
        pytest.param(
            {"custom_llm_provider": "openai", "api_base": "https://gateway.example.com/v1"},
            _DESCRIBED_REF_SCHEMA["properties"]["address"],
            id="custom api base",
        ),
        pytest.param({"custom_llm_provider": "groq"}, _DESCRIBED_REF_SCHEMA["properties"]["address"], id="groq"),
        pytest.param(
            {"custom_llm_provider": "cerebras"}, _DESCRIBED_REF_SCHEMA["properties"]["address"], id="cerebras"
        ),
        pytest.param({}, _DESCRIBED_REF_SCHEMA["properties"]["address"], id="no provider"),
    ],
)
def test_only_openai_hosts_get_a_strict_described_ref_moved_under_any_of(
    litellm_params: dict[str, object], sent_address: Mapping[str, object]
) -> None:
    request: Final = OpenAIGPTConfig().transform_request(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        optional_params=_strict_described_ref_params(),
        litellm_params=litellm_params,
        headers={},
    )

    assert _sent_address_schema(request) == sent_address
