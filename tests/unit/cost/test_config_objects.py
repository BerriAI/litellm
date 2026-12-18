from typing import Final

import pytest
from pydantic import BaseModel, ValidationError

from litellm.cost.model_config.anthropic import AnthropicModelConfig
from litellm.cost.model_config.base import BaseModelConfig
from litellm.cost.model_config.gemini import GeminiModelConfig
from litellm.cost.model_config.openai import OpenAIModelConfig
from litellm.cost.provider_config.anthropic import AnthropicProviderConfig
from litellm.cost.provider_config.base import BaseProviderConfig
from litellm.cost.provider_config.bedrock import BedrockProviderConfig
from litellm.cost.provider_config.fireworks_ai import FireworksAIProviderConfig
from litellm.cost.provider_config.gemini import GeminiProviderConfig
from litellm.cost.provider_config.openai import OpenAIProviderConfig
from litellm.cost.provider_config.vertex_ai import VertexAIProviderConfig

MODEL_CONFIGS: Final = (AnthropicModelConfig, GeminiModelConfig, OpenAIModelConfig)
PROVIDER_CONFIGS: Final = (
    AnthropicProviderConfig,
    BedrockProviderConfig,
    FireworksAIProviderConfig,
    GeminiProviderConfig,
    OpenAIProviderConfig,
    VertexAIProviderConfig,
)


@pytest.mark.parametrize("config", MODEL_CONFIGS)
def test_a_shared_model_flag_the_object_leaves_out_is_unset(config: type[BaseModelConfig]) -> None:
    read: Final = config.model_validate({"supports_vision": True})

    assert (read.supports_vision, read.supports_audio_input, read.default_reasoning_effort) == (True, None, None)


@pytest.mark.parametrize("config", PROVIDER_CONFIGS)
def test_a_shared_provider_flag_the_object_leaves_out_is_unset(config: type[BaseProviderConfig]) -> None:
    read: Final = config.model_validate({"supports_tool_choice": True})

    assert (read.supports_tool_choice, read.supports_native_streaming) == (True, None)


@pytest.mark.parametrize(
    ("config", "defaults"),
    [
        (
            AnthropicModelConfig,
            {
                "supports_adaptive_thinking": True,
                "supports_function_calling": True,
                "supports_none_reasoning_effort": False,
                "supports_parallel_function_calling": True,
                "supports_pdf_input": True,
                "supports_per_turn_effort": True,
                "supports_reasoning": True,
                "supports_system_messages": True,
                "supports_vision": True,
                "supports_xhigh_reasoning_effort": True,
                "thinking_on_by_default": True,
            },
        ),
        (
            GeminiModelConfig,
            {
                "supports_function_calling": True,
                "supports_media_in_tool_response": True,
                "supports_part_media_resolution": True,
                "supports_pdf_input": True,
                "supports_reasoning": True,
                "supports_system_messages": True,
                "supports_vision": True,
            },
        ),
        (OpenAIModelConfig, {"supports_reasoning": True}),
        (
            AnthropicProviderConfig,
            {
                "supports_mid_conversation_system": True,
                "supports_prompt_caching": True,
                "supports_response_schema": True,
                "supports_tool_choice": True,
                "supports_tool_search": True,
            },
        ),
        (
            GeminiProviderConfig,
            {
                "supports_prompt_caching": True,
                "supports_response_schema": True,
                "supports_tool_choice": True,
                "supports_web_search": True,
            },
        ),
        (BedrockProviderConfig, {}),
        (FireworksAIProviderConfig, {}),
        (OpenAIProviderConfig, {}),
        (VertexAIProviderConfig, {}),
    ],
)
def test_a_config_defaults_exactly_the_keys_a_new_model_of_its_type_gets_and_marks_none_as_written(
    config: type[BaseModel], defaults: dict[str, bool]
) -> None:
    read: Final = config()

    assert (read.model_dump(exclude_none=True), read.model_fields_set) == (defaults, set())


def test_a_row_that_writes_null_for_a_defaulted_key_reads_unset_and_marks_the_key_as_written() -> None:
    read: Final = AnthropicModelConfig.model_validate({"supports_reasoning": None, "supports_vision": False})

    assert (read.supports_reasoning, read.supports_vision, read.supports_pdf_input, read.model_fields_set) == (
        None,
        False,
        True,
        {"supports_reasoning", "supports_vision"},
    )


def test_a_provider_specific_key_the_object_leaves_out_is_unset() -> None:
    read: Final = GeminiModelConfig.model_validate({"native_audio": True})

    assert (read.native_audio, read.uses_thinking_level) == (True, None)


@pytest.mark.parametrize(
    ("config", "written"),
    [
        pytest.param(GeminiModelConfig, {"uses_thinking": True}, id="unknown_key"),
        pytest.param(GeminiModelConfig, {"supports_tool_choice": True}, id="provider_key_in_model_config"),
        pytest.param(GeminiProviderConfig, {"supports_vision": True}, id="model_key_in_provider_config"),
        pytest.param(VertexAIProviderConfig, {"audio_api": "lyria"}, id="unknown_audio_api"),
        pytest.param(GeminiModelConfig, {"default_reasoning_effort": "highest"}, id="unknown_effort"),
        pytest.param(GeminiModelConfig, {"supports_vision": "yes"}, id="shared_flag_written_as_text"),
        pytest.param(GeminiModelConfig, {"supports_vision": 1}, id="shared_flag_written_as_number"),
        pytest.param(GeminiModelConfig, {"native_audio": "true"}, id="provider_flag_written_as_text"),
        pytest.param(BedrockProviderConfig, {"converse_reasoning_signer": 7}, id="text_written_as_number"),
        pytest.param(
            BedrockProviderConfig, {"token_count_model": {"region": "us-east-1"}}, id="count_model_without_model"
        ),
    ],
)
def test_a_key_or_value_the_object_does_not_declare_is_refused(
    config: type[BaseModel], written: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        config.model_validate(written)


def test_a_config_object_is_frozen() -> None:
    with pytest.raises(ValidationError):
        setattr(GeminiModelConfig(), "supports_vision", True)
