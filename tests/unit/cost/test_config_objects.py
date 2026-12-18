from typing import Final

import pytest
from pydantic import BaseModel, ValidationError

from litellm.cost.model_config.anthropic import AnthropicChatModelCostMapConfig
from litellm.cost.model_config.base import ChatModelCostMapConfig
from litellm.cost.model_config.gemini import GeminiChatModelCostMapConfig, GeminiRealtimeModelCostMapConfig
from litellm.cost.model_config.openai import OpenAIChatModelCostMapConfig
from litellm.cost.provider_config.anthropic import AnthropicProviderCostMapConfig
from litellm.cost.provider_config.base import BaseProviderCostMapConfig
from litellm.cost.provider_config.bedrock import BedrockProviderCostMapConfig
from litellm.cost.provider_config.fireworks_ai import FireworksAIProviderCostMapConfig
from litellm.cost.provider_config.gemini import GeminiProviderCostMapConfig
from litellm.cost.provider_config.openai import OpenAIProviderCostMapConfig
from litellm.cost.provider_config.vertex_ai import VertexAIProviderCostMapConfig

MODEL_CONFIGS: Final = (AnthropicChatModelCostMapConfig, GeminiChatModelCostMapConfig, OpenAIChatModelCostMapConfig)
PROVIDER_CONFIGS: Final = (
    AnthropicProviderCostMapConfig,
    BedrockProviderCostMapConfig,
    FireworksAIProviderCostMapConfig,
    GeminiProviderCostMapConfig,
    OpenAIProviderCostMapConfig,
    VertexAIProviderCostMapConfig,
)


@pytest.mark.parametrize("config", MODEL_CONFIGS)
def test_a_shared_model_flag_the_object_leaves_out_is_unset(config: type[ChatModelCostMapConfig]) -> None:
    read: Final = config.model_validate({"supports_vision": True})

    assert (read.supports_vision, read.supports_audio_input, read.default_reasoning_effort) == (True, None, None)


@pytest.mark.parametrize("config", PROVIDER_CONFIGS)
def test_a_shared_provider_flag_the_object_leaves_out_is_unset(config: type[BaseProviderCostMapConfig]) -> None:
    read: Final = config.model_validate({"supports_tool_choice": True})

    assert (read.supports_tool_choice, read.supports_native_streaming) == (True, None)


@pytest.mark.parametrize(
    ("config", "defaults"),
    [
        (
            AnthropicChatModelCostMapConfig,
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
            GeminiChatModelCostMapConfig,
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
        (OpenAIChatModelCostMapConfig, {"supports_reasoning": True}),
        (
            AnthropicProviderCostMapConfig,
            {
                "supports_mid_conversation_system": True,
                "supports_prompt_caching": True,
                "supports_response_schema": True,
                "supports_tool_choice": True,
                "supports_tool_search": True,
            },
        ),
        (
            GeminiProviderCostMapConfig,
            {
                "supports_prompt_caching": True,
                "supports_response_schema": True,
                "supports_tool_choice": True,
                "supports_web_search": True,
            },
        ),
        (BedrockProviderCostMapConfig, {}),
        (FireworksAIProviderCostMapConfig, {}),
        (OpenAIProviderCostMapConfig, {}),
        (VertexAIProviderCostMapConfig, {}),
    ],
)
def test_a_config_defaults_exactly_the_keys_a_new_model_of_its_type_gets_and_marks_none_as_written(
    config: type[BaseModel], defaults: dict[str, bool]
) -> None:
    read: Final = config()

    assert (read.model_dump(exclude_none=True), read.model_fields_set) == (defaults, set())


def test_a_row_that_writes_null_for_a_defaulted_key_reads_unset_and_marks_the_key_as_written() -> None:
    read: Final = AnthropicChatModelCostMapConfig.model_validate({"supports_reasoning": None, "supports_vision": False})

    assert (read.supports_reasoning, read.supports_vision, read.supports_pdf_input, read.model_fields_set) == (
        None,
        False,
        True,
        {"supports_reasoning", "supports_vision"},
    )


def test_a_provider_specific_key_the_object_leaves_out_is_unset() -> None:
    read: Final = GeminiChatModelCostMapConfig.model_validate({"supports_image_size": True})

    assert (read.supports_image_size, read.uses_thinking_level) == (True, None)


def test_a_realtime_key_reads_as_written_on_the_gemini_realtime_model_config() -> None:
    read: Final = GeminiRealtimeModelCostMapConfig.model_validate({"native_audio": True})

    assert (read.native_audio, read.audio_only_live) == (True, None)


@pytest.mark.parametrize(
    ("config", "written"),
    [
        pytest.param(GeminiChatModelCostMapConfig, {"uses_thinking": True}, id="unknown_key"),
        pytest.param(GeminiChatModelCostMapConfig, {"supports_tool_choice": True}, id="provider_key_in_model_config"),
        pytest.param(GeminiProviderCostMapConfig, {"supports_vision": True}, id="model_key_in_provider_config"),
        pytest.param(VertexAIProviderCostMapConfig, {"audio_api": "lyria"}, id="unknown_audio_api"),
        pytest.param(GeminiChatModelCostMapConfig, {"default_reasoning_effort": "highest"}, id="unknown_effort"),
        pytest.param(GeminiChatModelCostMapConfig, {"supports_vision": "yes"}, id="shared_flag_written_as_text"),
        pytest.param(GeminiChatModelCostMapConfig, {"supports_vision": 1}, id="shared_flag_written_as_number"),
        pytest.param(GeminiRealtimeModelCostMapConfig, {"native_audio": "true"}, id="provider_flag_written_as_text"),
        pytest.param(GeminiChatModelCostMapConfig, {"native_audio": True}, id="realtime_key_on_chat_config"),
        pytest.param(GeminiChatModelCostMapConfig, {"supports_multimodal": True}, id="embedding_key_on_chat_config"),
        pytest.param(GeminiChatModelCostMapConfig, {"output_cost_per_image_token": 3e-5}, id="image_price_on_chat"),
        pytest.param(OpenAIChatModelCostMapConfig, {"input_cost_per_pixel": 1e-8}, id="pixel_price_on_chat"),
        pytest.param(GeminiRealtimeModelCostMapConfig, {"supports_vision": True}, id="chat_key_on_realtime_config"),
        pytest.param(GeminiRealtimeModelCostMapConfig, {"input_cost_per_token": 1e-6}, id="price_on_realtime_config"),
        pytest.param(BedrockProviderCostMapConfig, {"converse_reasoning_signer": 7}, id="text_written_as_number"),
        pytest.param(
            BedrockProviderCostMapConfig, {"token_count_model": {"region": "us-east-1"}}, id="count_model_without_model"
        ),
        pytest.param(AnthropicChatModelCostMapConfig, {"input_cost_per_token": -1e-6}, id="negative_price"),
        pytest.param(AnthropicChatModelCostMapConfig, {"input_cost_per_token": "3e-6"}, id="price_written_as_text"),
        pytest.param(AnthropicChatModelCostMapConfig, {"input_cost_per_token": True}, id="price_written_as_flag"),
        pytest.param(
            AnthropicChatModelCostMapConfig,
            {"cache_creation_input_token_cost_above_12hr": 6e-6},
            id="openai_price_on_anthropic",
        ),
        pytest.param(
            OpenAIChatModelCostMapConfig,
            {"cache_creation_input_token_cost_above_1hr": 6e-6},
            id="anthropic_price_on_openai",
        ),
        pytest.param(
            AnthropicChatModelCostMapConfig,
            {"input_cost_per_token_above_272k_tokens": 6e-6},
            id="openai_tier_on_anthropic",
        ),
        pytest.param(
            OpenAIChatModelCostMapConfig, {"output_cost_per_reasoning_token": 6e-6}, id="gemini_price_on_openai"
        ),
        pytest.param(
            GeminiChatModelCostMapConfig,
            {"input_cost_per_token_above_100k_tokens": 6e-6},
            id="anthropic_tier_on_gemini",
        ),
        pytest.param(OpenAIProviderCostMapConfig, {"input_cost_per_token": 1e-6}, id="model_price_in_provider_config"),
        pytest.param(OpenAIProviderCostMapConfig, {"fedramp_uplift_multiplier": 0.9}, id="multiplier_below_one"),
        pytest.param(
            BedrockProviderCostMapConfig, {"guardrail_cost_per_unit": 0.00015}, id="guardrail_price_not_a_table"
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
        setattr(GeminiChatModelCostMapConfig(), "supports_vision", True)


@pytest.mark.parametrize("config", MODEL_CONFIGS)
def test_a_shared_price_reads_as_written_and_a_price_the_object_leaves_out_is_unset(
    config: type[ChatModelCostMapConfig],
) -> None:
    read: Final = config.model_validate({"input_cost_per_token": 3e-6, "cache_read_input_token_cost": 0})

    assert (read.input_cost_per_token, read.cache_read_input_token_cost, read.output_cost_per_token) == (3e-6, 0, None)


def test_the_one_hour_cache_write_price_is_on_the_anthropic_model_config() -> None:
    read: Final = AnthropicChatModelCostMapConfig.model_validate({"cache_creation_input_token_cost_above_1hr": 6e-6})

    assert read.cache_creation_input_token_cost_above_1hr == 6e-6


def test_the_twelve_hour_cache_write_price_is_on_the_openai_model_config() -> None:
    read: Final = OpenAIChatModelCostMapConfig.model_validate({"cache_creation_input_token_cost_above_12hr": 4e-6})

    assert read.cache_creation_input_token_cost_above_12hr == 4e-6


def test_a_provider_only_price_reads_as_written_on_its_provider_config() -> None:
    openai: Final = OpenAIProviderCostMapConfig.model_validate({"fedramp_uplift_multiplier": 1.1})
    vertex_ai: Final = VertexAIProviderCostMapConfig.model_validate({"regional_endpoint_uplift_multiplier": 1.1})
    bedrock: Final = BedrockProviderCostMapConfig.model_validate(
        {"cost_per_second": 0.001, "guardrail_cost_per_unit": {"contentPolicyUnits": 0.00015}}
    )

    assert (
        openai.fedramp_uplift_multiplier,
        vertex_ai.regional_endpoint_uplift_multiplier,
        bedrock.cost_per_second,
        bedrock.guardrail_cost_per_unit,
    ) == (1.1, 1.1, 0.001, {"contentPolicyUnits": 0.00015})


@pytest.mark.parametrize("config", (*MODEL_CONFIGS, *PROVIDER_CONFIGS))
def test_no_price_has_a_default(config: type[BaseModel]) -> None:
    priced: Final = {name for name in config.model_fields if "cost" in name or "multiplier" in name}

    assert config().model_dump(include=priced) == dict.fromkeys(priced)
