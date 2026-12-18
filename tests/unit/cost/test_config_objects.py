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

    assert (read.supports_vision, read.supports_reasoning, read.default_reasoning_effort) == (True, None, None)


@pytest.mark.parametrize("config", PROVIDER_CONFIGS)
def test_a_shared_provider_flag_the_object_leaves_out_is_unset(config: type[BaseProviderConfig]) -> None:
    read: Final = config.model_validate({"supports_tool_choice": True})

    assert (read.supports_tool_choice, read.supports_web_search) == (True, None)


def test_an_anthropic_api_flag_every_model_shares_defaults_to_true_and_is_not_marked_as_written() -> None:
    read: Final = AnthropicProviderConfig.model_validate({"supports_tool_choice": False})

    assert (
        read.supports_tool_choice,
        read.supports_prompt_caching,
        read.supports_response_schema,
        read.supports_native_structured_output,
        read.supports_web_search,
        read.model_fields_set,
    ) == (False, True, True, True, None, {"supports_tool_choice"})


@pytest.mark.parametrize("config", [c for c in PROVIDER_CONFIGS if c is not AnthropicProviderConfig])
def test_a_provider_config_whose_models_disagree_declares_no_default(config: type[BaseProviderConfig]) -> None:
    assert config().model_dump(exclude_none=True) == {}


@pytest.mark.parametrize("config", MODEL_CONFIGS)
def test_a_model_config_declares_no_default(config: type[BaseModelConfig]) -> None:
    assert config().model_dump(exclude_none=True) == {}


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
