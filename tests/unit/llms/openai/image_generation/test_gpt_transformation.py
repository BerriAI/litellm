from typing import Final
from unittest.mock import MagicMock

import httpx2 as httpx
import pytest

from litellm.llms.azure.image_generation.gpt_transformation import AzureGPTImageGenerationConfig
from litellm.llms.openai.image_generation.gpt_transformation import GPTImageGenerationConfig
from litellm.types.utils import ImageResponse, LlmProviders
from litellm.utils import ProviderConfigManager, get_optional_params_image_gen


@pytest.mark.parametrize("config", [GPTImageGenerationConfig(), AzureGPTImageGenerationConfig()])
def test_transform_image_generation_response_keeps_provider_echo(config):
    raw_response = httpx.Response(
        status_code=200,
        json={
            "created": 1788457009,
            "data": [{"b64_json": "/9j/4AAQSkZJRg=="}],
            "output_format": "jpeg",
            "background": "opaque",
            "quality": "low",
            "size": "1024x1024",
        },
        request=httpx.Request("POST", "https://api.openai.com/v1/images/generations"),
    )

    image_response = config.transform_image_generation_response(
        model="gpt-image-2",
        raw_response=raw_response,
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={"prompt": "a red apple", "output_format": "jpeg"},
        optional_params={"output_format": "jpeg"},
        litellm_params={},
        encoding=None,
    )

    assert image_response.output_format == "jpeg"
    assert image_response.quality == "low"
    assert image_response.background == "opaque"


@pytest.mark.parametrize("config", [GPTImageGenerationConfig(), AzureGPTImageGenerationConfig()])
@pytest.mark.parametrize("provider_model", [{"model": "provider-resolved-snapshot"}, {}])
def test_transform_image_generation_response_returns_the_model_the_provider_reported(
    config: GPTImageGenerationConfig, provider_model: dict[str, str]
) -> None:
    image_response: Final = config.transform_image_generation_response(
        model="gpt-image-2",
        raw_response=httpx.Response(
            status_code=200,
            json={"created": 1788457009, "data": [{"b64_json": "/9j/4AAQSkZJRg=="}], **provider_model},
            request=httpx.Request("POST", "https://api.openai.com/v1/images/generations"),
        ),
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={"prompt": "a red apple"},
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    served: Final = image_response.model_dump()
    assert {key: served[key] for key in served if key == "model"} == provider_model, served


@pytest.mark.parametrize("provider", [LlmProviders.OPENAI, LlmProviders.AZURE])
@pytest.mark.parametrize("drop_params", [True, False])
def test_partial_images_is_sent_as_a_top_level_image_generation_param(
    provider: LlmProviders, drop_params: bool
) -> None:
    optional_params: Final = get_optional_params_image_gen(
        model="gpt-image-2",
        custom_llm_provider=provider.value,
        provider_config=ProviderConfigManager.get_provider_image_generation_config(
            model="gpt-image-2", provider=provider
        ),
        drop_params=drop_params,
        partial_images=2,
    )

    assert optional_params == {"partial_images": 2}, optional_params
