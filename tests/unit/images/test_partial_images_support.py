"""Regression: partial_images must be a supported OpenAI image param so it is forwarded."""
from litellm.llms.openai.image_generation.gpt_transformation import GPTImageGenerationConfig
from litellm.llms.openai.image_edit.transformation import OpenAIImageEditConfig


def test_gpt_image_generation_supports_partial_images() -> None:
    config = GPTImageGenerationConfig()
    supported = config.get_supported_openai_params("gpt-image-1")
    assert "partial_images" in supported


def test_openai_image_edit_supports_partial_images() -> None:
    config = OpenAIImageEditConfig()
    supported = config.get_supported_openai_params("gpt-image-1")
    assert "partial_images" in supported
