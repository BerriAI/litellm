from litellm.llms.openai.image_edit.transformation import OpenAIImageEditConfig
from litellm.llms.openai.image_generation.gpt_transformation import GPTImageGenerationConfig


def test_openai_gpt_image_generation_supports_partial_images() -> None:
    cfg = GPTImageGenerationConfig()
    supported = cfg.get_supported_openai_params(model="gpt-image-1")
    assert "partial_images" in supported

    mapped = cfg.map_openai_params(
        non_default_params={"partial_images": 2},
        optional_params={},
        model="gpt-image-1",
        drop_params=False,
    )
    assert mapped["partial_images"] == 2


def test_openai_image_edit_supports_partial_images() -> None:
    cfg = OpenAIImageEditConfig()
    supported = cfg.get_supported_openai_params(model="gpt-image-1")
    assert "partial_images" in supported
