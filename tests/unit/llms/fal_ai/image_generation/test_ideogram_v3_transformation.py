from typing import Final
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from litellm.llms.fal_ai.image_generation import get_fal_ai_image_generation_config
from litellm.llms.fal_ai.image_generation.ideogram_v3_transformation import FalAIIdeogramV3Config
from litellm.types.utils import ImageResponse


def _transform(payload: object) -> ImageResponse:
    return FalAIIdeogramV3Config().transform_image_generation_response(
        model="fal-ai/ideogram/v3",
        raw_response=httpx.Response(200, json=payload),
        model_response=ImageResponse(),
        logging_obj=Mock(),
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )


def test_transform_image_generation_response_maps_files_and_seed():
    response = _transform(
        {"images": [{"url": "https://fal.media/a.png", "file_name": "a.png"}, "https://fal.media/b.png"], "seed": 42}
    )

    assert [image.url for image in response.data] == ["https://fal.media/a.png", "https://fal.media/b.png"]
    assert [image.b64_json for image in response.data] == [None, None]
    assert response._hidden_params["seed"] == 42


def test_transform_image_generation_response_returns_the_single_image_of_an_edit_endpoint():
    response: Final = _transform({"image": {"url": "https://fal.media/cutout.png", "content_type": "image/png"}})

    assert [image.url for image in response.data] == ["https://fal.media/cutout.png"]


def test_transform_image_generation_response_keeps_the_output_dimensions_fal_reports():
    response: Final = _transform({"images": [{"url": "https://fal.media/a.jpg", "width": 1024, "height": 768}]})

    assert [image.provider_specific_fields for image in response.data] == [{"width": 1024, "height": 768}]


@pytest.mark.parametrize("payload", [{}, {"images": None}, {"images": "https://fal.media/a.png"}])
def test_transform_image_generation_response_without_an_image_list_is_empty(payload: dict[str, object]):
    response = _transform(payload)

    assert response.data == []
    assert "seed" not in response._hidden_params


@pytest.mark.parametrize("payload", [7, "https://fal.media/a.png", [{"url": "https://fal.media/a.png"}]])
def test_transform_image_generation_response_rejects_non_object_bodies(payload: object):
    with pytest.raises(ValidationError) as exc_info:
        _transform(payload)

    assert "fal.media" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("1024x1024", "square_hd"),
        (" 1536x1024 ", "landscape_16_9"),
        ("640x480", {"width": 640, "height": 480}),
        ("wide", "square_hd"),
        ("axb", "square_hd"),
        ({"width": 640, "height": 480, "unit": "px"}, {"width": 640, "height": 480}),
        ({"width": "640"}, {"width": "640"}),
        (512, 512),
    ],
)
def test_map_openai_params_translates_size_to_image_size(size: object, expected: object):
    optional_params = FalAIIdeogramV3Config().map_openai_params(
        non_default_params={"size": size, "n": 2, "response_format": "url"},
        optional_params={},
        model="fal-ai/ideogram/v3",
        drop_params=False,
    )

    assert optional_params == {"image_size": expected, "num_images": 2}


@pytest.mark.parametrize(
    ("model", "expected_url"),
    [
        ("ideogram/v4.5", "https://fal.run/ideogram/v4.5"),
        ("ideogram/v4.5/edit", "https://fal.run/ideogram/v4.5/edit"),
        ("ideogram/v4/instant", "https://fal.run/ideogram/v4/instant"),
        ("fal-ai/ideogram/v2/turbo", "https://fal.run/fal-ai/ideogram/v2/turbo"),
        ("fal-ai/ideogram/v3/edit", "https://fal.run/fal-ai/ideogram/v3/edit"),
        ("fal-ai/ideogram/v3", "https://fal.run/fal-ai/ideogram/v3"),
        ("ideogram/v3", "https://fal.run/fal-ai/ideogram/v3"),
        ("fal-ai/ideogram", "https://fal.run/fal-ai/ideogram/v3"),
    ],
)
def test_ideogram_models_post_to_the_endpoint_they_name(model: str, expected_url: str) -> None:
    config: Final = get_fal_ai_image_generation_config(model)

    assert (
        config.get_complete_url(
            api_base=None,
            api_key="test-key",
            model=model,
            optional_params={},
            litellm_params={},
        )
        == expected_url
    )
