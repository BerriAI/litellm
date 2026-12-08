from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx

import litellm
from litellm.llms.runwayml.image_generation.transformation import RunwayMLImageGenerationConfig
from litellm.types.utils import ImageResponse

TASK_URL = "https://api.dev.runwayml.com/v1/tasks/task_1"


@pytest.mark.respx()
def test_output_dict_with_non_string_values_still_yields_the_image(respx_mock):
    respx_mock.get(TASK_URL).respond(
        json={
            "id": "task_1",
            "status": "SUCCEEDED",
            "output": [{"url": "https://cdn.example/image.png", "b64_json": None, "width": 1024}],
        },
        status_code=200,
    )
    created: Final = httpx.Response(
        200,
        json={"id": "task_1", "status": "PENDING"},
        request=httpx.Request(
            "POST", "https://api.dev.runwayml.com/v1/text_to_image", headers={"Authorization": "Bearer k"}
        ),
    )

    image_response: Final = RunwayMLImageGenerationConfig().transform_image_generation_response(
        model="gen4_image",
        raw_response=created,
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert [image.url for image in image_response.data] == ["https://cdn.example/image.png"]


def test_non_object_task_body_raises_the_base_error_class():
    created: Final = httpx.Response(
        200,
        json=["unexpected"],
        request=httpx.Request(
            "POST", "https://api.dev.runwayml.com/v1/text_to_image", headers={"Authorization": "Bearer k"}
        ),
    )

    with pytest.raises(AttributeError):
        RunwayMLImageGenerationConfig().transform_image_generation_response(
            model="gen4_image",
            raw_response=created,
            model_response=ImageResponse(),
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )


@pytest.mark.asyncio
async def test_async_non_object_task_body_raises_the_base_error_class():
    created: Final = httpx.Response(
        200,
        json=["unexpected"],
        request=httpx.Request(
            "POST", "https://api.dev.runwayml.com/v1/text_to_image", headers={"Authorization": "Bearer k"}
        ),
    )

    with pytest.raises(AttributeError):
        await RunwayMLImageGenerationConfig().async_transform_image_generation_response(
            model="gen4_image",
            raw_response=created,
            model_response=ImageResponse(),
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )


@pytest.mark.respx()
def test_task_polling_uses_the_configured_api_base(respx_mock: respx.MockRouter) -> None:
    _ = respx_mock.post("https://runway-gateway.example/v1/text_to_image").mock(
        return_value=httpx.Response(200, json={"id": "task_1"})
    )
    poll: Final = respx_mock.get("https://runway-gateway.example/v1/tasks/task_1").mock(
        return_value=httpx.Response(
            200, json={"id": "task_1", "status": "SUCCEEDED", "output": ["https://cdn.example/image.png"]}
        )
    )

    response: Final = litellm.image_generation(
        model="runwayml/gen4_image",
        prompt="a lighthouse",
        api_key="test-key",
        api_base="https://runway-gateway.example",
    )

    assert poll.called
    assert response.data is not None and response.data[0].url == "https://cdn.example/image.png"


@pytest.mark.asyncio
@pytest.mark.respx()
async def test_async_task_polling_uses_the_configured_api_base(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    poll: Final = respx_mock.get("https://runway-gateway.example/v1/tasks/task_1").mock(
        return_value=httpx.Response(
            200, json={"id": "task_1", "status": "SUCCEEDED", "output": ["https://cdn.example/image.png"]}
        )
    )
    created: Final = httpx.Response(
        200, json={"id": "task_1"}, request=httpx.Request("POST", "https://runway-gateway.example/v1/text_to_image")
    )

    image_response: Final = await RunwayMLImageGenerationConfig().async_transform_image_generation_response(
        model="gen4_image",
        raw_response=created,
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={"api_base": "https://runway-gateway.example"},
        encoding=None,
    )

    assert poll.called
    assert image_response.data is not None and image_response.data[0].url == "https://cdn.example/image.png"


@pytest.mark.parametrize(
    ("size", "expected_ratio"),
    [
        ("1792x1024", "1920:1080"),
        ("1024x1792", "1080:1920"),
    ],
)
def test_openai_wide_and_tall_sizes_map_to_ratios_gen4_image_accepts(size: str, expected_ratio: str):
    config: Final = RunwayMLImageGenerationConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params={"size": size}, optional_params={}, model="gen4_image", drop_params=False
    )

    request_body: Final = config.transform_image_generation_request(
        model="gen4_image", prompt="a lighthouse", optional_params=optional_params, litellm_params={}, headers={}
    )

    assert request_body == {"model": "gen4_image", "promptText": "a lighthouse", "ratio": expected_ratio}
