from typing import Final
from unittest.mock import MagicMock

import httpx2 as httpx
import pytest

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


GATEWAY_BASE = "https://gateway.example/runway"
SUCCEEDED_TASK = {"id": "task_1", "status": "SUCCEEDED", "output": ["https://cdn.example/image.png"]}


def _task_created_through_gateway(task_id: str = "task_1") -> httpx.Response:
    config: Final = RunwayMLImageGenerationConfig()
    return httpx.Response(
        200,
        json={"id": task_id, "status": "PENDING"},
        request=httpx.Request(
            "POST",
            config.get_complete_url(
                api_base=GATEWAY_BASE, api_key=None, model="gen4_image", optional_params={}, litellm_params={}
            ),
        ),
    )


@pytest.mark.respx()
def test_task_is_polled_on_the_api_base_it_was_created_on(respx_mock):
    gateway_poll: Final = respx_mock.get(f"{GATEWAY_BASE}/v1/tasks/task_1").respond(json=SUCCEEDED_TASK)

    image_response: Final = RunwayMLImageGenerationConfig().transform_image_generation_response(
        model="gen4_image",
        raw_response=_task_created_through_gateway(),
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={"api_base": GATEWAY_BASE},
        encoding=None,
    )

    assert gateway_poll.called
    assert [image.url for image in image_response.data] == ["https://cdn.example/image.png"]


@pytest.mark.asyncio
@pytest.mark.respx()
async def test_async_task_is_polled_on_the_api_base_it_was_created_on(respx_mock, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    gateway_poll: Final = respx_mock.get(f"{GATEWAY_BASE}/v1/tasks/task_1").respond(json=SUCCEEDED_TASK)

    image_response: Final = await RunwayMLImageGenerationConfig().async_transform_image_generation_response(
        model="gen4_image",
        raw_response=_task_created_through_gateway(),
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={"api_base": GATEWAY_BASE},
        encoding=None,
    )

    assert gateway_poll.called
    assert [image.url for image in image_response.data] == ["https://cdn.example/image.png"]


def _poll_through_gateway(created: httpx.Response) -> ImageResponse:
    return RunwayMLImageGenerationConfig().transform_image_generation_response(
        model="gen4_image",
        raw_response=created,
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={"api_base": GATEWAY_BASE},
        encoding=None,
    )


@pytest.mark.respx()
def test_task_id_with_path_separators_cannot_leave_the_tasks_route(respx_mock):
    gateway: Final = respx_mock.get(host="gateway.example").respond(json=SUCCEEDED_TASK)

    _poll_through_gateway(_task_created_through_gateway(task_id="../../admin/keys"))

    assert gateway.calls.last.request.url.raw_path == b"/runway/v1/tasks/..%2F..%2Fadmin%2Fkeys"


SIGNED_STATUS_URL = "https://storage.example/tasks/task_1?signature=opaque"


@pytest.mark.respx()
def test_failed_poll_error_does_not_name_the_redirect_destination(respx_mock):
    respx_mock.get(f"{GATEWAY_BASE}/v1/tasks/task_1").respond(302, headers={"Location": SIGNED_STATUS_URL})
    respx_mock.get(SIGNED_STATUS_URL).respond(403, json={"error": "expired"})

    with pytest.raises(httpx.HTTPStatusError) as raised:
        _poll_through_gateway(_task_created_through_gateway())

    assert raised.value.response.status_code == 403
    assert "storage.example" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.respx()
async def test_async_failed_poll_error_does_not_name_the_redirect_destination(respx_mock, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.get(f"{GATEWAY_BASE}/v1/tasks/task_1").respond(302, headers={"Location": SIGNED_STATUS_URL})
    respx_mock.get(SIGNED_STATUS_URL).respond(403, json={"error": "expired"})

    with pytest.raises(httpx.HTTPStatusError) as raised:
        await RunwayMLImageGenerationConfig().async_transform_image_generation_response(
            model="gen4_image",
            raw_response=_task_created_through_gateway(),
            model_response=ImageResponse(),
            logging_obj=MagicMock(),
            request_data={},
            optional_params={},
            litellm_params={"api_base": GATEWAY_BASE},
            encoding=None,
        )

    assert raised.value.response.status_code == 403
    assert "storage.example" not in str(raised.value)


@pytest.mark.respx()
def test_each_poll_request_is_bounded_by_the_configured_request_timeout(respx_mock, monkeypatch):
    monkeypatch.setattr(litellm, "request_timeout", 7)
    gateway_poll: Final = respx_mock.get(f"{GATEWAY_BASE}/v1/tasks/task_1").respond(json=SUCCEEDED_TASK)

    _poll_through_gateway(_task_created_through_gateway())

    assert gateway_poll.calls.last.request.extensions["timeout"]["read"] == 7


@pytest.mark.asyncio
@pytest.mark.respx()
async def test_each_async_poll_request_is_bounded_by_the_configured_request_timeout(respx_mock, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "request_timeout", 7)
    gateway_poll: Final = respx_mock.get(f"{GATEWAY_BASE}/v1/tasks/task_1").respond(json=SUCCEEDED_TASK)

    await RunwayMLImageGenerationConfig().async_transform_image_generation_response(
        model="gen4_image",
        raw_response=_task_created_through_gateway(),
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={"api_base": GATEWAY_BASE},
        encoding=None,
    )

    assert gateway_poll.calls.last.request.extensions["timeout"]["read"] == 7
