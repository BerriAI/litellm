import base64
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from io import BytesIO
from typing import Final
from uuid import uuid4

import httpx
import pytest

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.kling.videos.transformation import KlingVideoConfig
from litellm.llms.openai.common_utils import create_may_already_exist
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.utils import extract_original_video_id

_MODEL: Final = "kling-4.5-preview"
_BASE: Final = "https://api.example.org/regional/"
_PROMPT: Final = "A sailboat passes a lighthouse."
_TASK: Final = "sample+1&sub=a"
_CONFIG: Final = KlingVideoConfig()
_FIRST: Final = {
    "type": "image_url",
    "image_url": {"url": "https://example.org/start.png"},
    "frame_type": "first_frame",
}
_LAST: Final = {"type": "image_url", "image_url": {"url": "https://example.org/end.png"}, "frame_type": "last_frame"}


@pytest.fixture
def log() -> Logging:
    return Logging(
        model=_MODEL,
        messages=[],
        stream=False,
        call_type="create_video",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id=uuid4().hex,
        function_id=uuid4().hex,
    )


def _create(**params: object) -> Mapping[str, object]:
    body, files, url = _CONFIG.transform_video_create_request(
        _MODEL, _PROMPT, _BASE, params, GenericLiteLLMParams(), {}
    )
    kind: Final = "image" if "contents" in body else "text"
    assert url == f"{_BASE}{kind}-to-video/{_MODEL}"
    assert not files
    return body


def _response(data: object) -> httpx.Response:
    return httpx.Response(
        200,
        json={"code": 0, "data": data},
        request=httpx.Request("GET", f"{_BASE}tasks", params={"task_ids": _TASK}),
    )


def test_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KLING_AI_API_KEY", raising=False)
    with pytest.raises(UnsupportedParamsError, match="KLING_AI_API_KEY"):
        _CONFIG.validate_environment({}, _MODEL)
    env, direct = uuid4().hex, uuid4().hex
    monkeypatch.setenv("KLING_AI_API_KEY", env)
    model: Final = f"kling/{_MODEL}"
    assert litellm.validate_environment(model)["keys_in_environment"]
    assert model in litellm.get_valid_models(custom_llm_provider="kling")
    assert _CONFIG.validate_environment({}, _MODEL)["Authorization"] == f"Bearer {env}"
    params: Final = GenericLiteLLMParams(api_key=direct)
    assert _CONFIG.validate_environment({}, _MODEL, litellm_params=params)["Authorization"] == f"Bearer {direct}"
    assert _CONFIG.validate_environment({}, _MODEL, api_key=direct)["Authorization"] == f"Bearer {direct}"


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, {"duration": 30, "resolution": "1080p"}),
        ({"duration": 45, "size": "1080x1920"}, {"duration": 45, "resolution": "1080p", "aspect_ratio": "9:16"}),
        (
            {"seconds": "3", "size": "480p", "aspect_ratio": "1:1"},
            {"duration": 3, "resolution": "480p", "aspect_ratio": "1:1"},
        ),
        (
            {"seconds": "3", "duration": 3, "size": "854x480"},
            {"duration": 3, "resolution": "480p", "aspect_ratio": "16:9"},
        ),
    ],
)
def test_request_settings_are_the_basis_for_create_spend(
    params: Mapping[str, object], expected: Mapping[str, object], log: Logging
) -> None:
    body: Final = _create(**params)
    assert body == {"prompt": _PROMPT, "settings": expected}
    result: Final = _CONFIG.transform_video_create_response(
        _MODEL, _response({"id": _TASK, "status": "submitted", "create_time": 789012}), log, "kling", dict(body)
    )
    assert extract_original_video_id(result.id) == _TASK
    assert result.status == "queued"
    assert result.created_at == 789
    assert result.seconds == str(expected["duration"])
    assert result.usage == {"duration_seconds": expected["duration"], "video_resolution": expected["resolution"]}


@pytest.mark.parametrize(
    "params",
    [
        {"seconds": 2},
        {"duration": 46},
        {"seconds": 3.1},
        {"seconds": "1e1"},
        {"seconds": True},
        {"seconds": "3", "duration": 5},
        {"size": "1280x720"},
        {"resolution": "720p"},
        {"size": "480p", "resolution": "1080p"},
        {"aspect_ratio": "5:8"},
        {"size": "1920x1080", "aspect_ratio": "9:16"},
        {"input_reference": "file:///etc/passwd"},
        {"input_reference": {"file_id": "file"}},
        {"input_reference": "https://example.org/start.png", "aspect_ratio": "16:9"},
        {"frame_images": [_LAST]},
        {"frame_images": [_FIRST, _FIRST]},
        {"frame_images": [_FIRST], "input_reference": "https://example.org/start.png"},
        {"frame_images": []},
    ],
)
def test_invalid_request_never_becomes_a_different_job(params: Mapping[str, object]) -> None:
    with pytest.raises(UnsupportedParamsError):
        _create(**params)


def test_ordered_frames_use_first_frame_ratio() -> None:
    assert _create(frame_images=[_FIRST, _LAST], size="1920x1080", seconds="5") == {
        "contents": [
            {"type": "prompt", "text": _PROMPT},
            {"type": "first_frame", "url": "https://example.org/start.png"},
            {"type": "last_frame", "url": "https://example.org/end.png"},
        ],
        "settings": {"duration": 5, "resolution": "1080p"},
    }


def test_uploaded_frame_uses_base64_without_consuming_the_stream() -> None:
    encoded: Final = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    file: Final = BytesIO(base64.b64decode(encoded))
    file.seek(3)
    assert _create(input_reference=("frame.png", file, "image/png"))["contents"] == [
        {"type": "prompt", "text": _PROMPT},
        {"type": "first_frame", "url": encoded},
    ]
    assert file.tell() == 3


def test_poll_selects_the_correct_task_and_preserves_failure(log: Logging) -> None:
    params: Final = GenericLiteLLMParams()
    for transform in (_CONFIG.transform_video_status_retrieve_request, _CONFIG.transform_video_content_request):
        url, data = transform(_TASK, _BASE, params, {})
        assert url == f"{_BASE}tasks?task_ids=sample%2B1%26sub%3Da"
        assert not data
        with pytest.raises(UnsupportedParamsError):
            transform("one,two", _BASE, params, {})
    for state, normalized in (("processing", "in_progress"), ("failed", "failed")):
        response: Final = _response(
            [{"id": "other", "status": "succeeded"}, {"id": _TASK, "status": state, "message": "denied"}]
        )
        result: Final = _CONFIG.transform_video_status_retrieve_response(response, log, "kling")
        assert result.status == normalized
        assert result.error == ({"message": "denied"} if state == "failed" else None)
        assert result.usage is None


@pytest.mark.parametrize(
    ("tasks", "status"),
    [
        ([], 404),
        ([{"id": "other", "status": "processing"}], 404),
        ([{"id": _TASK, "status": "unknown"}], 502),
        (None, 502),
    ],
)
def test_bad_task_response_is_not_success(log: Logging, tasks: object, status: int) -> None:
    with pytest.raises(BaseLLMException) as raised:
        _CONFIG.transform_video_status_retrieve_response(_response(tasks), log, "kling")
    assert raised.value.status_code == status


@pytest.mark.parametrize("state", ["processing", "failed", "succeeded"])
def test_download_requires_a_completed_video(log: Logging, state: str) -> None:
    task: Final = {"id": _TASK, "status": state, "outputs": [{"type": "image", "url": "https://example.org/unused"}]}
    with pytest.raises(BaseLLMException) as raised:
        _CONFIG.transform_video_content_response(_response([task]), log)
    assert raised.value.status_code == (502 if state == "succeeded" else 400)


def test_sdk_user_and_headers_stay_out_of_the_video_payload() -> None:
    def create(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-video-reference"] == "clip"
        assert json.loads(request.content) == {"prompt": _PROMPT, "settings": {"duration": 3, "resolution": "480p"}}
        return httpx.Response(200, json={"code": 0, "data": {"id": _TASK, "status": "submitted"}})

    with httpx.Client(transport=httpx.MockTransport(create)) as client:
        video: Final = litellm.video_generation(
            model=f"kling/{_MODEL}",
            prompt=_PROMPT,
            api_key=uuid4().hex,
            client=HTTPHandler(client=client),
            seconds="3",
            resolution="480p",
            user=uuid4().hex,
            extra_headers={"x-video-reference": "clip"},
        )
    assert extract_original_video_id(video.id) == _TASK


@pytest.mark.parametrize(
    "field",
    ["input_references", "image", "image_url", "reference_images", "characters", "parameters", "contents", "settings"],
)
def test_unsupported_inputs_do_not_turn_into_text_only_creates(field: str) -> None:
    def unexpected(_: httpx.Request) -> httpx.Response:
        pytest.fail("An unsupported input reached the provider.")

    with (
        httpx.Client(transport=httpx.MockTransport(unexpected)) as client,
        pytest.raises(litellm.BadRequestError, match=field),
    ):
        litellm.video_generation(
            model=f"kling/{_MODEL}",
            prompt=_PROMPT,
            api_key=uuid4().hex,
            client=HTTPHandler(client=client),
            extra_body={field: "https://example.org/frame.png" if field == "image_url" else [_FIRST]},
        )


@pytest.mark.parametrize("conflict", ["top-level", "extra-body", "input-reference", "duplicate-frame"])
def test_drop_params_keeps_the_first_supported_frame(conflict: str) -> None:
    def create(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/image-to-video/{_MODEL}"
        assert json.loads(request.content)["contents"] == [
            {"type": "prompt", "text": _PROMPT},
            {"type": "first_frame", "url": "https://example.org/start.png"},
        ]
        return httpx.Response(200, json={"code": 0, "data": {"id": _TASK, "status": "submitted"}})

    references: Final = [{"type": "image_url", "image_url": {"url": "https://example.org/reference.png"}}]
    duplicate: Final = {**_LAST, "frame_type": "first_frame"}
    with httpx.Client(transport=httpx.MockTransport(create)) as client:
        video: Final = litellm.video_generation(
            model=f"kling/{_MODEL}",
            prompt=_PROMPT,
            api_key=uuid4().hex,
            client=HTTPHandler(client=client),
            frame_images=[_FIRST, duplicate] if conflict == "duplicate-frame" else [_FIRST],
            drop_params=True,
            input_reference="https://example.org/other.png" if conflict == "input-reference" else None,
            input_references=references if conflict == "top-level" else None,
            extra_body={"input_references": references, "image_url": "https://example.org/unused.png"}
            if conflict == "extra-body"
            else None,
        )
        assert extract_original_video_id(video.id) == _TASK


@pytest.mark.parametrize("frame", [_LAST, {"frame_type": "first_frame"}])
def test_drop_params_still_requires_a_usable_first_frame(frame: Mapping[str, object]) -> None:
    with pytest.raises(UnsupportedParamsError, match="first_frame"):
        _CONFIG.transform_video_create_request(
            _MODEL, _PROMPT, _BASE, {"frame_images": [frame]}, GenericLiteLLMParams(drop_params=True), {}
        )


@pytest.mark.parametrize("task", [{"status": "submitted"}, {"id": "new", "status": "unknown"}])
def test_an_accepted_unreadable_create_is_unsafe_to_retry(task: Mapping[str, str]) -> None:
    def accepted(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": 0, "data": task})

    with (
        httpx.Client(transport=httpx.MockTransport(accepted)) as client,
        pytest.raises(litellm.BadGatewayError) as failure,
    ):
        litellm.video_generation(
            model=f"kling/{_MODEL}",
            prompt=_PROMPT,
            api_key=uuid4().hex,
            client=HTTPHandler(client=client),
        )
    assert create_may_already_exist(failure.value)


async def test_sync_and_async_download_follow_the_video_output_without_auth(log: Logging) -> None:
    url: Final = "https://1.1.1.1/clip.mp4"
    payload: Final = uuid4().bytes
    task: Final = {"id": _TASK, "status": "succeeded", "outputs": [{"type": "video", "url": url}]}
    response: Final = _response([task])

    def download(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == url
        assert "authorization" not in request.headers
        return httpx.Response(200, content=payload)

    with httpx.Client(transport=httpx.MockTransport(download)) as sync:
        assert _CONFIG.transform_video_content_response(response, log, HTTPHandler(client=sync)) == payload
    async with httpx.AsyncClient(transport=httpx.MockTransport(download)) as client:
        handler: Final = AsyncHTTPHandler(client=client)
        assert await _CONFIG.async_transform_video_content_response(response, log, handler) == payload
    with pytest.raises(UnsupportedParamsError, match="variant"):
        _CONFIG.transform_video_content_request(_TASK, _BASE, GenericLiteLLMParams(), {}, "thumbnail")


@pytest.mark.parametrize(
    ("body", "expected"),
    [('{"code":1102}', 402), ('{"code":1303}', 429), ("too many requests", 429)],
)
def test_only_insufficient_prepaid_balance_changes_a_429(body: str, expected: int) -> None:
    result: Final = _CONFIG.get_error_class(body, 429, {})
    assert result.status_code == expected
    assert result.message == body


def test_business_failure_in_successful_http_response_does_not_create_a_job(log: Logging) -> None:
    response: Final = httpx.Response(200, json={"code": 1102, "message": "unfunded", "request_id": "r-01"})
    with pytest.raises(BaseLLMException, match=r"1102.*r-01") as error:
        _CONFIG.transform_video_create_response(_MODEL, response, log, "kling")
    assert error.value.status_code == 402
