from typing import Final
from unittest.mock import Mock

import math

import httpx
import pytest

import litellm
from litellm.cost_calculator import completion_cost  # pyright: ignore[reportUnknownVariableType]  # region_name is untyped upstream
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.url_utils import SSRFError
from litellm.llms.framera.videos.transformation import FrameraError, FrameraVideoConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.types.videos.utils import decode_video_id_with_provider
from litellm.utils import ProviderConfigManager

API_BASE: Final = "https://api.framera.ai"
MODEL: Final = "odyssey-1-ultra"
IMAGE_URL: Final = "https://example.com/frame.png"
VIDEO_URL: Final = "https://cdn.framera.test/films/film.mp4"
JOB_ID: Final = "3f1c0d2e-0000-4000-8000-000000000001"


@pytest.fixture(autouse=True)
def skip_url_dns_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)


class _FakeClient:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []

    def get(
        self, url: str, headers: dict[str, str] | None = None, params: object = None, **kwargs: object
    ) -> httpx.Response:
        self.calls.append(url)
        return self.responses.pop(0)


class _FakeAsyncClient(_FakeClient):
    async def get(  # pyright: ignore[reportIncompatibleMethodOverride]  # async twin of the sync fake
        self, url: str, headers: dict[str, str] | None = None, params: object = None, **kwargs: object
    ) -> httpx.Response:
        return super().get(url, headers=headers, params=params, **kwargs)


def _job(**fields: object) -> dict[str, object]:
    return {
        "id": JOB_ID,
        "object": "job",
        "status": "queued",
        "model": MODEL,
        "durationSeconds": 10,
        "resolution": "720p",
        "price": {"amount": 1.0, "currency": "usd"},
        "outputs": [],
        "error": None,
        "createdAt": "2026-12-02T10:00:00.000Z",
        "completedAt": None,
        **fields,
    }


def _job_response(body: dict[str, object], status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json=body, request=httpx.Request("GET", f"{API_BASE}/v1/jobs/{JOB_ID}"))


def test_provider_config_is_registered():
    config = ProviderConfigManager.get_provider_video_config(model=MODEL, provider=LlmProviders.FRAMERA)
    assert isinstance(config, FrameraVideoConfig)


def test_map_openai_params_translates_the_openai_video_fields():
    mapped = FrameraVideoConfig().map_openai_params(
        {"seconds": "30", "size": "1920x1080", "input_reference": IMAGE_URL, "user": "u1"},  # pyright: ignore[reportArgumentType]  # input_reference also takes a URL string
        MODEL,
        False,
    )
    assert mapped == {"durationSeconds": 30, "resolution": "1080p", "aspectRatio": "16:9", "image": IMAGE_URL}


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("1080x1920", {"resolution": "1080p", "aspectRatio": "9:16"}),
        ("1280x720", {"resolution": "720p", "aspectRatio": "16:9"}),
        ("720x720", {"resolution": "720p", "aspectRatio": "1:1"}),
        ("854x480", {"resolution": "480p"}),
        ("720P", {"resolution": "720p"}),
        ("big", {}),
    ],
)
def test_map_openai_params_maps_size_to_resolution_and_ratio(size: str, expected: dict[str, str]):
    assert FrameraVideoConfig().map_openai_params({"size": size}, MODEL, False) == expected


def test_map_openai_params_translates_the_native_video_fields():
    mapped = FrameraVideoConfig().map_openai_params(
        {
            "duration": 15,
            "aspect_ratio": "21:9",
            "generate_audio": False,
            "frame_images": [
                {"type": "image_url", "image_url": {"url": IMAGE_URL}, "frame_type": "first_frame"},
                {"type": "image_url", "image_url": {"url": "https://example.com/last.png"}, "frame_type": "last_frame"},
            ],
        },
        MODEL,
        False,
    )
    assert mapped == {
        "durationSeconds": 15,
        "aspectRatio": "21:9",
        "sound": False,
        "image": IMAGE_URL,
        "endImage": "https://example.com/last.png",
    }


def test_map_openai_params_sends_input_references_as_reference_images():
    mapped = FrameraVideoConfig().map_openai_params(
        {"input_references": [{"type": "image_url", "image_url": {"url": IMAGE_URL}}]}, MODEL, False
    )
    assert mapped == {"references": {"images": [IMAGE_URL]}}


def test_map_openai_params_passes_framera_fields_through():
    mapped = FrameraVideoConfig().map_openai_params(
        {"metadata": {"order": "1"}, "webhookUrl": "https://example.com/hook"},  # pyright: ignore[reportArgumentType]  # provider-specific extras
        MODEL,
        False,
    )
    assert mapped == {"metadata": {"order": "1"}, "webhookUrl": "https://example.com/hook"}


def test_map_openai_params_rejects_seed_unless_dropped():
    with pytest.raises(UnsupportedParamsError, match="seed"):
        FrameraVideoConfig().map_openai_params({"seed": 7, "seconds": "5"}, MODEL, False)
    assert FrameraVideoConfig().map_openai_params({"seed": 7, "seconds": "5"}, MODEL, True) == {"durationSeconds": 5}


@pytest.mark.parametrize("seconds", ["2.5", "auto", "nan", float("inf"), True])
def test_map_openai_params_rejects_seconds_that_are_not_whole(seconds: object):
    with pytest.raises(FrameraError, match="whole number") as excinfo:
        FrameraVideoConfig().map_openai_params({"seconds": seconds}, MODEL, False)  # pyright: ignore[reportArgumentType]  # invalid on purpose
    assert excinfo.value.status_code == 400


def test_map_openai_params_needs_an_image_url_not_bytes():
    with pytest.raises(FrameraError, match="image URL"):
        FrameraVideoConfig().map_openai_params({"input_reference": b"bytes"}, MODEL, False)


def test_validate_environment_requires_a_key_and_sends_bearer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FRAMERA_API_KEY", raising=False)
    with pytest.raises(FrameraError, match="FRAMERA_API_KEY") as excinfo:
        FrameraVideoConfig().validate_environment({}, MODEL)
    assert excinfo.value.status_code == 401
    headers = FrameraVideoConfig().validate_environment({"X-Trace": "1"}, MODEL, api_key="fr_live_a")
    assert headers["Authorization"] == "Bearer fr_live_a"
    assert headers["X-Trace"] == "1"
    via_params = FrameraVideoConfig().validate_environment(
        {}, MODEL, litellm_params=GenericLiteLLMParams(api_key="fr_b")
    )
    assert via_params["Authorization"] == "Bearer fr_b"
    monkeypatch.setenv("FRAMERA_API_KEY", "fr_env")
    assert FrameraVideoConfig().validate_environment({}, MODEL)["Authorization"] == "Bearer fr_env"


def test_get_complete_url_defaults_and_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FRAMERA_API_BASE", raising=False)
    assert FrameraVideoConfig().get_complete_url(MODEL, None, {}) == API_BASE
    assert (
        FrameraVideoConfig().get_complete_url(MODEL, "https://proxy.test/framera/", {}) == "https://proxy.test/framera"
    )


def test_create_request_posts_the_film_with_the_model_and_prompt():
    body, files, url = FrameraVideoConfig().transform_video_create_request(
        model=MODEL,
        prompt="a lighthouse keeper in a storm",
        api_base=API_BASE,
        video_create_optional_request_params={"durationSeconds": 10, "prompt": "ignored", "model": "other"},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert url == f"{API_BASE}/v1/videos"
    assert files == []
    assert body == {"durationSeconds": 10, "model": MODEL, "prompt": "a lighthouse keeper in a storm"}


def test_create_response_encodes_the_job_id_and_reports_the_job_price():
    raw = httpx.Response(
        201, json=_job(price={"amount": 1.6, "currency": "usd"}), request=httpx.Request("POST", API_BASE)
    )
    video = FrameraVideoConfig().transform_video_create_response(MODEL, raw, Mock(), "framera")
    decoded = decode_video_id_with_provider(video.id)
    assert decoded.get("video_id") == JOB_ID
    assert decoded.get("custom_llm_provider") == "framera"
    assert video.status == "queued"
    assert video.seconds == "10"
    assert video.usage == {"duration_seconds": 10.0, "video_resolution": "720p", "provider_reported_cost_usd": 1.6}


def test_the_job_price_is_what_litellm_bills():
    raw = httpx.Response(
        201, json=_job(price={"amount": 1.6, "currency": "usd"}), request=httpx.Request("POST", API_BASE)
    )
    video = FrameraVideoConfig().transform_video_create_response(MODEL, raw, Mock(), "framera")
    cost = completion_cost(
        completion_response=video,
        model=f"framera/{MODEL}",
        call_type="create_video",  # pyright: ignore[reportArgumentType]  # CallTypesLiteral lacks the video call types
        custom_llm_provider="framera",
    )
    assert math.isclose(cost, 1.6)


def test_status_request_uses_the_job_id_from_the_encoded_video_id():
    raw = httpx.Response(201, json=_job(), request=httpx.Request("POST", API_BASE))
    video = FrameraVideoConfig().transform_video_create_response(MODEL, raw, Mock(), "framera")
    url, params = FrameraVideoConfig().transform_video_status_retrieve_request(
        video.id, API_BASE, GenericLiteLLMParams(), {}
    )
    assert url == f"{API_BASE}/v1/jobs/{JOB_ID}"
    assert params == {}


@pytest.mark.parametrize(
    ("framera_status", "expected"),
    [
        ("queued", "queued"),
        ("running", "in_progress"),
        ("succeeded", "completed"),
        ("failed", "failed"),
        ("cancelled", "failed"),
    ],
)
def test_status_response_maps_statuses(framera_status: str, expected: str):
    video = FrameraVideoConfig().transform_video_status_retrieve_response(
        _job_response(_job(status=framera_status)), Mock(), "framera"
    )
    assert video.status == expected


def test_status_response_surfaces_the_failure_message():
    video = FrameraVideoConfig().transform_video_status_retrieve_response(
        _job_response(
            _job(status="failed", error={"code": "generation_failed", "message": "The film could not be made"})
        ),
        Mock(),
        "framera",
    )
    assert video.error == {"code": "generation_failed", "message": "The film could not be made"}


def test_content_response_downloads_the_finished_film():
    client = _FakeClient(httpx.Response(200, content=b"mp4-bytes", request=httpx.Request("GET", VIDEO_URL)))
    config = FrameraVideoConfig(sync_client_factory=lambda: client)  # pyright: ignore[reportArgumentType]  # fake stands in for HTTPHandler
    raw = _job_response(_job(status="succeeded", outputs=[{"type": "video", "url": VIDEO_URL}]))
    assert config.transform_video_content_response(raw, Mock()) == b"mp4-bytes"
    assert client.calls == [VIDEO_URL]


@pytest.mark.asyncio
async def test_async_content_response_downloads_the_finished_film():
    client = _FakeAsyncClient(httpx.Response(200, content=b"mp4-bytes", request=httpx.Request("GET", VIDEO_URL)))
    config = FrameraVideoConfig(async_client_factory=lambda: client)  # pyright: ignore[reportArgumentType]  # fake stands in for AsyncHTTPHandler
    raw = _job_response(_job(status="succeeded", outputs=[{"type": "video", "url": VIDEO_URL}]))
    assert await config.async_transform_video_content_response(raw, Mock()) == b"mp4-bytes"
    assert client.calls == [VIDEO_URL]


@pytest.mark.parametrize(
    ("job", "status_code"),
    [
        (_job(status="running"), 409),
        (_job(status="succeeded", outputs=[]), 409),
        (_job(status="failed", error={"code": "generation_failed", "message": "The film could not be made"}), 422),
    ],
)
def test_content_response_refuses_a_film_that_is_not_ready(job: dict[str, object], status_code: int):
    with pytest.raises(FrameraError) as excinfo:
        FrameraVideoConfig(sync_client_factory=lambda: _FakeClient()).transform_video_content_response(  # pyright: ignore[reportArgumentType]  # fake stands in for HTTPHandler
            _job_response(job), Mock()
        )
    assert excinfo.value.status_code == status_code


def test_content_download_blocks_internal_urls(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "user_url_validation", True)
    config = FrameraVideoConfig(sync_client_factory=lambda: _FakeClient())  # pyright: ignore[reportArgumentType]  # fake stands in for HTTPHandler
    raw = _job_response(_job(status="succeeded", outputs=[{"type": "video", "url": "http://169.254.169.254/latest"}]))
    with pytest.raises(SSRFError):
        config.transform_video_content_response(raw, Mock())


def test_error_class_reads_the_framera_error_message():
    error = FrameraVideoConfig().get_error_class(
        '{"error": {"code": "invalid_request", "message": "durationSeconds must be one of 5, 10", "details": null}}',
        400,
        {},
    )
    assert isinstance(error, FrameraError)
    assert error.status_code == 400
    assert error.message == "durationSeconds must be one of 5, 10"
    assert FrameraVideoConfig().get_error_class("gateway timeout", 504, {}).message == "gateway timeout"
