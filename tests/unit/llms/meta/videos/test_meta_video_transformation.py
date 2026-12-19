"""Muse Video on the Meta Model API: OpenAI's video job routes, created from a JSON body that takes
`duration` and `ratio` in place of OpenAI's `seconds` and `size`."""

import json

import httpx
import pytest

import litellm
from litellm.cost.video.calculator import default_video_cost_calculator
from litellm.types.videos.utils import decode_video_id_with_provider

META_VIDEOS_URL = "https://api.meta.ai/v1/videos"
MODEL = "meta/muse-video-2.0"
META_MODEL = "muse-video-2.0"
JOB_ID = "video_abc123"
PROMPT = "A lighthouse keeper climbs the spiral stairs at dawn."
MP4_BYTES = b"\x00\x00\x00\x18ftypmp42"


def _meta_video(status: str = "queued", seconds: str = "10", size: str = "1280x720") -> dict:
    """The job body documented at https://dev.meta.ai/docs/muse-video (read 2026-12-16)."""
    return {
        "type": "video",
        "id": JOB_ID,
        "object": "video",
        "model": META_MODEL,
        "status": status,
        "progress": 100 if status == "completed" else 0,
        "created_at": 1797465600,
        "size": size,
        "seconds": seconds,
    }


@pytest.fixture
def meta_key(monkeypatch) -> str:
    key = "meta-test-key"
    monkeypatch.delenv("META_API_BASE", raising=False)
    monkeypatch.setenv("META_API_KEY", key)
    monkeypatch.setattr(litellm, "api_key", None)
    return key


def _created_body(respx_mock, **request: object) -> dict:
    respx_mock.post(META_VIDEOS_URL).mock(return_value=httpx.Response(200, json=_meta_video()))
    litellm.video_generation(model=MODEL, prompt=PROMPT, **request)
    return json.loads(respx_mock.calls.last.request.content)


def test_openai_seconds_and_size_reach_meta_as_json_duration_and_ratio(meta_key, respx_mock):
    body = _created_body(respx_mock, seconds="6", size="720x1280", user="end-user-hash")

    request = respx_mock.calls.last.request
    assert request.headers["Authorization"] == f"Bearer {meta_key}"
    assert request.headers["Content-Type"] == "application/json"
    assert body == {
        "model": META_MODEL,
        "prompt": PROMPT,
        "duration": 6,
        "ratio": "9:16",
        "safety_identifier": "end-user-hash",
    }


def test_duration_and_aspect_ratio_win_over_seconds_and_size(meta_key, respx_mock):
    body = _created_body(respx_mock, duration=12, aspect_ratio="21:9", seconds="6", size="720x1280")

    assert body == {"model": META_MODEL, "prompt": PROMPT, "duration": 12, "ratio": "21:9"}


def test_meta_reference_fields_go_through_extra_body(meta_key, respx_mock):
    previous_video = {"video_id": "video_previous"}
    reference_images = [{"file_id": "file-abc123"}]

    body = _created_body(
        respx_mock, extra_body={"previous_video": previous_video, "reference_images": reference_images}
    )

    assert body == {
        "model": META_MODEL,
        "prompt": PROMPT,
        "previous_video": previous_video,
        "reference_images": reference_images,
    }


@pytest.mark.parametrize(
    "request_params",
    [
        pytest.param({"size": "1920x1080"}, id="size-meta-does-not-render"),
        pytest.param({"seconds": "4.5"}, id="fractional-seconds"),
        pytest.param({"input_reference": b"\x89PNG"}, id="multipart-reference-file"),
        pytest.param({"seed": 7}, id="seed"),
    ],
)
def test_a_field_meta_cannot_take_is_rejected_before_any_request(meta_key, respx_mock, request_params):
    with pytest.raises(litellm.UnsupportedParamsError, match=next(iter(request_params))):
        litellm.video_generation(model=MODEL, prompt=PROMPT, **request_params)

    assert not respx_mock.calls


def test_drop_params_sends_the_job_without_the_fields_meta_cannot_take(meta_key, respx_mock):
    body = _created_body(respx_mock, size="1920x1080", seed=7, seconds="4", drop_params=True)

    assert body == {"model": META_MODEL, "prompt": PROMPT, "duration": 4}


def test_a_missing_key_fails_before_any_request(monkeypatch, respx_mock):
    monkeypatch.delenv("META_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)

    with pytest.raises(Exception, match="META_API_KEY"):
        litellm.video_generation(model=MODEL, prompt=PROMPT)

    assert not respx_mock.calls


def test_the_created_job_is_billed_for_the_seconds_meta_reports(meta_key, respx_mock):
    respx_mock.post(META_VIDEOS_URL).mock(return_value=httpx.Response(200, json=_meta_video(seconds="10")))

    response = litellm.video_generation(model=MODEL, prompt=PROMPT)

    per_second = litellm.get_model_info(MODEL)["output_cost_per_second"]
    assert per_second > 0
    assert response.usage == {"duration_seconds": 10.0}
    assert default_video_cost_calculator(
        model=MODEL, duration_seconds=response.usage["duration_seconds"], custom_llm_provider="meta"
    ) == pytest.approx(10 * per_second)


def test_the_returned_id_polls_and_downloads_the_job_from_meta(meta_key, respx_mock):
    respx_mock.post(META_VIDEOS_URL).mock(return_value=httpx.Response(200, json=_meta_video()))
    respx_mock.get(f"{META_VIDEOS_URL}/{JOB_ID}").mock(
        return_value=httpx.Response(200, json=_meta_video(status="completed"))
    )
    respx_mock.get(f"{META_VIDEOS_URL}/{JOB_ID}/content").mock(return_value=httpx.Response(200, content=MP4_BYTES))

    created = litellm.video_generation(model=MODEL, prompt=PROMPT)
    polled = litellm.video_status(video_id=created.id)
    content = litellm.video_content(video_id=created.id)

    assert decode_video_id_with_provider(created.id) == {
        "custom_llm_provider": "meta",
        "model_id": META_MODEL,
        "video_id": JOB_ID,
    }
    assert polled.status == "completed"
    assert decode_video_id_with_provider(polled.id)["custom_llm_provider"] == "meta"
    assert content == MP4_BYTES
    assert all(call.request.headers["Authorization"] == f"Bearer {meta_key}" for call in respx_mock.calls)
