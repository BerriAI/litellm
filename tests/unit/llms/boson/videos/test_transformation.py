from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_KEY: Final = "boson-unit-test"
_VIDEOS: Final = "https://api.boson.ai/v1/videos"
_FACE: Final = "https://example.com/face.png"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


def _video(status: str, error: str | None = None) -> dict[str, object]:
    return {
        "id": "video_8a1f",
        "object": "video",
        "model": "higgs-avatar",
        "status": status,
        "progress": 100 if status in ("completed", "failed") else 0,
        "size": "640x480",
        "created_at": 1765400000,
        "error": error,
    }


@pytest.fixture
def boson_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("BOSON_API_KEY", _KEY)
    monkeypatch.delenv("BOSON_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def test_prompt_becomes_the_text_the_avatar_speaks(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))

        video: Final = litellm.video_generation(
            model="boson/higgs-avatar",
            prompt="Hi, welcome to the demo.",
            ref_image=_FACE,
            size="640x480",
            input_tts={"model": "higgs-tts-3.1", "voice": "louise"},
        )

    assert route.calls[-1].request.headers["authorization"] == f"Bearer {_KEY}"
    assert _sent_body(route) == {
        "model": "higgs-avatar",
        "ref_image": _FACE,
        "size": "640x480",
        "input_tts": {"model": "higgs-tts-3.1", "voice": "louise", "input": "Hi, welcome to the demo."},
    }
    assert video.status == "queued"
    assert video.id != "video_8a1f"


def test_audio_driven_video_sends_no_speech_request(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))

        litellm.video_generation(
            model="boson/higgs-avatar", prompt="", ref_image=_FACE, input="https://example.com/speech.wav"
        )

    assert _sent_body(route) == {
        "model": "higgs-avatar",
        "ref_image": _FACE,
        "input": "https://example.com/speech.wav",
    }


def test_status_and_content_use_the_boson_video_id(boson_env: None):
    with respx.mock:
        respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        status_route: Final = respx.get(f"{_VIDEOS}/video_8a1f").mock(
            return_value=httpx.Response(200, json=_video("completed"))
        )
        content_route: Final = respx.get(f"{_VIDEOS}/video_8a1f/content").mock(
            return_value=httpx.Response(200, content=b"mp4 bytes", headers={"content-type": "video/mp4"})
        )

        created: Final = litellm.video_generation(model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE)
        status: Final = litellm.video_status(video_id=created.id)
        content: Final = litellm.video_content(video_id=created.id)

    assert status_route.called
    assert status.status == "completed"
    assert content_route.called
    assert content == b"mp4 bytes"


def test_a_failed_video_reports_its_error_message(boson_env: None):
    with respx.mock:
        respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        respx.get(f"{_VIDEOS}/video_8a1f").mock(
            return_value=httpx.Response(200, json=_video("failed", error="No face found in ref_image"))
        )

        created: Final = litellm.video_generation(model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE)
        status: Final = litellm.video_status(video_id=created.id)

    assert status.status == "failed"
    assert status.error == {"message": "No face found in ref_image"}


def test_rejects_openai_video_params_boson_cannot_honor(boson_env: None):
    with respx.mock(assert_all_called=False) as mock:
        route: Final = mock.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        with pytest.raises(litellm.UnsupportedParamsError, match="seconds"):
            litellm.video_generation(model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE, seconds="8")

    assert not route.called


def test_drops_unsupported_video_params_when_asked(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))

        litellm.video_generation(
            model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE, seconds="8", drop_params=True
        )

    assert "seconds" not in _sent_body(route)
