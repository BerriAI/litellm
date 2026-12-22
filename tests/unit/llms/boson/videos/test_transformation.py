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


def _video(status: str, error: str | None = None, size: str = "448x768") -> dict[str, object]:
    return {
        "id": "video_8a1f",
        "object": "video",
        "model": "higgs-avatar",
        "status": status,
        "progress": 100 if status in ("completed", "failed") else 0,
        "size": size,
        "created_at": 1765400000,
        "error": error,
    }


def _box(kind: bytes, body: bytes) -> bytes:
    return (8 + len(body)).to_bytes(4, "big") + kind + body


def _mp4(milliseconds: int) -> bytes:
    movie_header: Final = bytes(12) + (1000).to_bytes(4, "big") + milliseconds.to_bytes(4, "big") + bytes(80)
    return _box(b"ftyp", b"isom") + _box(b"moov", _box(b"mvhd", movie_header)) + _box(b"mdat", bytes(200_000))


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
            size="448x768",
            input_tts={"model": "higgs-tts-3.1", "voice": "louise"},
        )

    assert route.calls[-1].request.headers["authorization"] == f"Bearer {_KEY}"
    assert _sent_body(route) == {
        "model": "higgs-avatar",
        "ref_image": _FACE,
        "size": "448x768",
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
            return_value=httpx.Response(200, content=_mp4(6000), headers={"content-type": "video/mp4"})
        )

        created: Final = litellm.video_generation(model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE)
        status: Final = litellm.video_status(video_id=created.id)
        content: Final = litellm.video_content(video_id=created.id)

    assert status_route.called
    assert status.status == "completed"
    assert content_route.called
    assert content == _mp4(6000)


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


_RATES: Final = {
    "input_cost_per_character": {"higgs-tts-3.1": 0.001, "higgs-tts-3": 0.002},
    "sizes": {"320x576": 0.01, "768x448": 0.02, "640x1152": 0.03},
}


@pytest.fixture
def boson_rates(boson_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, rate in _RATES["input_cost_per_character"].items():
        monkeypatch.setitem(
            litellm.model_cost,
            f"boson/{name}",
            {"litellm_provider": "boson", "mode": "audio_speech", "input_cost_per_character": rate},
        )
    monkeypatch.setitem(
        litellm.model_cost,
        "boson/higgs-avatar",
        {
            "litellm_provider": "boson",
            "mode": "video_generation",
            "output_cost_per_second": 0.05,
            **{f"output_cost_per_second_{size}": rate for size, rate in _RATES["sizes"].items()},
        },
    )


def test_a_preset_avatar_and_its_output_size_reach_boson(boson_env: None):
    with respx.mock:
        route: Final = respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))

        litellm.video_generation(
            model="boson/higgs-avatar",
            prompt="Hello",
            avatar_id="builtin_claire_v1",
            tier="hd",
            orientation="landscape",
        )

    sent: Final = _sent_body(route)
    assert {key: sent[key] for key in ("avatar_id", "tier", "orientation")} == {
        "avatar_id": "builtin_claire_v1",
        "tier": "hd",
        "orientation": "landscape",
    }
    assert "ref_image" not in sent


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("size", "rate"), [("320x576", 0.01), ("768x448", 0.02), ("640x1152", 0.03), ("999x999", 0.05), (None, 0.05)]
)
async def test_a_finished_video_costs_its_length_at_its_size(
    boson_rates: None, is_async: bool, size: str | None, rate: float
):
    with respx.mock:
        respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        respx.get(f"{_VIDEOS}/video_8a1f").mock(
            return_value=httpx.Response(200, json={**_video("completed"), "size": size})
        )
        content_route: Final = respx.get(f"{_VIDEOS}/video_8a1f/content").mock(
            return_value=httpx.Response(200, content=_mp4(6500))
        )
        created: Final = litellm.video_generation(model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE)
        status: Final = (
            await litellm.avideo_status(video_id=created.id) if is_async else litellm.video_status(video_id=created.id)
        )

    assert content_route.calls[-1].request.headers["authorization"] == f"Bearer {_KEY}"
    assert status.seconds == "6.5"
    assert status.hidden_params["response_cost"] == pytest.approx(6.5 * rate)


@pytest.mark.parametrize("is_async", [False, True])
async def test_reading_the_length_stops_once_it_is_known(boson_rates: None, is_async: bool):
    read: Final[list[int]] = []

    class _Body(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __iter__(self):
            for start in range(0, len(_mp4(1000)), 4096):
                read.append(start)
                yield _mp4(1000)[start : start + 4096]

        async def __aiter__(self):
            for chunk in self:
                yield chunk

    with respx.mock:
        respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        respx.get(f"{_VIDEOS}/video_8a1f").mock(return_value=httpx.Response(200, json=_video("completed")))
        respx.get(f"{_VIDEOS}/video_8a1f/content").mock(return_value=httpx.Response(200, stream=_Body()))
        created: Final = litellm.video_generation(model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE)
        status: Final = (
            await litellm.avideo_status(video_id=created.id) if is_async else litellm.video_status(video_id=created.id)
        )

    assert status.seconds == "1.0"
    assert read == [0]


def test_a_finished_video_without_a_readable_length_still_returns(boson_rates: None):
    with respx.mock:
        respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        respx.get(f"{_VIDEOS}/video_8a1f").mock(return_value=httpx.Response(200, json=_video("completed")))
        respx.get(f"{_VIDEOS}/video_8a1f/content").mock(return_value=httpx.Response(200, content=b"not an mp4"))
        created: Final = litellm.video_generation(model="boson/higgs-avatar", prompt="Hello", ref_image=_FACE)
        status: Final = litellm.video_status(video_id=created.id)

    assert status.status == "completed"
    assert status.seconds is None


@pytest.mark.parametrize(
    ("speech", "cost"),
    [
        (None, 0.009),
        ({"model": "higgs-tts-3"}, 0.018),
        ({"model": "a-voice-model-without-a-price"}, 0.0),
    ],
)
def test_a_text_driven_video_pays_for_its_speech_when_created(
    boson_rates: None, speech: dict[str, object] | None, cost: float
):
    with respx.mock:
        respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        created: Final = litellm.video_generation(
            model="boson/higgs-avatar",
            prompt="<|emotion:elation|>Hi, there",
            ref_image=_FACE,
            **({"input_tts": speech} if speech else {}),
        )

    assert created.status == "queued"
    assert (created.hidden_params.get("response_cost") or 0.0) == pytest.approx(cost)


def test_speech_without_a_model_pays_the_default_models_rate(boson_rates: None):
    with respx.mock:
        respx.post(_VIDEOS).mock(return_value=httpx.Response(200, json=_video("queued")))
        created: Final = litellm.video_generation(
            model="boson/higgs-avatar", prompt="", ref_image=_FACE, input_tts={"input": "Hello"}
        )

    assert created.hidden_params["response_cost"] == pytest.approx(5 * 0.001)
