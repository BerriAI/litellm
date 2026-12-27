from typing import Final

import httpx2 as httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_URL: Final = "https://api.vachana.ai/api/v1/tts/inference"
_API_KEY: Final = "gnani-test-key"
_AUDIO: Final = b"ID3gnani-audio"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture(autouse=True)
def gnani_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("GNANI_API_KEY", raising=False)
    monkeypatch.delenv("GNANI_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def _speak(**kwargs: object) -> litellm.types.llms.openai.HttpxBinaryResponseContent:
    return litellm.speech(
        **{"model": "gnani/timbre-v3.0", "input": "Namaste", "voice": "Shivani", "api_key": _API_KEY, **kwargs}
    )


@respx.mock
def test_speech_posts_an_openai_request_to_the_gnani_tts_endpoint():
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    response: Final = _speak()

    assert response.content == _AUDIO
    assert route.calls[-1].request.headers["X-API-Key-ID"] == _API_KEY
    assert _sent_body(route) == {
        "text": "Namaste",
        "model": "timbre-v3.0",
        "voice": "Shivani",
        "audio_config": {"container": "mp3"},
    }


@pytest.mark.parametrize(
    ("response_format", "audio_config"),
    [
        ("mp3", {"container": "mp3"}),
        ("wav", {"container": "wav"}),
        ("opus", {"container": "ogg"}),
        ("pcm", {"container": "raw", "encoding": "linear_pcm", "sample_rate": 24000}),
    ],
)
@respx.mock
def test_speech_maps_openai_response_formats_to_gnani_audio_config(
    response_format: str, audio_config: dict[str, object]
):
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/wav"})
    )

    _speak(response_format=response_format)

    assert _sent_body(route)["audio_config"] == audio_config


@pytest.mark.parametrize("speed", [0.8, 1.2])
@respx.mock
def test_speech_forwards_speed_unchanged(speed: float):
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    _speak(model="gnani/timbre-v2.5", speed=speed)

    assert _sent_body(route)["speed"] == speed


@pytest.mark.parametrize(
    ("model", "speed", "sent"),
    [
        ("gnani/timbre-v3.0", 1.0, True),
        ("gnani/timbre-v3.0", 1.18, True),
        ("gnani/timbre-v2.5", 1.18, False),
        ("gnani/timbre-v3.0", 4.0, False),
        ("gnani/timbre-v3.0", 0.25, False),
        ("gnani/timbre-v4.0", 1.18, True),
        ("gnani/timbre-v3.0", "fast", False),
    ],
)
@respx.mock
def test_speech_drops_a_speed_outside_the_model_range_when_drop_params_is_set(model: str, speed: object, sent: bool):
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    _speak(model=model, speed=speed, drop_params=True)

    assert _sent_body(route).get("speed") == (speed if sent else None)


@respx.mock
def test_speech_reads_the_speed_range_from_the_cost_map_entry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.register_model(
        {
            "gnani/timbre-v9.0": {
                "litellm_provider": "gnani",
                "mode": "audio_speech",
                "provider_specific_entry": {"gnani_min_speed": 0.5, "gnani_max_speed": 2.0},
            }
        }
    )
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    _speak(model="gnani/timbre-v9.0", speed=1.5, drop_params=True)
    sent_inside_registered_range: Final = _sent_body(route).get("speed")
    _speak(model="gnani/timbre-v9.0", speed=2.5, drop_params=True)

    assert (sent_inside_registered_range, _sent_body(route).get("speed")) == (1.5, None)


@respx.mock
def test_speech_forwards_an_out_of_range_speed_for_gnani_to_reject_without_drop_params():
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    _speak(speed=4.0)

    assert _sent_body(route)["speed"] == 4.0


@respx.mock
def test_speech_forwards_language_and_merges_native_audio_config_over_the_mapped_format():
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/wav"})
    )

    _speak(response_format="wav", language="hi-IN", audio_config={"sample_rate": 8000})

    assert _sent_body(route)["language"] == "hi-IN"
    assert _sent_body(route)["audio_config"] == {"container": "wav", "sample_rate": 8000}


@respx.mock
def test_speech_prefers_extra_body_fields_over_top_level_ones():
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/basic"})
    )

    _speak(
        language="en-IN",
        extra_body={"language": "ta-IN", "audio_config": {"container": "mulaw"}},
    )

    assert _sent_body(route)["language"] == "ta-IN"
    assert _sent_body(route)["audio_config"] == {"container": "mulaw"}


def test_speech_rejects_an_audio_config_that_is_not_an_object():
    with pytest.raises(litellm.BadRequestError, match="audio_config"):
        _speak(audio_config="wav")


@pytest.mark.parametrize(("response_format", "named"), [("flac", "'flac'"), ("aac", "'aac'"), ({"type": "mp3"}, "'type'")])
def test_speech_rejects_formats_gnani_cannot_encode(response_format: object, named: str):
    with pytest.raises(litellm.UnsupportedParamsError, match=f"{named}.*mp3, wav, pcm, opus"):
        _speak(response_format=response_format)


def test_speech_rejects_instructions_gnani_cannot_honor():
    with pytest.raises(litellm.UnsupportedParamsError, match="instructions") as raised:
        _speak(instructions="Speak warmly")

    assert "response_format" not in str(raised.value)


@respx.mock
def test_speech_drops_unsupported_params_when_drop_params_is_set():
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    _speak(response_format="flac", instructions="Speak warmly", drop_params=True)

    assert _sent_body(route)["audio_config"] == {"container": "mp3"}
    assert "instructions" not in _sent_body(route)


@pytest.mark.parametrize("voice", [None, "", "  "])
def test_speech_requires_a_voice(voice: str | None):
    with pytest.raises(litellm.BadRequestError, match="voice"):
        _speak(voice=voice)


def test_speech_requires_an_api_key():
    with pytest.raises(litellm.AuthenticationError, match="GNANI_API_KEY"):
        _speak(api_key=None)


@respx.mock
def test_speech_reads_the_key_and_host_from_gnani_environment_variables(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GNANI_API_KEY", "env-key")
    monkeypatch.setenv("GNANI_API_BASE", "https://gnani.internal/")
    route: Final = respx.post("https://gnani.internal/api/v1/tts/inference").mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    _speak(api_key=None)

    assert route.calls[-1].request.headers["X-API-Key-ID"] == "env-key"


@respx.mock
def test_speech_labels_raw_pcm_as_audio():
    respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "application/octet-stream"})
    )

    response: Final = _speak(response_format="pcm")

    assert response.response.headers["content-type"] == "audio/pcm"


@respx.mock
def test_speech_rejects_a_success_status_without_audio():
    respx.post(_URL).mock(return_value=httpx.Response(200, json={"success": False, "message": "busy"}))

    with pytest.raises(litellm.BadGatewayError, match="instead of audio") as error:
        _speak()

    assert error.value.status_code == 502


@pytest.mark.parametrize(
    ("model", "voice", "sent_voice"),
    [
        ("gnani/timbre-v3.0", "alloy", "Shivani"),
        ("gnani/timbre-v3.0", "Onyx", "Shubham"),
        ("gnani/timbre-v2.5", "alloy", "Nalini"),
        ("gnani/timbre-v2.5", "cedar", "Pranav"),
        ("gnani/timbre-v2.5", "Nalini", "Nalini"),
        ("gnani/timbre-v4.0", "alloy", "Shivani"),
    ],
)
@respx.mock
def test_speech_sends_openai_voice_names_as_a_voice_of_the_chosen_timbre_model(
    model: str, voice: str, sent_voice: str
):
    route: Final = respx.post(_URL).mock(
        return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
    )

    _speak(model=model, voice=voice)

    assert _sent_body(route)["voice"] == sent_voice


_REJECTIONS: Final = (
    (400, "Voice 'Nobody' is not supported by model 'timbre-v3.0'", litellm.BadRequestError),
    (401, "Invalid API key", litellm.AuthenticationError),
)


@pytest.mark.parametrize(("status", "message", "error_type"), _REJECTIONS)
@respx.mock
def test_speech_surfaces_gnani_rejections_as_litellm_errors(status: int, message: str, error_type: type[Exception]):
    respx.post(_URL).mock(
        return_value=httpx.Response(status, json={"success": False, "message": message, "status_code": status})
    )

    with pytest.raises(error_type, match=message):
        _speak(voice="Nobody")


@pytest.mark.parametrize(("status", "message", "error_type"), _REJECTIONS)
@pytest.mark.asyncio
@respx.mock
async def test_aspeech_surfaces_gnani_rejections_as_litellm_errors(
    status: int, message: str, error_type: type[Exception]
):
    respx.post(_URL).mock(
        return_value=httpx.Response(status, json={"success": False, "message": message, "status_code": status})
    )

    with pytest.raises(error_type, match=message):
        await litellm.aspeech(model="gnani/timbre-v3.0", input="Namaste", voice="Nobody", api_key=_API_KEY)
