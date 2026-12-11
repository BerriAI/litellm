from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.llms.xai.text_to_speech.transformation import XAIException, XAITextToSpeechConfig
from litellm.utils import ProviderConfigManager

_AUDIO: Final = b"ID3\x04xai-audio"
_API_BASE: Final = "https://api.x.ai/v1"
_URL: Final = f"{_API_BASE}/tts"
_API_KEY: Final = "xai_test_key_value"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture
def xai_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "xai_key", None)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def _request_body(
    config: XAITextToSpeechConfig, params: dict[str, object], voice: str | None = None
) -> dict[str, object]:
    request: Final = config.transform_text_to_speech_request(
        model="grok-tts",
        input="Hello",
        voice=voice,
        optional_params=params,
        litellm_params={},
        headers={},
    )
    return dict(request["dict_body"])


# --- provider registration -------------------------------------------------------------------


def test_provider_config_manager_returns_the_xai_text_to_speech_config():
    config: Final = ProviderConfigManager.get_provider_text_to_speech_config(
        model="grok-tts", provider=litellm.LlmProviders.XAI
    )

    assert isinstance(config, XAITextToSpeechConfig)


def test_supported_openai_params():
    assert XAITextToSpeechConfig().get_supported_openai_params("grok-tts") == ["voice", "response_format", "speed"]


# --- URL and headers -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, "https://api.x.ai/v1/tts"),
        ("https://api.x.ai", "https://api.x.ai/v1/tts"),
        ("https://api.x.ai/v1", "https://api.x.ai/v1/tts"),
        ("https://api.x.ai/v1/", "https://api.x.ai/v1/tts"),
        ("https://proxy.example/xai", "https://proxy.example/xai/v1/tts"),
    ],
)
def test_get_complete_url(xai_env: None, api_base: str | None, expected: str):
    url: Final = XAITextToSpeechConfig().get_complete_url(model="grok-tts", api_base=api_base, litellm_params={})

    assert url == expected


def test_get_complete_url_reads_the_api_base_environment_variable(xai_env: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XAI_API_BASE", "https://xai-gateway.example")

    url: Final = XAITextToSpeechConfig().get_complete_url(model="grok-tts", api_base=None, litellm_params={})

    assert url == "https://xai-gateway.example/v1/tts"


def test_validate_environment_uses_the_explicit_key(xai_env: None):
    headers: Final = XAITextToSpeechConfig().validate_environment(headers={}, model="grok-tts", api_key=_API_KEY)

    assert headers == {"Authorization": f"Bearer {_API_KEY}", "Content-Type": "application/json"}


def test_validate_environment_falls_back_to_the_environment_variable(xai_env: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XAI_API_KEY", "xai_env_key_value")

    headers: Final = XAITextToSpeechConfig().validate_environment(headers={}, model="grok-tts")

    assert headers["Authorization"] == "Bearer xai_env_key_value"


def test_validate_environment_requires_a_key(xai_env: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "api_key", None)

    with pytest.raises(ValueError, match="xAI API key is required"):
        XAITextToSpeechConfig().validate_environment(headers={}, model="grok-tts")


# --- parameter mapping -----------------------------------------------------------------------


def test_voice_defaults_to_eve():
    voice, _ = XAITextToSpeechConfig().map_openai_params(model="grok-tts", optional_params={}, voice=None)

    assert voice == "eve"


@pytest.mark.parametrize(
    ("voice", "expected"),
    [
        ("rex", "rex"),
        ("  Ara ", "Ara"),
        ("", "eve"),
        ("   ", "eve"),
        ({"voice_id": "custom123"}, "custom123"),
        ({"id": "custom456"}, "custom456"),
        ({"name": "leo"}, "leo"),
        ({"other": "x"}, "eve"),
    ],
)
def test_voice_is_passed_through_not_mapped_to_openai_names(voice: object, expected: str):
    mapped, _ = XAITextToSpeechConfig().map_openai_params(model="grok-tts", optional_params={}, voice=voice)  # pyright: ignore[reportArgumentType]

    assert mapped == expected


def test_language_defaults_to_auto():
    _, params = XAITextToSpeechConfig().map_openai_params(model="grok-tts", optional_params={}, voice="eve")

    assert params["language"] == "auto"


@pytest.mark.parametrize(
    ("optional_params", "kwargs"),
    [
        ({"language": "fr"}, {}),
        ({}, {"language": "fr"}),
        ({}, {"extra_body": {"language": "fr"}}),
        ({"extra_body": {"language": "fr"}}, {}),
    ],
)
def test_language_is_read_from_every_place_a_caller_can_send_it(
    optional_params: dict[str, object], kwargs: dict[str, object]
):
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts", optional_params=optional_params, voice="eve", kwargs=kwargs
    )

    assert params["language"] == "fr"


def test_explicit_language_wins_over_extra_body():
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts",
        optional_params={"language": "de"},
        voice="eve",
        kwargs={"extra_body": {"language": "fr"}},
    )

    assert params["language"] == "de"


@pytest.mark.parametrize("response_format", ["mp3", "wav", "pcm", "mulaw", "alaw", "MP3"])
def test_supported_response_formats_become_the_codec(response_format: str):
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts", optional_params={"response_format": response_format}, voice="eve"
    )

    assert params["codec"] == response_format.lower()


@pytest.mark.parametrize("response_format", ["opus", "aac", "flac"])
def test_unsupported_response_formats_raise_by_default(response_format: str):
    with pytest.raises(UnsupportedParamsError, match="does not support response_format"):
        XAITextToSpeechConfig().map_openai_params(
            model="grok-tts", optional_params={"response_format": response_format}, voice="eve"
        )


@pytest.mark.parametrize("response_format", ["opus", "aac", "flac"])
def test_unsupported_response_formats_are_dropped_when_drop_params_is_set(response_format: str):
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts", optional_params={"response_format": response_format}, voice="eve", drop_params=True
    )

    assert "codec" not in params


def test_unsupported_response_formats_are_dropped_when_global_drop_params_is_set(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "drop_params", True)

    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts", optional_params={"response_format": "flac"}, voice="eve"
    )

    assert "codec" not in params


@pytest.mark.parametrize("speed", [0.7, 1, 1.0, 1.25, 1.5, "1.2"])
def test_speed_inside_the_documented_range_is_forwarded_as_a_float(speed: object):
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts", optional_params={"speed": speed}, voice="eve"
    )

    assert params["speed"] == float(speed)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("speed", [0.69, 1.51, 0, 4.0, -1, "fast", True, [1.0]])
def test_speed_outside_the_documented_range_is_rejected(speed: object):
    with pytest.raises(BadRequestError, match=r"between 0\.7 and 1\.5"):
        XAITextToSpeechConfig().map_openai_params(model="grok-tts", optional_params={"speed": speed}, voice="eve")


def test_instructions_raise_by_default():
    with pytest.raises(UnsupportedParamsError, match="does not support instructions"):
        XAITextToSpeechConfig().map_openai_params(
            model="grok-tts", optional_params={"instructions": "Speak slowly"}, voice="eve"
        )


def test_instructions_are_dropped_when_drop_params_is_set():
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts", optional_params={"instructions": "Speak slowly"}, voice="eve", drop_params=True
    )

    assert "instructions" not in params


def test_xai_specific_params_pass_through():
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts",
        optional_params={"sample_rate": 44100, "bit_rate": 192000},
        voice="eve",
        kwargs={"text_normalization": True, "extra_body": {"optimize_streaming_latency": 2}},
    )

    assert params["sample_rate"] == 44100
    assert params["bit_rate"] == 192000
    assert params["text_normalization"] is True
    assert params["optimize_streaming_latency"] == 2


def test_output_format_object_fills_in_the_codec_and_rates():
    _, params = XAITextToSpeechConfig().map_openai_params(
        model="grok-tts",
        optional_params={"response_format": "wav"},
        voice="eve",
        kwargs={"output_format": {"codec": "mp3", "sample_rate": 16000}},
    )

    assert params["codec"] == "wav"
    assert params["sample_rate"] == 16000


@pytest.mark.parametrize("name", ["with_timestamps", "replace"])
def test_out_of_scope_xai_fields_are_not_forwarded(name: str):
    config: Final = XAITextToSpeechConfig()

    _, params = config.map_openai_params(
        model="grok-tts", optional_params={}, voice="eve", kwargs={name: True, "extra_body": {name: {"a": "b"}}}
    )

    assert name not in params
    assert name not in _request_body(config, params)


def test_map_openai_params_does_not_mutate_the_callers_dicts():
    optional_params: Final = {"response_format": "wav", "speed": 1.2, "extra_body": {"language": "fr"}}
    snapshot: Final = {**optional_params, "extra_body": dict(optional_params["extra_body"])}

    XAITextToSpeechConfig().map_openai_params(model="grok-tts", optional_params=optional_params, voice="eve")

    assert optional_params == snapshot


# --- request body ----------------------------------------------------------------------------


def test_request_body_has_no_model_field_and_uses_xai_names():
    config: Final = XAITextToSpeechConfig()
    voice, params = config.map_openai_params(model="grok-tts", optional_params={}, voice=None)

    body: Final = _request_body(config, params, voice)

    assert body == {"text": "Hello", "voice_id": "eve", "language": "auto"}


def test_request_body_maps_every_param():
    config: Final = XAITextToSpeechConfig()
    voice, params = config.map_openai_params(
        model="grok-tts",
        optional_params={"response_format": "mp3", "speed": 1.2},
        voice="rex",
        kwargs={
            "language": "pt-BR",
            "sample_rate": 44100,
            "bit_rate": 192000,
            "text_normalization": True,
            "optimize_streaming_latency": 1,
        },
    )

    body: Final = _request_body(config, params, voice)

    assert body == {
        "text": "Hello",
        "voice_id": "rex",
        "language": "pt-BR",
        "output_format": {"codec": "mp3", "sample_rate": 44100, "bit_rate": 192000},
        "speed": 1.2,
        "text_normalization": True,
        "optimize_streaming_latency": 1,
    }


def test_request_body_omits_output_format_when_nothing_selects_one():
    config: Final = XAITextToSpeechConfig()
    voice, params = config.map_openai_params(model="grok-tts", optional_params={"speed": 1.0}, voice="eve")

    assert "output_format" not in _request_body(config, params, voice)


def test_request_body_keeps_false_and_zero_values():
    body: Final = _request_body(
        XAITextToSpeechConfig(), {"text_normalization": False, "optimize_streaming_latency": 0}, "eve"
    )

    assert body["text_normalization"] is False
    assert body["optimize_streaming_latency"] == 0


def test_request_headers_are_json():
    request: Final = XAITextToSpeechConfig().transform_text_to_speech_request(
        model="grok-tts", input="Hello", voice="eve", optional_params={}, litellm_params={}, headers={}
    )

    assert request["headers"] == {"Content-Type": "application/json"}


# --- response and errors ---------------------------------------------------------------------


@pytest.mark.parametrize("content_type", ["audio/mpeg", "audio/wav", "audio/pcm", "audio/basic", "audio/alaw"])
def test_response_keeps_the_audio_bytes_and_content_type(content_type: str):
    raw_response: Final = httpx.Response(
        200, content=_AUDIO, headers={"content-type": content_type}, request=httpx.Request("POST", _URL)
    )

    response: Final = XAITextToSpeechConfig().transform_text_to_speech_response(
        model="grok-tts",
        raw_response=raw_response,
        logging_obj=None,  # pyright: ignore[reportArgumentType]
    )

    assert response.content == _AUDIO
    assert response.response.headers["content-type"] == content_type


@pytest.mark.parametrize("status_code", [400, 401, 404, 429, 500, 503])
def test_error_response_becomes_an_xai_exception(status_code: int):
    raw_response: Final = httpx.Response(
        status_code, text="unknown voice", headers={"x-trace": "abc"}, request=httpx.Request("POST", _URL)
    )

    with pytest.raises(XAIException) as exc_info:
        XAITextToSpeechConfig().transform_text_to_speech_response(
            model="grok-tts",
            raw_response=raw_response,
            logging_obj=None,  # pyright: ignore[reportArgumentType]
        )

    assert exc_info.value.status_code == status_code
    assert exc_info.value.message == "unknown voice"


def test_get_error_class_returns_an_xai_exception():
    error: Final = XAITextToSpeechConfig().get_error_class("bad", 429, {"retry-after": "3"})

    assert isinstance(error, XAIException)
    assert error.status_code == 429
    assert error.message == "bad"


# --- litellm.speech / litellm.aspeech with a mocked HTTP transport -----------------------------


def test_speech_calls_the_xai_tts_endpoint(xai_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )

        response: Final = litellm.speech(
            model="xai/grok-tts",
            input="Hello",
            voice="eve",
            response_format="wav",
            speed=1.2,
            language="en",
            api_key=_API_KEY,
        )

        assert response.content == _AUDIO
        request: Final = route.calls[-1].request
        assert request.headers["authorization"] == f"Bearer {_API_KEY}"
        assert _sent_body(route) == {
            "text": "Hello",
            "voice_id": "eve",
            "language": "en",
            "output_format": {"codec": "wav"},
            "speed": 1.2,
        }


def test_speech_without_a_voice_uses_eve_and_auto_language(xai_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model="xai/grok-tts", input="Hello", api_key=_API_KEY)

        assert _sent_body(route) == {"text": "Hello", "voice_id": "eve", "language": "auto"}


def test_speech_reads_the_key_from_the_environment(xai_env: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XAI_API_KEY", "xai_env_key_value")
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model="xai/grok-tts", input="Hello", voice="eve")

        assert route.calls[-1].request.headers["authorization"] == "Bearer xai_env_key_value"


def test_speech_honours_an_api_base_override(xai_env: None):
    with respx.mock:
        route: Final = respx.post("https://xai-gateway.example/v1/tts").mock(
            return_value=httpx.Response(200, content=_AUDIO)
        )

        litellm.speech(
            model="xai/grok-tts", input="Hello", voice="eve", api_base="https://xai-gateway.example", api_key=_API_KEY
        )

        assert route.called


def test_speech_rejects_an_unsupported_format_before_calling_xai(xai_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(UnsupportedParamsError):
            litellm.speech(model="xai/grok-tts", input="Hello", voice="eve", response_format="flac", api_key=_API_KEY)

        assert not route.called


@pytest.mark.parametrize(
    ("status_code", "exception_type"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (404, litellm.NotFoundError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
        (503, litellm.ServiceUnavailableError),
    ],
)
def test_speech_maps_http_errors_to_litellm_exceptions(xai_env: None, status_code: int, exception_type: type):
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(status_code, text="error from xai"))

        with pytest.raises(exception_type) as exc_info:
            litellm.speech(model="xai/grok-tts", input="Hello", voice="eve", api_key=_API_KEY, max_retries=0)

        assert "error from xai" in str(exc_info.value)


@pytest.mark.asyncio
async def test_aspeech_calls_the_xai_tts_endpoint(xai_env: None):
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/mpeg"})
        )

        response: Final = await litellm.aspeech(
            model="xai/grok-tts", input="Hello", voice="leo", language="de", api_key=_API_KEY
        )

        assert response.content == _AUDIO
        assert _sent_body(route) == {"text": "Hello", "voice_id": "leo", "language": "de"}


@pytest.mark.asyncio
async def test_aspeech_maps_rate_limits_to_litellm_exceptions(xai_env: None):
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(429, text="slow down"))

        with pytest.raises(litellm.RateLimitError):
            await litellm.aspeech(model="xai/grok-tts", input="Hello", voice="eve", api_key=_API_KEY, max_retries=0)


# --- cost ------------------------------------------------------------------------------------


def test_grok_tts_cost_map_row_is_priced_per_character(local_model_cost_map: None):
    row: Final = litellm.model_cost["xai/grok-tts"]

    assert row["mode"] == "audio_speech"
    assert row["litellm_provider"] == "xai"
    assert row["input_cost_per_character"] == pytest.approx(15.0 / 1_000_000)


def test_speech_tracks_cost_per_character(xai_env: None, local_model_cost_map: None):
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = litellm.speech(model="xai/grok-tts", input="a" * 1000, voice="eve", api_key=_API_KEY)

        assert response._hidden_params["response_cost"] == pytest.approx(1000 * 0.000015)
