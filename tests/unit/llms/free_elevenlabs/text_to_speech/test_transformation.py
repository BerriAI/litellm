import socket
from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_URL: Final = "http://127.0.0.1:8790/v1/audio/speech"
_API_KEY: Final = "free-elevenlabs-test-key"
_AUDIO: Final = b"ID3free-elevenlabs-audio"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture(autouse=True)
def free_elevenlabs_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("FREE_ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("FREE_ELEVENLABS_API_BASE", raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def _speak(**kwargs: object) -> litellm.types.llms.openai.HttpxBinaryResponseContent:
    return litellm.speech(
        **{"model": "free-elevenlabs/tts-1", "input": "Hello from LiteLLM", "voice": "alloy", **kwargs}
    )


def _audio_route(url: str = _URL, content_type: str = "audio/mpeg", content: bytes = _AUDIO) -> respx.Route:
    return respx.post(url).mock(
        return_value=httpx.Response(
            200,
            content=content,
            headers={
                "content-type": content_type,
                "X-FreeElevenLabs-Provider": "edge",
                "X-FreeElevenLabs-Voice": "en-US-AriaNeural",
                "X-FreeElevenLabs-Commercial-Rights": "free_tier",
            },
        )
    )


@respx.mock
def test_speech_posts_an_openai_request_to_the_local_default_endpoint_without_a_key():
    route: Final = _audio_route()

    response: Final = _speak()

    assert response.content == _AUDIO
    assert response.response.headers["x-freeelevenlabs-provider"] == "edge"
    assert route.calls[-1].request.headers.get("authorization") is None
    assert route.calls[-1].request.headers["content-type"] == "application/json"
    assert _sent_body(route) == {
        "model": "tts-1",
        "input": "Hello from LiteLLM",
        "voice": "alloy",
        "response_format": "mp3",
    }


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("openai/tts-1", "free-elevenlabs"),
        ("free-elevenlabs/tts-1", "openai"),
    ],
)
def test_speech_rejects_a_provider_prefix_that_conflicts_with_the_requested_provider(
    model: str, custom_llm_provider: str
):
    with pytest.raises(litellm.BadRequestError, match="conflicts with custom_llm_provider"):
        _speak(model=model, custom_llm_provider=custom_llm_provider)


@respx.mock
def test_speech_accepts_a_bare_model_with_an_explicit_free_elevenlabs_provider():
    route: Final = _audio_route()

    _speak(model="tts-1", custom_llm_provider="free-elevenlabs")

    assert _sent_body(route)["model"] == "tts-1"


@respx.mock
def test_speech_treats_a_voice_name_in_the_model_route_as_the_voice():
    route: Final = _audio_route()

    _speak(model="free-elevenlabs/nova", voice=None)

    assert _sent_body(route) == {
        "model": "tts-1",
        "input": "Hello from LiteLLM",
        "voice": "nova",
        "response_format": "mp3",
    }


@respx.mock
def test_speech_sends_provider_pinned_models_and_dict_voices():
    route: Final = _audio_route(content_type="audio/wav")

    _speak(model="free-elevenlabs/kokoro", voice={"voice_id": "af_heart"}, response_format="wav", speed=1.25)

    assert _sent_body(route) == {
        "model": "kokoro",
        "input": "Hello from LiteLLM",
        "voice": "af_heart",
        "response_format": "wav",
        "speed": 1.25,
    }


@respx.mock
def test_speech_defaults_an_empty_voice_to_alloy():
    route: Final = _audio_route()

    _speak(voice="  ")

    assert _sent_body(route)["voice"] == "alloy"


def test_speech_rejects_a_voice_object_without_a_voice_name():
    with pytest.raises(litellm.BadRequestError, match="voice_id, id, or name"):
        _speak(voice={"language": "en"})


@pytest.mark.parametrize(
    "api_base",
    [
        "http://127.0.0.1:8790",
        "http://127.0.0.1:8790/v1",
        "http://127.0.0.1:8790/v1/",
        "http://127.0.0.1:8790/v1/audio",
        "http://127.0.0.1:8790/v1/audio/speech",
        "http://127.0.0.1:8790/v1/audio/speech/",
    ],
)
@respx.mock
def test_speech_normalizes_api_base_to_the_speech_endpoint(api_base: str):
    route: Final = _audio_route()

    _speak(api_base=api_base)

    assert route.called
    assert _sent_body(route)["model"] == "tts-1"


@respx.mock
def test_speech_reads_the_key_and_host_from_free_elevenlabs_environment_variables(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "http://localhost:9999")
    route: Final = _audio_route("http://localhost:9999/v1/audio/speech")

    _speak()

    assert route.calls[-1].request.headers["authorization"] == "Bearer env-key"


@respx.mock
def test_speech_prefers_explicit_key_and_base_over_environment_variables(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "http://localhost:9999/v1")
    route: Final = _audio_route("http://localhost:8888/v1/audio/speech")

    _speak(api_key=_API_KEY, api_base="http://localhost:8888/v1")

    assert route.calls[-1].request.headers["authorization"] == f"Bearer {_API_KEY}"


@respx.mock
def test_speech_withholds_the_environment_key_from_a_different_origin(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")
    route: Final = _audio_route("http://localhost:8888/v1/audio/speech")

    _speak(api_base="http://localhost:8888/v1")

    assert route.calls[-1].request.headers.get("authorization") is None


@respx.mock
def test_speech_sends_the_environment_key_to_the_configured_origin(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "http://localhost:9999/v1")
    route: Final = _audio_route("http://localhost:9999/v1/audio/speech")

    _speak(api_base="http://localhost:9999")

    assert route.calls[-1].request.headers["authorization"] == "Bearer env-key"


def test_speech_rejects_a_cleartext_remote_api_base():
    with pytest.raises(litellm.BadRequestError, match="must use https for a remote host"):
        _speak(api_base="http://tts.example.com/v1")


def test_speech_rejects_a_cleartext_remote_environment_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "http://192.168.1.10:8790/v1")

    with pytest.raises(litellm.BadRequestError, match="must use https for a remote host"):
        _speak()


@respx.mock
def test_speech_accepts_an_https_remote_api_base():
    route: Final = _audio_route("https://tts.example.com/v1/audio/speech")

    _speak(api_key=_API_KEY, api_base="https://tts.example.com/v1")

    assert route.calls[-1].request.headers["authorization"] == f"Bearer {_API_KEY}"


@respx.mock
def test_speech_accepts_an_ipv6_loopback_api_base():
    route: Final = _audio_route("http://[::1]:8790/v1/audio/speech")

    _speak(api_base="http://[::1]:8790/v1")

    assert route.called


@respx.mock
def test_speech_hides_upstream_failure_diagnostics_behind_a_generic_5xx_message():
    respx.post(_URL).mock(
        return_value=httpx.Response(
            502,
            json={
                "detail": {
                    "message": "all providers failed",
                    "failures": ["edge: not configured (set EDGE_TTS_ENABLED)", "kokoro: free quota exhausted"],
                }
            },
        )
    )

    with pytest.raises(litellm.BadGatewayError, match="Free ElevenLabs request failed with status 502") as error:
        _speak()

    assert "EDGE_TTS_ENABLED" not in str(error.value)
    assert "quota exhausted" not in str(error.value)


@pytest.mark.parametrize(
    ("response_format", "content_type", "content"),
    [
        ("mp3", "audio/mpeg", _AUDIO),
        ("wav", "audio/wav", _AUDIO),
        ("opus", "audio/ogg", _AUDIO),
        ("flac", "audio/flac", _AUDIO),
        ("pcm", "application/octet-stream", _AUDIO),
        ("srt", "application/x-subrip", b"1\n00:00:00,000 --> 00:00:01,000\nHello\n"),
        ("vtt", "text/vtt", b"WEBVTT\n\n00:00.000 --> 00:01.000\nHello\n"),
    ],
)
@respx.mock
def test_speech_forwards_audio_and_subtitle_response_formats(response_format: str, content_type: str, content: bytes):
    route: Final = _audio_route(content_type=content_type, content=content)

    response: Final = _speak(response_format=response_format)

    assert response.content == content
    assert _sent_body(route)["response_format"] == response_format


@respx.mock
def test_speech_normalizes_response_format_case():
    route: Final = _audio_route()

    _speak(response_format="MP3")

    assert _sent_body(route)["response_format"] == "mp3"


@pytest.mark.parametrize("speed", [0.25, 1.5, 4.0, 10.0])
@respx.mock
def test_speech_forwards_numeric_speed_for_the_server_to_clamp(speed: float):
    route: Final = _audio_route()

    _speak(speed=speed)

    assert _sent_body(route)["speed"] == speed


@pytest.mark.parametrize("speed", ["fast", True])
def test_speech_rejects_a_non_numeric_speed(speed: object):
    with pytest.raises(litellm.UnsupportedParamsError, match="speed"):
        _speak(speed=speed)


@respx.mock
def test_speech_drops_a_non_numeric_speed_when_drop_params_is_set():
    route: Final = _audio_route()

    _speak(speed="fast", drop_params=True)

    assert "speed" not in _sent_body(route)


def test_speech_rejects_response_formats_free_elevenlabs_cannot_encode():
    with pytest.raises(litellm.UnsupportedParamsError, match="aac.*flac, mp3, opus, pcm, srt, vtt, wav"):
        _speak(response_format="aac")


def test_speech_rejects_instructions_free_elevenlabs_cannot_honor():
    with pytest.raises(litellm.UnsupportedParamsError, match="instructions") as raised:
        _speak(instructions="Speak warmly")

    assert "response_format" not in str(raised.value)


@pytest.mark.parametrize("timestamps_kwargs", [{"timestamps": True}, {"extra_body": {"timestamps": True}}])
def test_speech_rejects_timestamps_that_would_change_the_response_shape(timestamps_kwargs: dict[str, object]):
    with pytest.raises(litellm.UnsupportedParamsError, match="timestamps.*srt or vtt"):
        _speak(**timestamps_kwargs)


@respx.mock
def test_speech_drops_unsupported_params_when_drop_params_is_set():
    route: Final = _audio_route()

    _speak(response_format="aac", instructions="Speak warmly", timestamps=True, drop_params=True)

    assert _sent_body(route) == {
        "model": "tts-1",
        "input": "Hello from LiteLLM",
        "voice": "alloy",
        "response_format": "mp3",
    }


@respx.mock
def test_speech_uses_a_registered_cost_map_model_as_a_server_model(local_model_cost_map: None):
    litellm.register_model(
        {
            "free-elevenlabs/custom-tts": {
                "litellm_provider": "free-elevenlabs",
                "mode": "audio_speech",
                "input_cost_per_character": 0.0,
                "supported_endpoints": ["/v1/audio/speech"],
            }
        }
    )
    litellm.get_model_info.cache_clear()
    route: Final = _audio_route()

    _speak(model="free-elevenlabs/custom-tts", voice=None)

    assert _sent_body(route)["model"] == "custom-tts"
    assert _sent_body(route)["voice"] == "alloy"


@respx.mock
def test_speech_rejects_a_success_status_without_audio_or_subtitles():
    respx.post(_URL).mock(return_value=httpx.Response(200, json={"audio_base64": "AAAA", "segments": []}))

    with pytest.raises(litellm.BadGatewayError, match="instead of audio") as error:
        _speak()

    assert error.value.status_code == 502


_REJECTIONS: Final = (
    (400, {"detail": "unknown voice: Nobody"}, litellm.BadRequestError, "unknown voice: Nobody"),
    (400, {"detail": "unknown model: nope"}, litellm.BadRequestError, "unknown model: nope"),
    (401, {"detail": "invalid or missing API key"}, litellm.AuthenticationError, "invalid or missing API key"),
    (413, {"detail": "input exceeds 4096 characters"}, litellm.BadRequestError, "input exceeds 4096 characters"),
    (
        422,
        {"detail": [{"loc": ["body", "speed"], "msg": "Input should be a valid number", "type": "float_parsing"}]},
        litellm.BadRequestError,
        "Input should be a valid number",
    ),
    (
        502,
        {
            "detail": {
                "message": "all providers failed",
                "failures": ["edge: not configured (set EDGE_TTS_ENABLED)", "kokoro: free quota exhausted"],
            }
        },
        litellm.BadGatewayError,
        "Free ElevenLabs request failed with status 502",
    ),
)


@pytest.mark.parametrize(("status", "payload", "error_type", "message"), _REJECTIONS)
@respx.mock
def test_speech_surfaces_free_elevenlabs_rejections_as_litellm_errors(
    status: int, payload: dict[str, object], error_type: type[Exception], message: str
):
    respx.post(_URL).mock(return_value=httpx.Response(status, json=payload))

    with pytest.raises(error_type, match=message):
        _speak(model="free-elevenlabs/nope" if status == 400 and "model" in message else "free-elevenlabs/tts-1")


@pytest.mark.asyncio
@respx.mock
async def test_aspeech_posts_to_the_same_endpoint_and_returns_audio():
    route: Final = _audio_route()

    response: Final = await litellm.aspeech(
        model="free-elevenlabs/tts-1", input="Hello from LiteLLM", voice="alloy", response_format="opus"
    )

    assert response.content == _AUDIO
    assert _sent_body(route)["response_format"] == "opus"


@pytest.mark.asyncio
@respx.mock
async def test_aspeech_surfaces_free_elevenlabs_rejections_as_litellm_errors():
    respx.post(_URL).mock(return_value=httpx.Response(401, json={"detail": "invalid or missing API key"}))

    with pytest.raises(litellm.AuthenticationError, match="invalid or missing API key"):
        await litellm.aspeech(model="free-elevenlabs/tts-1", input="Hello from LiteLLM", voice="alloy")


@respx.mock
def test_speech_rejects_an_upstream_redirect_to_an_internal_service():
    respx.post(_URL).mock(
        return_value=httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
    )
    internal: Final = respx.get("http://169.254.169.254/latest/meta-data/").mock(
        return_value=httpx.Response(200, text="internal-only", headers={"content-type": "text/plain"})
    )

    with pytest.raises(litellm.BadGatewayError, match="does not follow redirects") as error:
        _speak()

    assert error.value.status_code == 502
    assert "internal-only" not in str(error.value)
    assert internal.called, "the shared client followed the redirect, so the provider must reject its history"


@pytest.mark.parametrize(
    "api_base",
    [
        "https://169.254.169.254/v1",
        "https://169.254.170.2/v1",
        "https://[fe80::1]/v1",
        "https://[fd00:ec2::254]/v1",
        "https://metadata.google.internal/v1",
        "http://169.254.169.254/v1",
    ],
)
def test_speech_rejects_link_local_and_metadata_api_bases(api_base: str):
    with pytest.raises(litellm.BadRequestError, match="link-local or cloud metadata"):
        _speak(api_base=api_base)


_TEAM_MODEL_INFO: Final = {"id": "team-deployment-1", "team_id": "team-1"}


def test_speech_rejects_a_team_deployment_without_its_own_api_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "https://tts.example.com/v1")
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")

    with pytest.raises(litellm.BadRequestError, match="team deployments must set their own api_base"):
        _speak(model_info=_TEAM_MODEL_INFO)


@pytest.mark.parametrize(
    "api_base",
    [
        "https://10.0.0.5/v1",
        "https://192.168.1.10/v1",
        "https://[::1]/v1",
        "http://127.0.0.1:8790/v1",
        "https://localhost/v1",
    ],
)
def test_speech_rejects_a_team_deployment_on_a_private_or_loopback_api_base(api_base: str):
    with pytest.raises(litellm.BadRequestError, match="public https api_base"):
        _speak(api_base=api_base, model_info=_TEAM_MODEL_INFO)


@respx.mock
def test_speech_withholds_the_environment_key_from_a_team_deployment(monkeypatch: pytest.MonkeyPatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "https://tts.example.com/v1")
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")
    route: Final = _audio_route("https://tts.example.com/v1/audio/speech")

    _speak(api_base="https://tts.example.com/v1", model_info=_TEAM_MODEL_INFO)

    assert route.calls[-1].request.headers.get("authorization") in ("", None)


@respx.mock
def test_speech_sends_a_team_deployments_own_key(monkeypatch: pytest.MonkeyPatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "https://tts.example.com/v1")
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")
    route: Final = _audio_route("https://tts.example.com/v1/audio/speech")

    _speak(api_base="https://tts.example.com/v1", api_key="team-key", model_info=_TEAM_MODEL_INFO)

    assert route.calls[-1].request.headers["authorization"] == "Bearer team-key"


@respx.mock
def test_speech_keeps_the_environment_fallback_for_a_deployment_without_a_team(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FREE_ELEVENLABS_API_BASE", "https://tts.example.com/v1")
    monkeypatch.setenv("FREE_ELEVENLABS_API_KEY", "env-key")
    route: Final = _audio_route("https://tts.example.com/v1/audio/speech")

    _speak(model_info={"id": "admin-deployment-1"})

    assert route.calls[-1].request.headers["authorization"] == "Bearer env-key"


@respx.mock
def test_speech_rejects_a_response_larger_than_the_size_limit():
    _audio_route(content=b"x" * (32 * 1024 * 1024 + 1))

    with pytest.raises(litellm.BadGatewayError, match="size limit") as error:
        _speak()

    assert error.value.status_code == 502


@respx.mock
def test_speech_streams_audio_when_the_caller_requests_streaming():
    _audio_route()

    response: Final = _speak(stream=True)

    assert b"".join(response.iter_bytes()) == _AUDIO


@respx.mock
def test_speech_rejects_an_oversized_declared_length_before_streaming_the_body():
    respx.post(_URL).mock(
        return_value=httpx.Response(
            200,
            content=_AUDIO,
            headers={"content-type": "audio/mpeg", "content-length": str(32 * 1024 * 1024 + 1)},
        )
    )

    with pytest.raises(litellm.BadGatewayError, match="size limit"):
        _speak(stream=True)


@pytest.mark.parametrize(
    "content_type", ["audio/mpeg, text/html", "audio/mpeg,text/html", "audio/", "audio/mpeg/extra"]
)
@respx.mock
def test_speech_rejects_an_ambiguous_response_content_type(content_type: str):
    _audio_route(content_type=content_type)

    with pytest.raises(litellm.BadGatewayError, match="instead of audio"):
        _speak()


@respx.mock
def test_speech_accepts_a_content_type_with_parameters():
    _audio_route(content_type="audio/mpeg; charset=binary")

    response: Final = _speak()

    assert response.content == _AUDIO


@respx.mock
def test_speech_bounds_an_oversized_upstream_error_body():
    respx.post(_URL).mock(return_value=httpx.Response(400, json={"detail": "x" * 100_000}))

    with pytest.raises(litellm.BadRequestError) as error:
        _speak()

    assert len(str(error.value)) < 20_000


@respx.mock
def test_speech_withholds_a_deployment_key_from_an_overridden_endpoint():
    route: Final = _audio_route("https://caller.example.com/v1/audio/speech")

    _speak(
        api_key="deployment-key",
        api_base="https://caller.example.com/v1",
        metadata={"api_base": "https://tts.example.com/v1", "deployment": "free-elevenlabs/tts-1"},
    )

    assert route.calls[-1].request.headers.get("authorization") in ("", None)


@respx.mock
def test_speech_sends_a_deployment_key_to_its_configured_endpoint():
    route: Final = _audio_route("https://tts.example.com/v1/audio/speech")

    _speak(
        api_key="deployment-key",
        api_base="https://tts.example.com/v1",
        metadata={"api_base": "https://tts.example.com/v1", "deployment": "free-elevenlabs/tts-1"},
    )

    assert route.calls[-1].request.headers["authorization"] == "Bearer deployment-key"


@respx.mock
def test_speech_withholds_a_deployment_key_when_the_caller_redirects_without_a_key():
    route: Final = _audio_route("https://caller.example.com/v1/audio/speech")

    _speak(
        api_key="deployment-key",
        api_base="https://caller.example.com/v1",
        proxy_server_request={"body": {"api_base": "https://caller.example.com/v1"}},
    )

    assert route.calls[-1].request.headers.get("authorization") in ("", None)


@respx.mock
def test_speech_sends_the_callers_key_when_the_caller_redirects_with_one():
    route: Final = _audio_route("https://caller.example.com/v1/audio/speech")

    _speak(
        api_key="caller-key",
        api_base="https://caller.example.com/v1",
        proxy_server_request={"body": {"api_base": "https://caller.example.com/v1", "api_key": "caller-key"}},
    )

    assert route.calls[-1].request.headers["authorization"] == "Bearer caller-key"


@respx.mock
def test_speech_sends_the_callers_key_when_the_proxy_marks_it_supplied():
    route: Final = _audio_route("https://caller.example.com/v1/audio/speech")

    _speak(
        api_key="caller-key",
        api_base="https://caller.example.com/v1",
        proxy_server_request={"body": {"api_base": "https://caller.example.com/v1"}, "credential_fields": ("api_key",)},
    )

    assert route.calls[-1].request.headers["authorization"] == "Bearer caller-key"


@respx.mock
def test_speech_sends_an_explicit_key_without_router_metadata():
    route: Final = _audio_route("https://caller.example.com/v1/audio/speech")

    _speak(api_key="caller-key", api_base="https://caller.example.com/v1")

    assert route.calls[-1].request.headers["authorization"] == "Bearer caller-key"


@pytest.mark.parametrize(
    "api_base",
    [
        "https://127.1/v1",
        "https://2130706433/v1",
        "https://0x7f000001/v1",
        "https://0177.0.0.1/v1",
    ],
)
def test_speech_rejects_a_team_deployment_on_a_short_form_loopback_base(api_base: str):
    with pytest.raises(litellm.BadRequestError, match="public https api_base"):
        _speak(api_base=api_base, model_info=_TEAM_MODEL_INFO)


@pytest.mark.parametrize("api_base", ["https://2852039166/v1", "https://169.254.43518/v1"])
def test_speech_rejects_short_form_metadata_bases(api_base: str):
    with pytest.raises(litellm.BadRequestError, match="link-local or cloud metadata"):
        _speak(api_base=api_base)


def _resolve_to(monkeypatch: pytest.MonkeyPatch, *addresses: str) -> None:
    infos: Final = tuple((socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443)) for address in addresses)
    monkeypatch.setattr(
        "litellm.llms.free_elevenlabs.text_to_speech.transformation.socket.getaddrinfo",
        lambda *args, **kwargs: list(infos),
    )


def test_speech_rejects_a_team_deployment_whose_host_resolves_privately(monkeypatch: pytest.MonkeyPatch):
    _resolve_to(monkeypatch, "10.0.0.5")

    with pytest.raises(litellm.BadRequestError, match="public https api_base"):
        _speak(api_base="https://sneaky.example.com/v1", model_info=_TEAM_MODEL_INFO)


def test_speech_rejects_a_team_deployment_whose_host_does_not_resolve(monkeypatch: pytest.MonkeyPatch):
    def _fail(*args: object, **kwargs: object) -> object:
        raise socket.gaierror("name or service not known")

    monkeypatch.setattr("litellm.llms.free_elevenlabs.text_to_speech.transformation.socket.getaddrinfo", _fail)

    with pytest.raises(litellm.BadRequestError, match="public https api_base"):
        _speak(api_base="https://missing.example.com/v1", model_info=_TEAM_MODEL_INFO)


def test_speech_rejects_a_host_resolving_to_a_metadata_address(monkeypatch: pytest.MonkeyPatch):
    _resolve_to(monkeypatch, "169.254.169.254")

    with pytest.raises(litellm.BadRequestError, match="link-local or cloud metadata"):
        _speak(api_base="https://sneaky.example.com/v1")


@respx.mock
def test_speech_accepts_a_team_deployment_whose_host_resolves_publicly(monkeypatch: pytest.MonkeyPatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    route: Final = _audio_route("https://tts.example.com/v1/audio/speech")

    _speak(api_base="https://tts.example.com/v1", api_key="team-key", model_info=_TEAM_MODEL_INFO)

    assert route.calls[-1].request.headers["authorization"] == "Bearer team-key"


def test_speech_closes_a_rejected_streaming_response():
    from litellm.llms.free_elevenlabs.text_to_speech.transformation import (
        FreeElevenLabsException,
        FreeElevenLabsTextToSpeechConfig,
    )

    response: Final = httpx.Response(
        200,
        stream=httpx.ByteStream(b"not audio"),
        headers={"content-type": "text/html"},
        request=httpx.Request("POST", _URL),
    )
    assert not response.is_closed

    with pytest.raises(FreeElevenLabsException, match="instead of audio"):
        FreeElevenLabsTextToSpeechConfig().transform_text_to_speech_response(
            model="tts-1", raw_response=response, logging_obj=object()
        )

    assert response.is_closed


@pytest.mark.asyncio
async def test_aspeech_closes_a_rejected_streaming_response():
    from litellm.llms.free_elevenlabs.text_to_speech.transformation import (
        FreeElevenLabsException,
        FreeElevenLabsTextToSpeechConfig,
    )

    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"not audio"

    response: Final = httpx.Response(
        200,
        stream=_Stream(),
        headers={"content-type": "audio/mpeg", "content-length": str(64 * 1024 * 1024)},
        request=httpx.Request("POST", _URL),
    )
    assert not response.is_closed

    with pytest.raises(FreeElevenLabsException, match="size limit"):
        await FreeElevenLabsTextToSpeechConfig().async_transform_text_to_speech_response(
            model="tts-1", raw_response=response, logging_obj=object()
        )

    assert response.is_closed


def test_free_elevenlabs_models_are_listed_as_free_audio_speech_models():
    info: Final = litellm.get_model_info(model="free-elevenlabs/tts-1")

    assert (info["litellm_provider"], info["mode"], info["input_cost_per_character"]) == (
        "free-elevenlabs",
        "audio_speech",
        0.0,
    )
    assert "free-elevenlabs/tts-1" in litellm.free_elevenlabs_models
    assert "free-elevenlabs/tts-1" in litellm.models_by_provider["free-elevenlabs"]
