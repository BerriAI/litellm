from collections.abc import Iterator, Mapping, Sequence
from email.parser import BytesParser
from email.policy import HTTP
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms.aircaps.audio_transcription.transformation import AirCapsAudioTranscriptionError

AIRCAPS_URL: Final = "https://api.aircaps.com/v1/audio/transcriptions"
AIRCAPS_API_KEY: Final = "test-aircaps-key"
AUDIO: Final = ("speech.wav", b"RIFF0000WAVEfmt ", "audio/wav")
JSON_RESPONSE: Final = {"text": "I need a table for two tonight.", "usage": {"type": "duration", "seconds": 1.45}}
VERBOSE_RESPONSE: Final = {
    "task": "transcribe",
    "language": "en",
    "duration": 1.45,
    "text": "Hi. Hello.",
    "segments": [
        {"id": 0, "start": 0.1, "end": 0.5, "text": "Hi.", "speaker": 0, "speaker_label": "speaker_0"},
        {"id": 1, "start": 0.7, "end": 1.4, "text": "Hello.", "speaker": 1, "speaker_label": "speaker_1"},
    ],
    "words": [
        {"word": "Hi.", "start": 0.1, "end": 0.5, "speaker": 0, "speaker_label": "speaker_0"},
        {"word": "Hello.", "start": 0.7, "end": 1.4, "speaker": 1, "speaker_label": "speaker_1"},
    ],
    "usage": {"type": "duration", "seconds": 1.45},
}


@pytest.fixture
def aircaps_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("AIRCAPS_API_KEY", AIRCAPS_API_KEY)
    monkeypatch.delenv("AIRCAPS_API_BASE", raising=False)
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)
    monkeypatch.setattr(litellm, "sync_transport", None, raising=False)
    yield
    client_cache.flush_cache()


def _form_fields(request: httpx.Request) -> Mapping[str, Sequence[bytes]]:
    message: Final = BytesParser(policy=HTTP).parsebytes(
        f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.content
    )
    parts: Final = tuple(
        (part.get_param("name", header="content-disposition"), part.get_payload(decode=True))
        for part in message.iter_parts()
    )
    return {name: tuple(value for key, value in parts if key == name) for name, _ in parts}


def _rate() -> float:
    return litellm.get_model_info("aircaps/a5s-async-v1")["input_cost_per_second"]


def test_transcription_sends_the_audio_to_the_openai_compatible_endpoint(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    response: Final = litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, language="es")

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {AIRCAPS_API_KEY}"
    assert _form_fields(request) == {"file": (AUDIO[1],), "model": (b"a5s-async-v1",), "language": (b"es",)}
    assert response.text == JSON_RESPONSE["text"]


@pytest.mark.asyncio
async def test_atranscription_sends_the_same_request(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    response: Final = await litellm.atranscription(model="aircaps/a5s-async-v1", file=AUDIO, language="es")

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {AIRCAPS_API_KEY}"
    assert _form_fields(request) == {"file": (AUDIO[1],), "model": (b"a5s-async-v1",), "language": (b"es",)}
    assert response.text == JSON_RESPONSE["text"]


def test_speakers_word_timings_and_aircaps_options_reach_aircaps_and_come_back(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=VERBOSE_RESPONSE)

    response: Final = litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
        diarize=True,
        keyterms=["LiteLLM", "AirCaps"],
        smart_format=True,
    )

    fields: Final = _form_fields(route.calls.last.request)
    assert fields["response_format"] == (b"verbose_json",)
    assert fields["timestamp_granularities[]"] == (b"word", b"segment")
    assert fields["diarize"] == (b"true",)
    assert fields["keyterms"] == (b"LiteLLM", b"AirCaps")
    assert fields["smart_format"] == (b"true",)
    assert response["segments"] == VERBOSE_RESPONSE["segments"]
    assert response["words"] == VERBOSE_RESPONSE["words"]
    assert response["duration"] == VERBOSE_RESPONSE["duration"]


def test_options_in_extra_body_are_sent_as_form_fields(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, extra_body={"large_meeting": True})

    fields: Final = _form_fields(route.calls.last.request)
    assert fields["large_meeting"] == (b"true",)
    assert "extra_body" not in fields


def test_an_option_set_to_false_or_spelled_with_brackets_is_handled_like_the_plain_one(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        accurate_timestamping=False,
        extra_body={"keyterms[]": ["LiteLLM", "AirCaps"], "timestamp_granularities[]": ["word"]},
    )

    assert _form_fields(route.calls.last.request) == {
        "file": (AUDIO[1],),
        "model": (b"a5s-async-v1",),
        "keyterms": (b"LiteLLM", b"AirCaps"),
        "timestamp_granularities[]": (b"word",),
    }


@pytest.mark.parametrize(
    ("requested_format", "sent_format"),
    [(None, None), ("json", (b"json",)), ("text", (b"json",)), ("verbose_json", (b"verbose_json",))],
)
def test_spend_is_the_billed_seconds_times_the_model_rate_in_every_format(
    aircaps_env: None,
    local_model_cost_map: None,
    respx_mock: respx.MockRouter,
    requested_format: str | None,
    sent_format: tuple[bytes, ...] | None,
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(
        json=VERBOSE_RESPONSE if requested_format == "verbose_json" else JSON_RESPONSE
    )

    response: Final = litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, response_format=requested_format)

    assert _form_fields(route.calls.last.request).get("response_format") == sent_format
    cost: Final = litellm.completion_cost(
        completion_response=response, model="aircaps/a5s-async-v1", call_type="transcription"
    )
    assert cost == pytest.approx(JSON_RESPONSE["usage"]["seconds"] * _rate())


def test_api_base_from_the_environment_is_used(
    aircaps_env: None, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIRCAPS_API_BASE", "https://aircaps.example.test/v1/")
    route: Final = respx_mock.post("https://aircaps.example.test/v1/audio/transcriptions").respond(json=JSON_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO)

    assert route.called


@pytest.mark.parametrize(
    ("status_code", "body", "error_type", "message"),
    [
        (
            401,
            {"error": {"type": "authentication_error", "code": "unauthorized", "message": "invalid API key"}},
            litellm.AuthenticationError,
            "invalid API key",
        ),
        (
            400,
            {"error": {"type": "invalid_request_error", "code": "invalid_audio", "message": "unsupported format"}},
            litellm.BadRequestError,
            "unsupported format",
        ),
    ],
)
@pytest.mark.asyncio
async def test_aircaps_refusals_map_to_litellm_errors_with_the_aircaps_reason(
    aircaps_env: None,
    respx_mock: respx.MockRouter,
    status_code: int,
    body: Mapping[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    respx_mock.post(AIRCAPS_URL).respond(status_code=status_code, json=body)

    with pytest.raises(error_type, match=message):
        await litellm.atranscription(model="aircaps/a5s-async-v1", file=AUDIO)


def test_an_error_body_without_the_aircaps_envelope_is_not_shown_to_the_caller(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(AIRCAPS_URL).respond(status_code=502, text="<html>private-content-marker</html>")

    with pytest.raises(AirCapsAudioTranscriptionError) as error:
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, max_retries=0)

    assert error.value.status_code == 502
    assert "private-content-marker" not in str(error.value)


@pytest.mark.parametrize("body", ["<html>gateway</html>", '{"usage": {"type": "duration", "seconds": 1.0}}'])
def test_a_success_body_without_a_transcript_is_an_error_not_an_empty_transcript(
    aircaps_env: None, respx_mock: respx.MockRouter, body: str
) -> None:
    respx_mock.post(AIRCAPS_URL).respond(status_code=200, text=body)

    with pytest.raises(AirCapsAudioTranscriptionError, match="could not read") as error:
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO)

    assert error.value.status_code == 502


@pytest.mark.asyncio
async def test_missing_api_key_is_an_authentication_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIRCAPS_API_KEY", raising=False)

    with pytest.raises(litellm.AuthenticationError, match="AIRCAPS_API_KEY"):
        await litellm.atranscription(model="aircaps/a5s-async-v1", file=AUDIO)


def test_missing_api_key_is_an_authentication_error_on_the_sync_call_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIRCAPS_API_KEY", raising=False)

    with pytest.raises(litellm.AuthenticationError, match="AIRCAPS_API_KEY"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO)


UNSUPPORTED_PARAMS: Final = {
    "prompt": "names: Dana",
    "temperature": 0,
    "stream": True,
    "languages": ["en", "es"],
    "keywords": ["LiteLLM"],
    "include": ["logprobs"],
    "chunking_strategy": "auto",
    "known_speaker_names": ["Dana"],
    "known_speaker_references": ["data:audio/wav;base64,UklGRg=="],
    "url": "https://example.test/speech.wav",
    "source_url": "https://example.test/speech.wav",
    "audio_url": "https://example.test/speech.wav",
    "accurate_timestamping": True,
    "alignment_mode": "lyrics",
}


@pytest.mark.parametrize("param", sorted(UNSUPPORTED_PARAMS))
def test_openai_params_aircaps_does_not_have_are_refused_by_name(
    aircaps_env: None, respx_mock: respx.MockRouter, param: str
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **{param: UNSUPPORTED_PARAMS[param]})

    assert not route.called


@pytest.mark.parametrize("param", sorted(UNSUPPORTED_PARAMS))
def test_openai_params_aircaps_does_not_have_are_refused_in_extra_body_too(
    aircaps_env: None, respx_mock: respx.MockRouter, param: str
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, extra_body={param: UNSUPPORTED_PARAMS[param]})

    assert not route.called


def test_every_unsupported_openai_param_in_one_call_is_named(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        litellm.transcription(
            model="aircaps/a5s-async-v1", file=AUDIO, stream=True, languages=["en"], keywords=["LiteLLM"]
        )

    assert "`stream`, `languages`, `keywords`" in str(refusal.value)


@pytest.mark.parametrize("drop_globally", [False, True])
def test_drop_params_keeps_every_unsupported_openai_param_out_of_the_request(
    aircaps_env: None, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, drop_globally: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    response: Final = litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        language="es",
        keyterms=["LiteLLM"],
        extra_body={"keywords": ["LiteLLM"], "prompt": "names: Dana"},
        **UNSUPPORTED_PARAMS,
        **({} if drop_globally else {"drop_params": True}),
    )

    assert _form_fields(route.calls.last.request) == {
        "file": (AUDIO[1],),
        "model": (b"a5s-async-v1",),
        "language": (b"es",),
        "keyterms": (b"LiteLLM",),
    }
    assert response.text == JSON_RESPONSE["text"]


def test_stream_false_is_the_complete_transcript_aircaps_returns(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    response: Final = litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, stream=False)

    assert _form_fields(route.calls.last.request) == {"file": (AUDIO[1],), "model": (b"a5s-async-v1",)}
    assert response.text == JSON_RESPONSE["text"]


def test_only_fields_aircaps_reads_are_sent(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        smart_format=True,
        extra_headers={"X-Trace": "abc"},
        additional_drop_params=["keywords"],
        keywords=["LiteLLM"],
        organization="org-1",
        seed=7,
        aws_access_key_id="another-provider-credential",
        extra_body={"large_meeting": True, "azure_ad_token": "another-provider-credential"},
    )

    assert _form_fields(route.calls.last.request) == {
        "file": (AUDIO[1],),
        "model": (b"a5s-async-v1",),
        "smart_format": (b"true",),
        "large_meeting": (b"true",),
    }


@pytest.mark.parametrize("response_format", ["srt", "vtt", "diarized_json"])
@pytest.mark.parametrize("in_extra_body", [False, True])
@pytest.mark.parametrize("drop", ["off", "per request", "global"])
def test_a_response_format_aircaps_does_not_have_is_refused_and_never_dropped(
    aircaps_env: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    response_format: str,
    in_extra_body: bool,
    drop: str,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop == "global")
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)
    options: Final = {"response_format": response_format}

    with pytest.raises(litellm.UnsupportedParamsError, match=response_format):
        litellm.transcription(
            model="aircaps/a5s-async-v1",
            file=AUDIO,
            **({"extra_body": options} if in_extra_body else options),
            **({"drop_params": True} if drop == "per request" else {}),
        )

    assert not route.called


@pytest.mark.parametrize(
    "options",
    [
        {"chunking_strategy[type]": "server_vad"},
        {"extra_body": {"chunking_strategy[type]": "server_vad"}},
        {"extra_body": {"stream": "not-a-boolean"}},
    ],
)
def test_a_bracketed_or_malformed_form_of_an_unsupported_param_is_refused_too(
    aircaps_env: None, respx_mock: respx.MockRouter, options: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"`(chunking_strategy|stream)` is not supported"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **options)

    assert not route.called


@pytest.mark.parametrize("extra_body", ["diarize", ["diarize"], {1: "x"}])
def test_an_extra_body_that_is_not_an_object_with_string_keys_is_a_bad_request(
    aircaps_env: None, respx_mock: respx.MockRouter, extra_body: object
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="`extra_body` must be an object"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, extra_body=extra_body)

    assert not route.called


@pytest.mark.parametrize("path", ["/home/dana/private/call.wav", "C:\\Users\\dana\\private\\call.wav"])
def test_only_the_base_name_of_a_local_file_is_sent(aircaps_env: None, respx_mock: respx.MockRouter, path: str) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=(path, AUDIO[1], AUDIO[2]))

    assert b'filename="call.wav"' in route.calls.last.request.content
    assert b"private" not in route.calls.last.request.content


def test_only_the_transcript_fields_of_the_response_are_returned(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(AIRCAPS_URL).respond(json={**VERBOSE_RESPONSE, "model": "other", "request_note": "internal"})

    response: Final = litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, response_format="verbose_json")

    assert response["segments"] == VERBOSE_RESPONSE["segments"]
    assert response["language"] == VERBOSE_RESPONSE["language"]
    assert "request_note" not in response.model_dump()
    assert response.model_dump().get("model") != "other"


def test_response_format_in_extra_body_reaches_aircaps(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=VERBOSE_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, extra_body={"response_format": "verbose_json"})

    assert _form_fields(route.calls.last.request)["response_format"] == (b"verbose_json",)
