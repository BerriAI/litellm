import json
from collections.abc import Iterator, Mapping, Sequence
from email.parser import BytesParser
from email.policy import HTTP
from enum import Enum
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms.aircaps.audio_transcription.transformation import (
    AirCapsAudioTranscriptionConfig,
    AirCapsAudioTranscriptionError,
)

AIRCAPS_URL: Final = "https://api.aircaps.com/v1/audio/transcriptions"
AIRCAPS_API_KEY: Final = "test-aircaps-key"
AUDIO: Final = ("speech.wav", b"RIFF0000WAVEfmt ", "audio/wav")
BARE_REQUEST: Final = {"file": (AUDIO[1],), "model": (b"a5s-async-v1",)}
JSON_RESPONSE: Final = {"text": "I need a table for two tonight.", "usage": {"type": "duration", "seconds": 1.45}}
VERBOSE_RESPONSE: Final = {
    "task": "transcribe",
    "language": "en",
    "duration": 1.5,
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
    assert request.headers["x-aircaps-client"] == "litellm"
    assert request.headers["x-aircaps-client-version"]
    assert _form_fields(request) == {"file": (AUDIO[1],), "model": (b"a5s-async-v1",), "language": (b"es",)}
    assert response.text == JSON_RESPONSE["text"]


@pytest.mark.asyncio
async def test_atranscription_sends_the_same_request(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    response: Final = await litellm.atranscription(model="aircaps/a5s-async-v1", file=AUDIO, language="es")

    request: Final = route.calls.last.request
    assert request.headers["authorization"] == f"Bearer {AIRCAPS_API_KEY}"
    assert request.headers["x-aircaps-client"] == "litellm"
    assert request.headers["x-aircaps-client-version"]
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


def _options(options: Mapping[str, object], in_extra_body: bool) -> Mapping[str, object]:
    return {"extra_body": options} if in_extra_body else options


@pytest.mark.parametrize("option", ["accurate_timestamping", "stream"])
@pytest.mark.parametrize("off", [False, "false", "FALSE", 0, "0", "off", ""])
@pytest.mark.parametrize("in_extra_body", [False, True])
def test_a_true_false_option_aircaps_cannot_honour_is_not_asked_for_when_it_is_off(
    aircaps_env: None, respx_mock: respx.MockRouter, option: str, off: object, in_extra_body: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **_options({option: off}, in_extra_body))

    assert _form_fields(route.calls.last.request) == BARE_REQUEST


@pytest.mark.parametrize("option", ["accurate_timestamping", "stream"])
@pytest.mark.parametrize("on", [True, "true", "TRUE", 1, "1", "yes", "not-a-boolean", ["true"]])
@pytest.mark.parametrize("in_extra_body", [False, True])
def test_a_true_false_option_aircaps_cannot_honour_is_refused_in_every_form_that_is_not_off(
    aircaps_env: None, respx_mock: respx.MockRouter, option: str, on: object, in_extra_body: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{option}`"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **_options({option: on}, in_extra_body))

    assert not route.called


@pytest.mark.parametrize(
    "options",
    [
        {"url": "", "keywords": [], "alignment_mode": " ", "include": [""]},
        {"extra_body": {"url": "", "languages": [], "prompt": "", "alignment_mode": None, "keywords[]": [""]}},
        {"language": "", "keyterms": [], "response_format": ""},
        {"extra_body": {"language": " ", "keyterms": ["", None], "response_format": "", "diarize": None}},
        {"alignment_mode": "speech", "accurate_timestamping": " false "},
        {"extra_body": {"alignment_mode": ["speech"], "accurate_timestamping": ["false", "no"], "stream": " false "}},
        {"extra_body": ""},
        {"extra_body": []},
    ],
)
def test_an_option_left_empty_or_at_its_off_value_is_not_asked_for(
    aircaps_env: None, respx_mock: respx.MockRouter, options: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **options)

    assert _form_fields(route.calls.last.request) == BARE_REQUEST


@pytest.mark.parametrize(
    ("value", "sent"),
    [
        (True, b"true"),
        ("TRUE", b"true"),
        (1, b"true"),
        ("yes", b"true"),
        (["true"], b"true"),
        (False, b"false"),
        ("false", b"false"),
        (0, b"false"),
        ("off", b"false"),
        ("not-a-boolean", b"not-a-boolean"),
    ],
)
@pytest.mark.parametrize("in_extra_body", [False, True])
def test_a_true_false_option_aircaps_reads_is_sent_as_true_or_false_when_it_reads_as_one_and_as_typed_otherwise(
    aircaps_env: None, respx_mock: respx.MockRouter, value: object, sent: bytes, in_extra_body: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **_options({"diarize": value}, in_extra_body))

    assert _form_fields(route.calls.last.request) == {**BARE_REQUEST, "diarize": (sent,)}


def test_an_option_set_on_the_call_wins_over_the_one_in_extra_body(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        language="es",
        keyterms="Dana",
        extra_body={"language": "fr", "keyterms": ["LiteLLM"], "diarize": True},
    )

    assert _form_fields(route.calls.last.request) == {
        **BARE_REQUEST,
        "language": (b"es",),
        "keyterms": (b"Dana",),
        "diarize": (b"true",),
    }


def test_an_empty_option_on_the_call_does_not_hide_the_one_in_extra_body(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        keyterms=[],
        language="",
        extra_body={"keyterms": ["Dana"], "language": "es"},
    )

    assert _form_fields(route.calls.last.request) == {**BARE_REQUEST, "keyterms": (b"Dana",), "language": (b"es",)}


@pytest.mark.parametrize("in_extra_body", [False, True])
def test_a_one_item_list_is_its_item_for_an_option_that_takes_one_value(
    aircaps_env: None, respx_mock: respx.MockRouter, in_extra_body: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)
    as_the_proxy_passes_bracketed_fields: Final = {
        "diarize": ["true"],
        "language": ["es"],
        "accurate_timestamping": ["false"],
    }

    litellm.transcription(
        model="aircaps/a5s-async-v1", file=AUDIO, **_options(as_the_proxy_passes_bracketed_fields, in_extra_body)
    )

    assert _form_fields(route.calls.last.request) == {
        **BARE_REQUEST,
        "diarize": (b"true",),
        "language": (b"es",),
    }


class _Format(str, Enum):
    VERBOSE = "verbose_json"


class _Flag(int, Enum):
    ON = 1


def test_bracketed_list_names_and_enum_values_are_the_plain_option_and_its_value(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=VERBOSE_RESPONSE)

    litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        response_format=_Format.VERBOSE,
        diarize=_Flag.ON,
        extra_body={"keyterms[]": ["LiteLLM", "AirCaps"], "timestamp_granularities[]": ["word"]},
    )

    assert _form_fields(route.calls.last.request) == {
        **BARE_REQUEST,
        "response_format": (b"verbose_json",),
        "diarize": (b"true",),
        "keyterms": (b"LiteLLM", b"AirCaps"),
        "timestamp_granularities[]": (b"word",),
    }


@pytest.mark.parametrize(
    ("name", "value"),
    [("keyterms", {"Dana": 1}), ("keyterms", [["Dana"]]), ("language", b"es"), ("diarize", ["true", "false"])],
)
@pytest.mark.parametrize("in_extra_body", [False, True])
@pytest.mark.parametrize("drop_params", [False, True])
def test_a_value_that_cannot_be_a_form_field_is_a_bad_request_naming_the_option(
    aircaps_env: None, respx_mock: respx.MockRouter, name: str, value: object, in_extra_body: bool, drop_params: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match=f"`{name}` must be text"):
        litellm.transcription(
            model="aircaps/a5s-async-v1", file=AUDIO, drop_params=drop_params, **_options({name: value}, in_extra_body)
        )

    assert not route.called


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


@pytest.mark.parametrize(
    ("failure", "reason"),
    [(httpx.ConnectError("refused"), "no response was received"), (httpx.ReadTimeout("slow"), "the request timed out")],
)
def test_a_request_aircaps_never_answered_says_so_instead_of_naming_an_http_error(
    aircaps_env: None, respx_mock: respx.MockRouter, failure: Exception, reason: str
) -> None:
    respx_mock.post(AIRCAPS_URL).mock(side_effect=failure)

    with pytest.raises(AirCapsAudioTranscriptionError, match=f"^AirCaps AI did not answer: {reason}$"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, max_retries=0)


@pytest.mark.parametrize("status_code", [408, 500])
def test_a_408_or_500_that_aircaps_did_answer_keeps_its_reason(
    aircaps_env: None, respx_mock: respx.MockRouter, status_code: int
) -> None:
    body: Final = {"error": {"type": "api_error", "code": "overloaded", "message": "overloaded, try again"}}
    respx_mock.post(AIRCAPS_URL).respond(status_code=status_code, json=body)

    with pytest.raises(AirCapsAudioTranscriptionError, match=rf"error \(HTTP {status_code}\): overloaded, try again"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, max_retries=0)


@pytest.mark.parametrize("status_code", [408, 500])
def test_a_reply_without_headers_keeps_the_reason_aircaps_gave(status_code: int) -> None:
    body: Final = json.dumps({"error": {"message": "overloaded, try again"}})

    error: Final = AirCapsAudioTranscriptionConfig().get_error_class(body, status_code, {})

    assert str(error) == f"AirCaps AI error (HTTP {status_code}): overloaded, try again"


@pytest.mark.parametrize(
    ("status_code", "message"), [(408, "the request timed out"), (500, "no response was received")]
)
def test_text_that_is_not_an_aircaps_reply_and_came_without_headers_is_never_shown(
    status_code: int, message: str
) -> None:
    error: Final = AirCapsAudioTranscriptionConfig().get_error_class("private-content-marker", status_code, {})

    assert str(error) == f"AirCaps AI did not answer: {message}"


@pytest.mark.parametrize(
    "body", [{"text": "<html>private-content-marker</html>"}, {"content": b"private-content-marker"}]
)
def test_an_error_body_without_the_aircaps_envelope_is_not_shown_to_the_caller(
    aircaps_env: None, respx_mock: respx.MockRouter, body: Mapping[str, str | bytes]
) -> None:
    respx_mock.post(AIRCAPS_URL).respond(status_code=502, **body)

    with pytest.raises(AirCapsAudioTranscriptionError) as error:
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, max_retries=0)

    assert error.value.status_code == 502
    assert "private-content-marker" not in str(error.value)


def test_a_500_reply_that_is_not_an_aircaps_error_is_still_named_as_the_reply_it_was(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(AIRCAPS_URL).respond(status_code=500, text="<html>private-content-marker</html>")

    with pytest.raises(AirCapsAudioTranscriptionError, match=r"^AirCaps AI error \(HTTP 500\)$"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, max_retries=0)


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


REFUSED_OPTIONS: Final = {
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


@pytest.mark.parametrize("param", sorted(REFUSED_OPTIONS))
def test_options_aircaps_cannot_honour_are_refused_by_name(
    aircaps_env: None, respx_mock: respx.MockRouter, param: str
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **{param: REFUSED_OPTIONS[param]})

    assert not route.called


@pytest.mark.parametrize("param", sorted(REFUSED_OPTIONS))
def test_options_aircaps_cannot_honour_are_refused_in_extra_body_too(
    aircaps_env: None, respx_mock: respx.MockRouter, param: str
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match=f"`{param}`"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, extra_body={param: REFUSED_OPTIONS[param]})

    assert not route.called


def test_every_refused_option_in_one_call_is_named(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError) as refusal:
        litellm.transcription(
            model="aircaps/a5s-async-v1", file=AUDIO, stream=True, languages=["en"], keywords=["LiteLLM"]
        )

    assert "`stream`, `languages`, `keywords`" in str(refusal.value)


@pytest.mark.parametrize("drop_globally", [False, True])
def test_drop_params_keeps_every_refused_option_out_of_the_request(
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
        **REFUSED_OPTIONS,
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


@pytest.mark.parametrize("response_format", [["json"], [""], []])
@pytest.mark.parametrize("in_extra_body", [False, True])
def test_a_response_format_given_as_a_list_is_refused_even_when_empty(
    aircaps_env: None, respx_mock: respx.MockRouter, response_format: Sequence[str], in_extra_body: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match="does not support response_format"):
        litellm.transcription(
            model="aircaps/a5s-async-v1", file=AUDIO, **_options({"response_format": response_format}, in_extra_body)
        )

    assert not route.called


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


def test_a_file_without_a_name_is_uploaded_as_audio_wav(aircaps_env: None, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(model="aircaps/a5s-async-v1", file=("private/", AUDIO[1], AUDIO[2]))

    assert b'filename="audio.wav"' in route.calls.last.request.content


@pytest.mark.parametrize("name", ["keyterms[0]", "diarize[x]", "response_format[a]"])
@pytest.mark.parametrize("in_extra_body", [False, True])
def test_an_indexed_form_of_an_option_aircaps_reads_is_a_bad_request_not_a_silent_loss(
    aircaps_env: None, respx_mock: respx.MockRouter, name: str, in_extra_body: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.BadRequestError, match="does not read"):
        litellm.transcription(model="aircaps/a5s-async-v1", file=AUDIO, **_options({name: "Dana"}, in_extra_body))

    assert not route.called


def test_additional_drop_params_also_drops_the_options_named_in_extra_body(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    litellm.transcription(
        model="aircaps/a5s-async-v1",
        file=AUDIO,
        keywords=["LiteLLM"],
        extra_body={"accurate_timestamping": True, "chunking_strategy[type]": "server_vad", "diarize": True},
        additional_drop_params=["keywords", "accurate_timestamping", "chunking_strategy"],
    )

    assert _form_fields(route.calls.last.request) == {**BARE_REQUEST, "diarize": (b"true",)}


@pytest.mark.parametrize("in_extra_body", [False, True])
def test_additional_drop_params_does_not_drop_response_format(
    aircaps_env: None, respx_mock: respx.MockRouter, in_extra_body: bool
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match="does not support response_format='srt'"):
        litellm.transcription(
            model="aircaps/a5s-async-v1",
            file=AUDIO,
            additional_drop_params=["response_format"],
            **_options({"response_format": "srt"}, in_extra_body),
        )

    assert not route.called


@pytest.mark.asyncio
async def test_an_option_aircaps_cannot_honour_is_refused_on_the_async_call_too(
    aircaps_env: None, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(AIRCAPS_URL).respond(json=JSON_RESPONSE)

    with pytest.raises(litellm.UnsupportedParamsError, match="`accurate_timestamping`"):
        await litellm.atranscription(
            model="aircaps/a5s-async-v1", file=AUDIO, extra_body={"accurate_timestamping": "true"}
        )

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
