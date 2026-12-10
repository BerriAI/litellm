import base64
import json
from typing import Final

import pytest

from litellm.llms.gnani.text_to_speech.transformation import GnaniTextToSpeechConfig
from litellm.llms.gnani.text_to_speech.websocket import (
    ProtocolError,
    ProviderEvent,
    SynthesisRequest,
    SynthesisState,
    provider_event,
    synthesis_request,
    websocket_target,
)


@pytest.mark.parametrize("model", ("gnani/timbre-v2.5", "gnani/timbre-v3.0"))
@pytest.mark.parametrize("container", ("raw", "wav", "mp3", "ogg", "mulaw", "alaw"))
def test_native_audio_options_and_omitted_defaults_reach_the_provider(model: str, container: str) -> None:
    body: Final = {
        "text": "Hello [laughing] नमस्ते",
        "voice": "Native voice",
        "audio_config": {"container": container, "sample_rate": 16000, "num_channels": 1, "sample_width": 2},
    }
    request: Final = synthesis_request(json.dumps(body), "speech", model)
    assert isinstance(request, SynthesisRequest)
    assert request.upstream(model) == {**body, "model": model.removeprefix("gnani/")}


@pytest.mark.parametrize("model", ("gnani/timbre-v2.5", "gnani/timbre-v3.0"))
def test_websocket_voice_aliases_match_the_existing_speech_contract(model: str) -> None:
    voice, _ = GnaniTextToSpeechConfig().map_openai_params(model, {}, voice="alloy")
    request: Final = synthesis_request('{"text":"Hello","voice":"alloy"}', "speech", model)
    assert isinstance(request, SynthesisRequest)
    assert request.upstream(model) == {"text": "Hello", "voice": voice, "model": model.removeprefix("gnani/")}


@pytest.mark.parametrize("field", ("api_key", "api_base", "headers", "input_cost_per_character", "metadata"))
def test_clients_cannot_supply_credentials_destinations_or_prices(field: str) -> None:
    request: Final = synthesis_request(
        json.dumps({"text": "Hello", "voice": "alloy", field: "untrusted"}), "speech", "gnani/timbre-v3.0"
    )
    assert isinstance(request, ProtocolError)
    assert request.status == 400


@pytest.mark.parametrize(
    "frame",
    (
        "[]",
        "null",
        "{",
        "{}",
        '{"text":"","voice":"alloy"}',
        '{"text":"   ","voice":"alloy"}',
        '{"text":"Hello","voice":" "}',
        '{"text":3,"voice":"alloy"}',
    ),
)
def test_invalid_synthesis_frames_are_refused(frame: str) -> None:
    assert isinstance(synthesis_request(frame, "speech", "gnani/timbre-v3.0"), ProtocolError)


def test_text_limit_counts_unicode_characters_and_tags() -> None:
    # https://docs.gnani.ai/api/TTS/limits, verified 2026-12-10, limits text to 2048 characters including tags.
    text: Final = "अ" * 2048
    accepted: Final = synthesis_request(json.dumps({"text": text, "voice": "alloy"}), "speech", "gnani/timbre-v3.0")
    refused: Final = synthesis_request(
        json.dumps({"text": text + "[laughing]", "voice": "alloy"}), "speech", "gnani/timbre-v3.0"
    )
    assert isinstance(accepted, SynthesisRequest)
    assert accepted.text == text
    assert isinstance(refused, ProtocolError)


def test_a_frame_cannot_switch_the_authorized_model() -> None:
    request: Final = synthesis_request(
        '{"text":"Hello","voice":"alloy","model":"other"}', "speech", "gnani/timbre-v3.0"
    )
    assert isinstance(request, ProtocolError)
    assert request.status == 403


@pytest.mark.parametrize("speed", (True, 0.01, 100))
def test_invalid_numeric_speeds_are_refused(speed: bool | float) -> None:
    request: Final = synthesis_request(
        json.dumps({"text": "Hello", "voice": "alloy", "speed": speed}), "speech", "gnani/timbre-v3.0"
    )
    assert isinstance(request, ProtocolError)


def test_native_speed_shortcuts_retain_provider_validation() -> None:
    request: Final = synthesis_request('{"text":"Hello","voice":"alloy","speed":"slow"}', "speech", "gnani/timbre-v3.0")
    assert isinstance(request, SynthesisRequest)
    assert request.upstream("gnani/timbre-v3.0")["speed"] == "slow"


@pytest.mark.parametrize(
    ("base", "expected"),
    (
        (None, "wss://api.vachana.ai/api/v1/tts"),
        ("https://example.test", "wss://example.test/api/v1/tts"),
        ("http://localhost:9000", "ws://localhost:9000/api/v1/tts"),
    ),
)
def test_only_the_trusted_base_selects_the_upstream(base: str | None, expected: str) -> None:
    assert websocket_target(base) == expected


@pytest.mark.parametrize(
    "base", ("https://example.test?api_key=untrusted", "https://example.test#fragment", "file:///tmp/socket")
)
def test_unsafe_upstream_configuration_is_refused(base: str) -> None:
    assert isinstance(websocket_target(base), ProtocolError)


def test_audio_is_validated_without_changing_its_payload() -> None:
    frame: Final = json.dumps(
        {"type": "audio", "data": {"chunk_index": 1, "audio": base64.b64encode(b"audio").decode(), "is_final": False}}
    )
    assert provider_event(frame, "<API_KEY>") == ProviderEvent("audio", frame, index=1, audio_bytes=5)


@pytest.mark.parametrize(
    "frame",
    (
        b"audio",
        "[]",
        "{",
        '{"type":"unknown"}',
        '{"type":"audio","data":{"chunk_index":1,"audio":"invalid!"}}',
        '{"type":"audio","data":{"chunk_index":true,"audio":"YQ=="}}',
    ),
)
def test_invalid_provider_frames_fail_safely(frame: str | bytes) -> None:
    failure: Final = provider_event(frame, "<API_KEY>")
    assert isinstance(failure, ProtocolError)
    assert failure.status == 502


def test_provider_errors_never_echo_the_server_credential() -> None:
    credential: Final = "".join(("server", "-credential"))
    event: Final = provider_event(json.dumps({"type": "error", "message": credential}), credential)
    assert isinstance(event, ProviderEvent)
    assert credential not in event.frame
    assert "<redacted>" in event.frame


def test_duplicate_final_chunks_do_not_finish_the_synthesis_twice() -> None:
    state: Final = SynthesisState()
    assert state.receive(ProviderEvent("start", "start")) is None
    assert state.receive(ProviderEvent("audio", "first", index=1, audio_bytes=8)) is None
    assert state.receive(ProviderEvent("complete", "final chunk", index=2, chunk_complete=True)) is None
    assert state.receive(ProviderEvent("complete", "final chunk", index=2, chunk_complete=True)) is None
    assert not state.finished
    assert state.receive(ProviderEvent("complete", "finished")) is None
    assert state.finished
    assert (state.chunks, state.audio_bytes) == (1, 8)
    assert isinstance(state.receive(ProviderEvent("complete", "finished")), ProtocolError)


@pytest.mark.parametrize(
    "event", (ProviderEvent("audio", "first", index=1, audio_bytes=8), ProviderEvent("complete", "finished"))
)
def test_a_previous_turn_cannot_complete_a_new_turn(event: ProviderEvent) -> None:
    state: Final = SynthesisState()
    assert isinstance(state.receive(event), ProtocolError)
    assert not state.finished
    assert state.audio_bytes == 0


def test_out_of_order_audio_is_refused_before_it_is_counted() -> None:
    state: Final = SynthesisState()
    assert state.receive(ProviderEvent("start", "start")) is None
    assert state.receive(ProviderEvent("audio", "first", index=1, audio_bytes=8)) is None
    assert isinstance(state.receive(ProviderEvent("audio", "third", index=3, audio_bytes=8)), ProtocolError)
    assert (state.chunks, state.audio_bytes) == (1, 8)


@pytest.mark.parametrize("partial", (False, True))
def test_only_errors_before_audio_refund_the_synthesis(partial: bool) -> None:
    state: Final = SynthesisState()
    assert state.receive(ProviderEvent("start", "start")) is None
    if partial:
        assert state.receive(ProviderEvent("audio", "first", index=1, audio_bytes=8)) is None
    assert state.receive(ProviderEvent("error", "refusal")) is None
    assert state.finished
    assert state.refused is (not partial)


def test_a_full_configured_endpoint_is_not_appended_twice() -> None:
    assert websocket_target("https://example.test/api/v1/tts/") == "wss://example.test/api/v1/tts"


def test_provider_error_after_audio_keeps_the_incomplete_billable_state() -> None:
    state: Final = SynthesisState()
    state.dispatched()
    assert state.receive(ProviderEvent("start", "{}")) is None
    assert state.receive(ProviderEvent("audio", "{}", index=1, audio_bytes=12)) is None
    assert state.receive(ProviderEvent("error", "{}")) is None
    assert state.finished and not state.refused
    assert state.failure is not None
    assert state.audio_bytes == 12


def test_malformed_configured_url_is_reported_without_exposing_its_contents() -> None:
    result: Final = websocket_target("https://[invalid")
    assert isinstance(result, ProtocolError)
    assert result.status == 503
    assert "https://" not in result.message


def test_single_chunk_audio_can_finish_with_the_provider_internal_chunk_count() -> None:
    state: Final = SynthesisState()
    assert state.receive(ProviderEvent("start", "start")) is None
    assert state.receive(ProviderEvent("audio", "audio", index=1, audio_bytes=8)) is None
    assert state.receive(ProviderEvent("complete", "final chunk", index=47, chunk_complete=True)) is None
    assert state.receive(ProviderEvent("complete", "finished")) is None
    assert state.finished
    assert (state.chunks, state.audio_bytes) == (1, 8)
