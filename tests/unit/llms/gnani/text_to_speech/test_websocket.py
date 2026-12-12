import json
from typing import Final

import pytest

from litellm.llms.gnani.text_to_speech.websocket import (
    GnaniSpeechMeter,
    gnani_tts_websocket_target,
    pin_tts_frame_model,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import WebSocketClientFrameAnswer

_MODEL: Final = "timbre-v3.0"


@pytest.fixture(autouse=True)
def gnani_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GNANI_API_BASE", raising=False)


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        pytest.param(None, "wss://api.vachana.ai/api/v1/tts", id="default"),
        pytest.param("https://gnani.internal", "wss://gnani.internal/api/v1/tts", id="https"),
        pytest.param("https://gnani.internal/edge/", "wss://gnani.internal/edge/api/v1/tts", id="path prefix"),
        pytest.param("http://localhost:9300", "ws://localhost:9300/api/v1/tts", id="http"),
        pytest.param("wss://gnani.internal", "wss://gnani.internal/api/v1/tts", id="already websocket"),
    ],
)
def test_gnani_tts_websocket_target_turns_the_api_base_into_the_stream_url(api_base: str | None, expected: str):
    assert gnani_tts_websocket_target(api_base) == expected


def test_gnani_tts_websocket_target_reads_the_environment_api_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GNANI_API_BASE", "https://gnani.from-env.example")

    assert gnani_tts_websocket_target(None) == "wss://gnani.from-env.example/api/v1/tts"


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param({"text": "Namaste"}, id="model omitted"),
        pytest.param({"model": "voice-alias", "text": "Namaste"}, id="alias named"),
        pytest.param({"model": "timbre-v2.0", "text": "Namaste"}, id="other model named"),
        pytest.param({"model": None, "text": "Namaste"}, id="model null"),
    ],
)
def test_pin_tts_frame_model_sets_the_deployment_model_and_keeps_every_other_field(frame: dict[str, object]):
    full_frame: Final = {**frame, "voice": "Shivani", "language": "hi-IN", "audio_config": {"sample_rate": 22050}}

    pinned: Final = pin_tts_frame_model(_MODEL, json.dumps(full_frame, ensure_ascii=False))

    assert isinstance(pinned, str)
    assert json.loads(pinned) == {**full_frame, "model": _MODEL}


def test_pin_tts_frame_model_leaves_a_single_model_key_when_the_client_repeats_it():
    pinned: Final = pin_tts_frame_model(_MODEL, '{"model": "timbre-v2.0", "text": "hi", "model": "timbre-v1.0"}')

    assert isinstance(pinned, str)
    assert pinned.count('"model"') == 1
    assert json.loads(pinned) == {"model": _MODEL, "text": "hi"}


@pytest.mark.parametrize(
    "client_text",
    [
        pytest.param("Namaste", id="plain text"),
        pytest.param('{"text": "Namaste"', id="truncated json"),
        pytest.param('[{"text": "Namaste"}]', id="json array"),
        pytest.param('"Namaste"', id="json string"),
        pytest.param('{"text": "Namaste", "speed": ' + "1" * 5000 + "}", id="integer too long to parse"),
    ],
)
def test_pin_tts_frame_model_answers_anything_but_a_json_object_with_a_gnani_error_event(client_text: str):
    answer: Final = pin_tts_frame_model(_MODEL, client_text)

    assert isinstance(answer, WebSocketClientFrameAnswer)
    assert json.loads(answer.text).keys() == {"type", "message"}
    assert json.loads(answer.text)["type"] == "error"


@pytest.mark.parametrize(
    ("client_text", "expected"),
    [
        pytest.param(json.dumps({"model": _MODEL, "text": "Namaste"}), len("Namaste"), id="synthesis"),
        pytest.param(json.dumps({"text": "<laugh> धन्यवाद"}, ensure_ascii=False), len("<laugh> धन्यवाद"), id="tags"),
        pytest.param(json.dumps({"text": ""}), 0, id="empty text"),
        pytest.param(json.dumps({"text": 42}), 0, id="text not a string"),
        pytest.param(json.dumps({"voice": "Shivani"}), 0, id="no text"),
        pytest.param(json.dumps([{"text": "Namaste"}]), 0, id="json array"),
        pytest.param("Namaste", 0, id="not json"),
        pytest.param(
            '{"text": "hi", "n": ' + "[" * 100_000 + "]" * 100_000 + "}", 0, id="nested past the recursion limit"
        ),
        pytest.param('{"text": "hi", "n": ' + "9" * 5000 + "}", 0, id="integer past the digit limit"),
    ],
)
def test_gnani_speech_meter_counts_only_the_characters_of_text(client_text: str, expected: int):
    assert GnaniSpeechMeter(model=_MODEL, character_rate=1e-5).measure(client_text) == expected


def test_gnani_speech_meter_prices_the_total_at_its_rate():
    usage: Final = GnaniSpeechMeter(model=_MODEL, character_rate=2.5e-5).price(400)

    assert (usage.model, usage.custom_llm_provider) == (_MODEL, "gnani")
    assert usage.response_cost == pytest.approx(400 * 2.5e-5)
