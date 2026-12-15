import json
from typing import Final

import pytest

import litellm
from litellm.llms.gradium.common_utils import (
    GradiumTTSSession,
    gradium_tts_character_rate,
    gradium_tts_logs_upstream_frame,
    gradium_tts_registry_key,
    gradium_tts_requested_model,
    gradium_tts_websocket_target,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import WebSocketSessionUsage

pytestmark: Final = pytest.mark.usefixtures("local_model_cost_map")

DEFAULT_SESSION: Final = GradiumTTSSession(model="default", character_rate=2.0)
BETA_SESSION: Final = GradiumTTSSession(model="gradium-tts-beta", character_rate=2.0)


def _setup(**fields: object) -> str:
    return json.dumps({"type": "setup", "voice_id": "voice-1", "output_format": "pcm", **fields})


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        pytest.param("https://eu.api.gradium.ai", "wss://eu.api.gradium.ai/api/speech/tts", id="bare host"),
        pytest.param("https://eu.api.gradium.ai/", "wss://eu.api.gradium.ai/api/speech/tts", id="trailing slash"),
        pytest.param("https://eu.api.gradium.ai/api", "wss://eu.api.gradium.ai/api/speech/tts", id="api suffix"),
        pytest.param("http://localhost:8080/api/", "ws://localhost:8080/api/speech/tts", id="plain http"),
        pytest.param("wss://eu.api.gradium.ai", "wss://eu.api.gradium.ai/api/speech/tts", id="already websocket"),
    ],
)
def test_gradium_tts_websocket_target_is_the_speech_route_of_the_configured_base(api_base: str, expected: str) -> None:
    assert gradium_tts_websocket_target(api_base) == expected


@pytest.mark.parametrize(
    ("query_string", "expected"),
    [
        pytest.param("", "default", id="no model"),
        pytest.param("model=", "default", id="empty model"),
        pytest.param("model=gradium-tts-beta", "gradium-tts-beta", id="named model"),
        pytest.param("model=gradium-tts-beta&model=default", "gradium-tts-beta", id="first of two"),
    ],
)
def test_gradium_tts_requested_model_is_the_first_named_model_or_the_default(query_string: str, expected: str) -> None:
    assert gradium_tts_requested_model(query_string) == expected


def test_gradium_tts_character_rate_is_the_cost_map_rate_of_that_exact_model() -> None:
    priced: Final = litellm.model_cost[gradium_tts_registry_key("default")]["input_cost_per_character"]

    assert gradium_tts_character_rate("default") == priced
    assert gradium_tts_character_rate("a-model-the-cost-map-does-not-price") is None


@pytest.mark.parametrize(
    ("session", "client_frame"),
    [
        pytest.param(DEFAULT_SESSION, _setup(model_name="default"), id="setup names the authorized model"),
        pytest.param(DEFAULT_SESSION, _setup(), id="setup leaves the default model implied"),
        pytest.param(BETA_SESSION, _setup(model_name="gradium-tts-beta"), id="setup names a non-default model"),
        pytest.param(BETA_SESSION, json.dumps({"type": "text", "text": "Hello."}), id="text"),
        pytest.param(BETA_SESSION, json.dumps({"type": "end_of_stream"}), id="end of stream"),
        pytest.param(BETA_SESSION, json.dumps({"model_name": "default"}), id="not a setup frame"),
        pytest.param(BETA_SESSION, json.dumps([{"type": "setup", "model_name": "default"}]), id="not an object"),
        pytest.param(BETA_SESSION, "not json", id="not json"),
    ],
)
def test_gradium_tts_session_relays_frames_that_keep_the_authorized_model(
    session: GradiumTTSSession, client_frame: str
) -> None:
    assert session.refusal(client_frame) is None


@pytest.mark.parametrize(
    ("session", "client_frame"),
    [
        pytest.param(DEFAULT_SESSION, _setup(model_name="gradium-tts-beta"), id="another model"),
        pytest.param(BETA_SESSION, _setup(), id="default implied on a non-default session"),
        pytest.param(DEFAULT_SESSION, _setup(model_name=None), id="model that is not a name"),
        pytest.param(
            DEFAULT_SESSION,
            '{"type": "setup", "model_name": "default", "model_name": "gradium-tts-beta"}',
            id="repeated model, other one last",
        ),
        pytest.param(
            DEFAULT_SESSION,
            '{"type": "setup", "model_name": "gradium-tts-beta", "model_name": "default"}',
            id="repeated model, other one first",
        ),
        pytest.param(
            DEFAULT_SESSION,
            '{"type": "text", "type": "setup", "model_name": "gradium-tts-beta"}',
            id="repeated type hiding the setup",
        ),
        pytest.param(DEFAULT_SESSION, _setup(model_name="default").encode(), id="binary frame"),
    ],
)
def test_gradium_tts_session_refuses_frames_that_could_reach_another_model(
    session: GradiumTTSSession, client_frame: str | bytes
) -> None:
    assert session.refusal(client_frame) is not None


def test_gradium_tts_session_names_the_authorized_model_when_it_refuses_another() -> None:
    refusal: Final = BETA_SESSION.refusal(_setup(model_name="default"))

    assert refusal is not None
    assert "gradium-tts-beta" in refusal


@pytest.mark.parametrize(
    ("client_text", "expected"),
    [
        pytest.param(json.dumps({"type": "text", "text": "Hello, world."}), 13, id="text"),
        pytest.param(json.dumps({"type": "text", "text": "Ça va très bien"}), 15, id="accented text"),
        pytest.param(json.dumps({"type": "text", "text": "Done. <flush>"}), 13, id="flush tag"),
        pytest.param('{"type": "text", "text": "one", "text": "three"}', 8, id="repeated text"),
        pytest.param(json.dumps({"type": "text", "text": ""}), 0, id="empty text"),
        pytest.param(json.dumps({"type": "text", "text": 5}), 0, id="text that is not a string"),
        pytest.param(json.dumps({"type": "text"}), 0, id="text frame without text"),
        pytest.param(_setup(text="never spoken"), 0, id="setup"),
        pytest.param(json.dumps({"type": "end_of_stream"}), 0, id="end of stream"),
        pytest.param(json.dumps(["text", "Hello"]), 0, id="not an object"),
        pytest.param("not json", 0, id="not json"),
        pytest.param("[" * 100_000, 0, id="nested past the parser's depth"),
    ],
)
def test_gradium_tts_session_measures_the_characters_of_each_text_message(client_text: str, expected: int) -> None:
    assert DEFAULT_SESSION.measure(client_text) == expected


def test_gradium_tts_session_prices_the_total_at_the_rate_it_was_opened_with() -> None:
    assert BETA_SESSION.price(47) == WebSocketSessionUsage(
        model="gradium-tts-beta", custom_llm_provider="gradium", response_cost=94.0
    )


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        pytest.param({"type": "audio", "audio": "AAAA", "start_s": 0.0, "stop_s": 0.08}, False, id="audio"),
        pytest.param({"type": "ready", "request_id": "req-1"}, True, id="ready"),
        pytest.param({"type": "text", "text": "Hello", "start_s": 0.0, "stop_s": 0.4}, True, id="word timing"),
        pytest.param({"type": "end_of_stream"}, True, id="end of stream"),
        pytest.param({"type": "error", "message": "invalid voice", "code": 1008}, True, id="error"),
    ],
)
def test_gradium_tts_logs_every_upstream_frame_except_audio(frame: dict[str, object], expected: bool) -> None:
    assert gradium_tts_logs_upstream_frame(frame) is expected
