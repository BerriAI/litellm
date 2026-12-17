"""
Unit tests for VertexAIRealtimeConfig.

Validates:
- URL construction (regional, multi-region and global)
- Auth headers (Bearer token + project header)
- Session setup message format
- Full text-in / text-out round-trip via RealTimeStreaming with a mocked
  WebSocket pair (no real network calls)
"""

import base64
import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
import websockets.exceptions  # registers websockets.exceptions on the websockets namespace

import litellm
from litellm.llms.vertex_ai.common_utils import get_vertex_base_url
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import OPENAI_TO_GEMINI_TTS_VOICES
from litellm.llms.vertex_ai.realtime.transformation import VertexAIRealtimeConfig, vertex_realtime_config

# ---------------------------------------------------------------------------
# Config unit tests
# ---------------------------------------------------------------------------


def test_get_complete_url_regional():
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    url = cfg.get_complete_url(api_base=None, model="gemini-2.0-flash-live-001")
    assert url == (
        "wss://us-central1-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
    )


def test_get_complete_url_global():
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="global")
    url = cfg.get_complete_url(api_base=None, model="gemini-2.0-flash-live-001")
    assert url == ("wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent")


@pytest.mark.parametrize("location", ["us", "eu"])
def test_get_complete_url_multi_region_uses_rep_host(location: str):
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location=location)
    url: Final = cfg.get_complete_url(api_base=None, model="gemini-3.8-live")
    # Google documents the multi-region Vertex endpoints as aiplatform.{us,eu}.rep.googleapis.com
    # (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations, read 2026-10-07)
    assert url == (
        f"wss://aiplatform.{location}.rep.googleapis.com"
        "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
    )


@pytest.mark.parametrize("location", ["us", "eu", "global", "us-central1", "europe-west4"])
def test_get_complete_url_host_matches_shared_vertex_host(location: str):
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location=location)
    url: Final = cfg.get_complete_url(api_base=None, model="gemini-3.8-live")
    shared_host: Final = get_vertex_base_url(location).removeprefix("https://")
    assert url == f"wss://{shared_host}/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"


def test_get_complete_url_custom_api_base():
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    url = cfg.get_complete_url(
        api_base="https://custom-gateway.example.com",
        model="gemini-2.0-flash-live-001",
    )
    assert url.startswith("wss://custom-gateway.example.com")
    assert "BidiGenerateContent" in url


def test_validate_environment_sets_bearer_and_project():
    cfg = VertexAIRealtimeConfig(access_token="mytoken", project="proj-123", location="us-central1")
    headers = cfg.validate_environment(headers={}, model="gemini-2.0-flash-live-001", api_key=None)
    assert headers["Authorization"] == "Bearer mytoken"
    assert headers["x-goog-user-project"] == "proj-123"


def test_session_configuration_request_model_format():
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    raw = cfg.session_configuration_request("gemini-2.0-flash-live-001")
    parsed = json.loads(raw)
    assert parsed["setup"]["model"] == (
        "projects/my-proj/locations/us-central1/publishers/google/models/gemini-2.0-flash-live-001"
    )


def test_vertex_requires_session_configuration_feature_flag(monkeypatch):
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    # Default remains backwards-compatible (auto setup on connect)
    monkeypatch.setattr(litellm, "gemini_live_defer_setup", False, raising=False)
    assert cfg.requires_session_configuration() is True

    # Opt-in deferred setup for tool-injection flow
    monkeypatch.setattr(litellm, "gemini_live_defer_setup", True, raising=False)
    assert cfg.requires_session_configuration() is False


def test_vertex_session_update_defaults_to_audio_modality():
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    session_update = {
        "type": "session.update",
        "session": {
            "instructions": "You are a helpful assistant.",
            # No modalities provided on purpose
        },
    }

    messages = cfg.transform_realtime_request(
        json.dumps(session_update),
        "gemini-live-2.5-flash-preview-native-audio-09-2025",
        session_configuration_request=None,
    )
    assert len(messages) == 1
    setup_payload = json.loads(messages[0])["setup"]
    assert setup_payload["generationConfig"]["responseModalities"] == ["AUDIO"]


_NATIVE_AUDIO_MODEL = "gemini-live-2.5-flash-preview-native-audio-09-2025"


@pytest.fixture(autouse=False)
def patch_native_audio_cost_map_entry(monkeypatch):
    """Inject gemini_native_audio into the cost map for the test model.

    litellm.model_cost is fetched from main branch at import time, so in CI
    the field may not exist yet. Patch it locally so these unit tests remain
    self-contained and don't depend on the remote cost map state.
    """
    entry = dict(litellm.model_cost.get(_NATIVE_AUDIO_MODEL, {}))
    entry["gemini_native_audio"] = True
    monkeypatch.setitem(litellm.model_cost, _NATIVE_AUDIO_MODEL, entry)


def test_vertex_audio_only_live_model_coerces_text_modality_to_audio(
    patch_native_audio_cost_map_entry,
):
    """Regression: TEXT-only responseModalities causes 1007 on native-audio Live models."""
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    session_update = {
        "type": "session.update",
        "session": {
            "modalities": ["text"],
            "instructions": "You are a terse assistant.",
        },
    }

    messages = cfg.transform_realtime_request(
        json.dumps(session_update),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )

    setup = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]


@pytest.mark.parametrize("drop_params", [False, True])
def test_vertex_realtime_config_carries_drop_params(drop_params, patch_native_audio_cost_map_entry):
    from litellm.llms.vertex_ai.realtime.transformation import vertex_realtime_config

    cfg: Final = vertex_realtime_config(
        _NATIVE_AUDIO_MODEL,
        access_token="tok",
        resolve_access_token=AsyncMock(return_value="tok"),
        project="my-proj",
        location="us-central1",
        drop_params=drop_params,
    )

    rejection: Final = cfg.setup_session_update_rejection(
        _NATIVE_AUDIO_MODEL, {"modalities": ["text"]}, setup_sent=False
    )
    assert (rejection is None) is drop_params


def test_vertex_session_update_normalizes_ga_remapped_fields(
    patch_native_audio_cost_map_entry,
):
    """GA-format clients send ``output_modalities`` and nested
    ``audio.input.transcription`` / ``audio.input.turn_detection``. These must
    be normalised back to the flat beta keys before ``map_openai_params``
    runs so client preferences aren't silently dropped.
    """
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    session_update = {
        "type": "session.update",
        "session": {
            "instructions": "Be concise.",
            "output_modalities": ["text"],
            "audio": {
                "input": {
                    "transcription": {},
                    "turn_detection": {"silence_duration_ms": 1500},
                },
            },
        },
    }

    messages = cfg.transform_realtime_request(
        json.dumps(session_update),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )
    assert len(messages) == 1
    setup_payload = json.loads(messages[0])["setup"]

    assert setup_payload["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert setup_payload["inputAudioTranscription"] == {}
    assert setup_payload["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"] == 1500


def test_vertex_keeps_turn_detection_tuning_when_auto_response_is_off():
    session_update: Final = {
        "type": "session.update",
        "session": {
            "audio": {
                "input": {
                    "turn_detection": {
                        "type": "server_vad",
                        "create_response": False,
                        "prefix_padding_ms": 200,
                        "silence_duration_ms": 700,
                    }
                },
            },
        },
    }
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    messages: Final = cfg.transform_realtime_request(
        json.dumps(session_update),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )
    setup: Final = json.loads(messages[0])["setup"]
    assert setup["realtimeInputConfig"]["automaticActivityDetection"] == {
        "disabled": True,
        "prefixPaddingMs": 200,
        "silenceDurationMs": 700,
    }


@pytest.mark.parametrize(
    ("session", "disabled"),
    [
        ({"turn_detection": None}, True),
        ({"type": "realtime", "audio": {"input": {"turn_detection": None}}}, True),
        ({"type": "realtime", "audio": {"input": {}}}, False),
    ],
)
def test_vertex_turns_activity_detection_off_for_null_turn_detection(session, disabled):
    """OpenAI's turn_detection null is push-to-talk, so Vertex must wait for the client's activity markers."""
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    messages: Final = cfg.transform_realtime_request(
        json.dumps({"type": "session.update", "session": session}),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )
    setup: Final = json.loads(messages[0])["setup"]
    assert setup["realtimeInputConfig"]["automaticActivityDetection"]["disabled"] is disabled


# ---------------------------------------------------------------------------
# Round-trip test: text-in / text-out via RealTimeStreaming
# ---------------------------------------------------------------------------

# Minimal Gemini BidiGenerateContent message sequence:
#   server → setupComplete
#   client → conversation.item.create  (OpenAI format, translated by config)
#   server → serverContent with modelTurn text delta
#   server → serverContent with generationComplete

SETUP_COMPLETE = json.dumps({"setupComplete": {}})

SERVER_TEXT_DELTA = json.dumps({"serverContent": {"modelTurn": {"parts": [{"text": "Hello from Vertex AI!"}]}}})

# generationComplete fires RESPONSE_TEXT_DONE; turnComplete fires RESPONSE_DONE
# They must be separate messages (the transformer processes one top-level key per message).
SERVER_GENERATION_COMPLETE = json.dumps({"serverContent": {"generationComplete": True}})

SERVER_TURN_COMPLETE = json.dumps({"serverContent": {"turnComplete": True}})

# OpenAI-format text message the client sends
CLIENT_TEXT_MESSAGE = json.dumps(
    {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Say hello"}],
        },
    }
)


@pytest.mark.asyncio
async def test_vertex_realtime_text_in_text_out():
    """
    Simulate a full text-in / text-out session through RealTimeStreaming using
    VertexAIRealtimeConfig for message translation.  All I/O is mocked.
    """
    from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming
    from litellm.litellm_core_utils.logging_worker import LoggingWorker

    cfg = VertexAIRealtimeConfig(
        access_token="fake-token",
        project="fake-project",
        location="us-central1",
    )

    # --- mock client WebSocket (FastAPI side) ---
    client_ws = MagicMock()
    client_ws.exceptions = MagicMock()
    client_ws.exceptions.ConnectionClosed = Exception

    sent_to_client: list[str] = []

    async def _client_send_text(data: str):
        sent_to_client.append(data)

    client_ws.send_text = AsyncMock(side_effect=_client_send_text)

    # Client sends one text message then raises to end the loop
    client_ws.receive_text = AsyncMock(side_effect=[CLIENT_TEXT_MESSAGE, Exception("client done")])

    # --- mock backend WebSocket (Vertex AI side) ---
    backend_ws = MagicMock()

    upstream_messages = [
        SETUP_COMPLETE,
        SERVER_TEXT_DELTA,
        SERVER_GENERATION_COMPLETE,
        SERVER_TURN_COMPLETE,
    ]

    async def _backend_recv(decode=True):
        if not upstream_messages:
            # Signal normal connection close so the loop exits cleanly
            raise websockets.exceptions.ConnectionClosedOK(None, None)  # type: ignore[arg-type]
        return upstream_messages.pop(0)

    backend_ws.recv = AsyncMock(side_effect=_backend_recv)

    sent_to_backend: list[str] = []

    async def _backend_send(data: str):
        sent_to_backend.append(data)

    backend_ws.send = AsyncMock(side_effect=_backend_send)

    logging_obj: Final = MagicMock(dispatch_success_handlers=AsyncMock(), dispatch_failure_handlers=AsyncMock())
    logging_worker: Final = LoggingWorker()
    logging_obj.litellm_trace_id = "test-trace-id"
    logging_obj.pre_call = MagicMock()
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.success_handler = MagicMock()

    streaming = RealTimeStreaming(
        websocket=client_ws,
        backend_ws=backend_ws,
        logging_obj=logging_obj,
        logging_worker=logging_worker,
        provider_config=cfg,
        model="gemini-2.0-flash-live-001",
    )

    # Run backend→client forwarding for the three queued messages, then stop.
    # We don't run client_ack_messages here to avoid the blocking receive loop.
    await streaming.backend_to_client_send_messages()
    await logging_worker.flush()
    await logging_worker.stop()
    logging_obj.dispatch_success_handlers.assert_awaited_once_with(streaming.messages, prefer_async_handlers=True)

    # --- Assertions ---

    # session.created should have been forwarded to client
    session_created_msgs = [m for m in sent_to_client if '"session.created"' in m]
    assert session_created_msgs, "Expected session.created to be sent to client"

    # At least one text delta should have been forwarded
    text_delta_msgs = [m for m in sent_to_client if '"response.output_text.delta"' in m]
    assert text_delta_msgs, "Expected response.output_text.delta to be sent to client"

    # Verify the delta contains the model's text
    delta_obj = json.loads(text_delta_msgs[0])
    assert "Hello from Vertex AI!" in delta_obj.get("delta", "")

    # response.done should have been forwarded
    done_msgs = [m for m in sent_to_client if '"response.done"' in m]
    assert done_msgs, "Expected response.done to be sent to client"


def test_vertex_warns_when_dropping_guardrail_turn_detection_update(caplog):
    """A subsequent session.update carrying the guardrail's
    ``create_response: False`` cannot be forwarded as a follow-up setup on
    Vertex AI (1007). Surface a warning so operators know the auto-response
    suppression is being silently dropped."""
    import logging

    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    session_update = {
        "type": "session.update",
        "session": {"turn_detection": {"create_response": False}},
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result = cfg.transform_realtime_request(
            json.dumps(session_update),
            "gemini-live-2.5-flash-preview-native-audio-09-2025",
            session_configuration_request=json.dumps({"setup": {"model": "x"}}),
        )

    assert result == []
    assert any(
        "Vertex AI Realtime" in record.message and "create_response=False" in record.message
        for record in caplog.records
    )


def test_vertex_does_not_warn_when_dropping_non_guardrail_session_update(caplog):
    """A subsequent session.update without ``create_response: False`` is a
    routine drop and should stay at debug level (no warning)."""
    import logging

    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    session_update = {
        "type": "session.update",
        "session": {"instructions": "Be concise."},
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        cfg.transform_realtime_request(
            json.dumps(session_update),
            "gemini-live-2.5-flash-preview-native-audio-09-2025",
            session_configuration_request=json.dumps({"setup": {"model": "x"}}),
        )

    assert not any(
        "Vertex AI Realtime" in record.message and "session.update" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_async_realtime_does_not_forward_client_query_params_to_vertex_backend(
    monkeypatch,
):
    import websockets

    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler

    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    captured = {}

    def fake_connect(url, *args, **kwargs):
        captured["url"] = url
        raise RuntimeError("stop before establishing the backend connection")

    monkeypatch.setattr(websockets, "connect", fake_connect)

    await BaseLLMHTTPHandler().async_realtime(
        model="gemini-live-2.5-flash-preview-native-audio-09-2025",
        websocket=AsyncMock(),
        logging_obj=MagicMock(),
        provider_config=cfg,
        headers={},
        query_params={
            "model": "gemini-live-2.5-flash-preview-native-audio-09-2025",
            "intent": "chat",
        },
    )

    assert "?" not in captured["url"]
    assert "model=" not in captured["url"]
    assert "intent=" not in captured["url"]


def test_vertex_function_call_output_omits_id():
    """Regression: Vertex Live rejects ``id`` on toolResponse.functionResponses (1007)."""
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    cfg._tool_call_id_to_name["call_abc123"] = "terminate_call"

    messages = cfg.transform_realtime_request(
        json.dumps(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": "call_abc123",
                    "output": '{"status": "ok"}',
                },
            }
        ),
        "gemini-live-2.5-flash-preview-native-audio-09-2025",
        session_configuration_request="existing",
    )

    assert len(messages) == 1
    payload = json.loads(messages[0])
    function_response = payload["toolResponse"]["functionResponses"][0]
    assert "id" not in function_response
    assert function_response["name"] == "terminate_call"
    assert function_response["response"] == {"status": "ok"}


def test_vertex_native_audio_keeps_requested_voice(patch_native_audio_cost_map_entry):
    """Regression: Vertex Live accepts speechConfig on native audio, so the client's voice must survive.

    Stripping it silently dropped voice selection for every Vertex native-audio
    session. TEXT is still coerced away, which Vertex does reject.
    """
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    session_update = {
        "type": "session.update",
        "session": {
            "output_modalities": ["text"],
            "audio": {"output": {"voice": "Aoede"}},
        },
    }

    messages = cfg.transform_realtime_request(
        json.dumps(session_update),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )

    generation_config = json.loads(messages[0])["setup"]["generationConfig"]
    assert generation_config["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Aoede"
    assert generation_config["responseModalities"] == ["AUDIO"]


def test_google_ai_studio_native_audio_keeps_requested_voice(patch_native_audio_cost_map_entry):
    """Regression: AI Studio native-audio Live accepts speechConfig too, so the voice survives on both providers."""
    from litellm.llms.gemini.realtime.transformation import GeminiRealtimeConfig

    messages = GeminiRealtimeConfig().transform_realtime_request(
        json.dumps(
            {
                "type": "session.update",
                "session": {
                    "output_modalities": ["audio"],
                    "audio": {"output": {"voice": "Aoede"}},
                },
            }
        ),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )

    generation_config = json.loads(messages[0])["setup"]["generationConfig"]
    assert generation_config["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Aoede"


def test_vertex_native_audio_drops_openai_stock_voice(patch_native_audio_cost_map_entry):
    """Regression: OpenAI stock voice names must be dropped, not forwarded verbatim.

    Vertex Live closes the socket with 1007 on an unknown voice name, so a
    client sending OpenAI's default voice would lose the session entirely.
    Dropping the voice keeps the session alive on the model's default voice.
    """
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    session_update = {
        "type": "session.update",
        "session": {"audio": {"output": {"voice": "alloy"}}},
    }

    messages = cfg.transform_realtime_request(
        json.dumps(session_update),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )

    generation_config = json.loads(messages[0])["setup"]["generationConfig"]
    assert "speechConfig" not in generation_config


def test_vertex_native_audio_unmapped_voice_passes_through(patch_native_audio_cost_map_entry):
    """A voice name outside the OpenAI stock set is forwarded verbatim so Gemini-native names keep working."""
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    session_update = {
        "type": "session.update",
        "session": {"audio": {"output": {"voice": "Kore"}}},
    }

    messages = cfg.transform_realtime_request(
        json.dumps(session_update),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )

    generation_config = json.loads(messages[0])["setup"]["generationConfig"]
    assert generation_config["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"


def test_vertex_session_update_two_output_modalities_collapse_to_audio():
    """Vertex Live rejects a setup naming two response modalities, so a GA
    ["text", "audio"] request must be sent as AUDIO only."""
    cfg = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="global")
    session_update = {
        "type": "session.update",
        "session": {"output_modalities": ["text", "audio"], "instructions": "Be brief."},
    }

    messages = cfg.transform_realtime_request(
        json.dumps(session_update),
        "gemini-live-2.5-flash",
        session_configuration_request=None,
    )

    assert len(messages) == 1
    assert json.loads(messages[0])["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]


@pytest.mark.parametrize(
    ("session", "param"),
    [
        ({"voice": "Nova"}, "session.voice"),
        ({"type": "realtime", "audio": {"output": {"voice": "Nova"}}}, "session.audio.output.voice"),
    ],
)
def test_vertex_rejects_an_undocumented_voice_on_the_session_update(session, param):
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    rejection: Final = cfg.setup_session_update_rejection("gemini-live-2.5-flash", session, setup_sent=False)

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", param)


@pytest.mark.parametrize("voice", ["Kore", "alloy"])
def test_vertex_accepts_documented_and_openai_stock_voices_on_the_session_update(voice):
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    assert cfg.setup_session_update_rejection("gemini-live-2.5-flash", {"voice": voice}, setup_sent=False) is None


def test_vertex_drops_an_undocumented_voice_with_drop_params():
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1", drop_params=True)
    session_update: Final = {"type": "session.update", "session": {"voice": "Nova", "instructions": "Be brief."}}

    assert (
        cfg.setup_session_update_rejection("gemini-live-2.5-flash", session_update["session"], setup_sent=False) is None
    )
    messages: Final = cfg.transform_realtime_request(
        json.dumps(session_update), "gemini-live-2.5-flash", session_configuration_request=None
    )
    assert "speechConfig" not in json.loads(messages[0])["setup"].get("generationConfig", {})


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("voice", ["fable", "onyx"])
def test_vertex_sends_the_documented_voice_an_openai_tts_voice_maps_to(voice, drop_params):
    cfg: Final = VertexAIRealtimeConfig(
        access_token="tok", project="my-proj", location="us-central1", drop_params=drop_params
    )
    session_update: Final = {"type": "session.update", "session": {"voice": voice}}

    assert (
        cfg.setup_session_update_rejection("gemini-live-2.5-flash", session_update["session"], setup_sent=False) is None
    )
    messages: Final = cfg.transform_realtime_request(
        json.dumps(session_update), "gemini-live-2.5-flash", session_configuration_request=None
    )
    assert json.loads(messages[0])["setup"]["generationConfig"]["speechConfig"] == {
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": OPENAI_TO_GEMINI_TTS_VOICES[voice]}}
    }


_AVATAR_SESSION: Final = {"output_modalities": ["video"], "avatar": "Ben", "avatar_video_bitrate_bps": 1_500_000}


@pytest.mark.parametrize("audio_only", [False, True])
def test_vertex_avatar_session_update_sends_video_modality_and_avatar_config(
    monkeypatch: pytest.MonkeyPatch, audio_only: bool
) -> None:
    if audio_only:
        monkeypatch.setattr(
            litellm, "model_cost", {"gemini-3.8-live": {"mode": "realtime", "gemini_audio_only_live": True}}
        )
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    assert cfg.setup_session_update_rejection("gemini-3.8-live", _AVATAR_SESSION, setup_sent=False) is None
    messages: Final = cfg.transform_realtime_request(
        json.dumps({"type": "session.update", "session": _AVATAR_SESSION}),
        "gemini-3.8-live",
        session_configuration_request=None,
    )
    setup: Final = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["VIDEO"]
    assert setup["avatarConfig"] == {"avatarName": "Ben", "videoBitrateBps": 1_500_000}
    assert cfg.setup_must_complete_before_content(json.loads(messages[0])) is True


def test_vertex_rejects_video_output_without_an_avatar() -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")

    rejection: Final = cfg.setup_session_update_rejection(
        "gemini-3.8-live", {"output_modalities": ["video"]}, setup_sent=False
    )
    assert rejection is not None
    assert rejection.param == "session.output_modalities"
    plain_setup: Final = cfg.transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"modalities": ["audio"]}}),
        "gemini-3.8-live",
        session_configuration_request=None,
    )
    assert cfg.setup_must_complete_before_content(json.loads(plain_setup[0])) is False


_SYNTHETIC_TRANSCRIBE_MODEL: Final = "gemini-synthetic-transcribe-live"
_SYNTHETIC_LIVE_MODEL: Final = "gemini-synthetic-live"


@pytest.fixture
def vertex_only_transcribe_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm, "model_cost", {f"vertex_ai/{_SYNTHETIC_TRANSCRIBE_MODEL}": {"mode": "audio_transcription"}}
    )


def _vertex_config() -> VertexAIRealtimeConfig:
    return VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")


def _audio_append_message(pcm_bytes: int) -> str:
    return json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00" * pcm_bytes).decode()})


@pytest.mark.parametrize(
    "cost_map_key",
    [f"vertex_ai/{_SYNTHETIC_TRANSCRIBE_MODEL}", _SYNTHETIC_TRANSCRIBE_MODEL, f"gemini/{_SYNTHETIC_TRANSCRIBE_MODEL}"],
)
def test_vertex_text_only_live_model_default_setup_requests_text(
    monkeypatch: pytest.MonkeyPatch, cost_map_key: str
) -> None:
    monkeypatch.setattr(litellm, "model_cost", {cost_map_key: {"mode": "audio_transcription"}})

    setup: Final = json.loads(_vertex_config().session_configuration_request(_SYNTHETIC_TRANSCRIBE_MODEL))["setup"]

    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]


@pytest.mark.parametrize(
    "gemini_entry, vertex_entry, expected",
    [
        ({"mode": "realtime"}, {"mode": "audio_transcription"}, ["TEXT"]),
        ({"mode": "audio_transcription"}, {"mode": "realtime"}, ["AUDIO"]),
    ],
)
def test_vertex_default_setup_follows_the_vertex_cost_map_row_over_the_ai_studio_row(
    monkeypatch: pytest.MonkeyPatch,
    gemini_entry: dict[str, object],
    vertex_entry: dict[str, object],
    expected: list[str],
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            f"gemini/{_SYNTHETIC_TRANSCRIBE_MODEL}": gemini_entry,
            f"vertex_ai/{_SYNTHETIC_TRANSCRIBE_MODEL}": vertex_entry,
        },
    )

    setup: Final = json.loads(_vertex_config().session_configuration_request(_SYNTHETIC_TRANSCRIBE_MODEL))["setup"]

    assert setup["generationConfig"]["responseModalities"] == expected


@pytest.mark.parametrize(
    "entry",
    [
        {"mode": "realtime"},
        {"mode": "realtime", "gemini_native_audio": True},
        {"mode": "realtime", "supported_endpoints": ["/v1/realtime"], "supported_output_modalities": ["text", "audio"]},
        {"mode": "chat", "supported_output_modalities": ["text"]},
    ],
)
def test_vertex_audio_live_model_default_setup_keeps_audio_defaults(
    monkeypatch: pytest.MonkeyPatch, entry: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "model_cost", {f"vertex_ai/{_SYNTHETIC_LIVE_MODEL}": entry})

    assert json.loads(_vertex_config().session_configuration_request(_SYNTHETIC_LIVE_MODEL)) == {
        "setup": {
            "model": f"projects/my-proj/locations/us-central1/publishers/google/models/{_SYNTHETIC_LIVE_MODEL}",
            "generationConfig": {"responseModalities": ["AUDIO"]},
            "realtimeInputConfig": {"automaticActivityDetection": {"disabled": False, "silenceDurationMs": 800}},
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        }
    }


def test_vertex_text_only_live_model_default_setup_requests_text_when_deployment_declares_realtime_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            f"vertex_ai/{_SYNTHETIC_TRANSCRIBE_MODEL}": {
                "litellm_provider": "vertex_ai",
                "mode": "audio_transcription",
                "supported_endpoints": ["/v1/realtime"],
                "supported_modalities": ["audio"],
                "supported_output_modalities": ["text"],
            }
        },
    )
    litellm.Router(
        model_list=[
            {
                "model_name": "transcribe-live",
                "litellm_params": {
                    "model": f"vertex_ai/{_SYNTHETIC_TRANSCRIBE_MODEL}",
                    "vertex_project": "my-proj",
                    "vertex_location": "global",
                },
                "model_info": {"mode": "realtime"},
            }
        ]
    )

    cfg: Final = _vertex_config()
    setup: Final = json.loads(cfg.session_configuration_request(_SYNTHETIC_TRANSCRIBE_MODEL))["setup"]
    cfg.transform_realtime_request(_audio_append_message(96000), _SYNTHETIC_TRANSCRIBE_MODEL)

    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]
    assert cfg.unbilled_usage_on_session_close(_SYNTHETIC_TRANSCRIBE_MODEL) is not None


def _register_realtime_mode_vertex_deployment(model: str) -> None:
    litellm.Router(
        model_list=[
            {
                "model_name": "transcribe-live",
                "litellm_params": {"model": f"vertex_ai/{model}", "vertex_project": "my-proj"},
                "model_info": {"mode": "realtime"},
            }
        ]
    )


def test_vertex_reads_live_fields_missing_from_the_vertex_row_from_the_ai_studio_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            f"vertex_ai/{_SYNTHETIC_TRANSCRIBE_MODEL}": {
                "litellm_provider": "vertex_ai",
                "mode": "audio_transcription",
            },
            f"gemini/{_SYNTHETIC_TRANSCRIBE_MODEL}": {
                "litellm_provider": "gemini",
                "mode": "audio_transcription",
                "supported_endpoints": ["/v1/realtime"],
                "supported_modalities": ["audio"],
                "supported_output_modalities": ["text"],
            },
        },
    )
    _register_realtime_mode_vertex_deployment(_SYNTHETIC_TRANSCRIBE_MODEL)

    cfg: Final = _vertex_config()
    setup: Final = json.loads(cfg.session_configuration_request(_SYNTHETIC_TRANSCRIBE_MODEL))["setup"]
    cfg.transform_realtime_request(_audio_append_message(96000), _SYNTHETIC_TRANSCRIBE_MODEL)

    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]
    assert cfg.unbilled_usage_on_session_close(_SYNTHETIC_TRANSCRIBE_MODEL) is not None


@pytest.mark.parametrize("model", ["gemini-3.5-transcribe-live", "gemini-3.5-transcribe-live-preview"])
def test_vertex_transcribe_live_deployment_in_realtime_mode_requests_text_on_the_bundled_cost_map(
    local_model_cost_map: None, model: str
) -> None:
    _register_realtime_mode_vertex_deployment(model)

    cfg: Final = _vertex_config()
    setup: Final = json.loads(cfg.session_configuration_request(model))["setup"]
    cfg.transform_realtime_request(_audio_append_message(96000), model)

    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]
    assert cfg.unbilled_usage_on_session_close(model) is not None


@pytest.mark.parametrize("mode", ["realtime", "chat"])
def test_vertex_text_output_live_chat_model_requests_text_without_estimated_transcription_usage(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            f"vertex_ai/{_SYNTHETIC_LIVE_MODEL}": {
                "mode": mode,
                "supported_endpoints": ["/v1/realtime"],
                "supported_modalities": ["text", "image", "audio", "video"],
                "supported_output_modalities": ["text"],
            }
        },
    )
    cfg: Final = _vertex_config()
    setup: Final = json.loads(cfg.session_configuration_request(_SYNTHETIC_LIVE_MODEL))["setup"]
    cfg.transform_realtime_request(_audio_append_message(96000), _SYNTHETIC_LIVE_MODEL)

    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]
    assert cfg.unbilled_usage_on_session_close(_SYNTHETIC_LIVE_MODEL) is None


def test_vertex_text_only_live_model_session_created_reports_text(vertex_only_transcribe_cost_map: None) -> None:
    session: Final = _vertex_config().transform_session_created_event(
        _SYNTHETIC_TRANSCRIBE_MODEL, "sess_transcribe", session_configuration_request=None
    )["session"]

    assert session["modalities"] == ["text"]


def test_vertex_only_text_only_live_model_session_update_defaults_to_text(
    vertex_only_transcribe_cost_map: None,
) -> None:
    messages: Final = _vertex_config().transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"instructions": "Transcribe the audio."}}),
        _SYNTHETIC_TRANSCRIBE_MODEL,
        session_configuration_request=None,
    )

    assert json.loads(messages[0])["setup"]["generationConfig"]["responseModalities"] == ["TEXT"]


def test_vertex_only_text_only_live_model_estimates_usage_for_streamed_audio(
    vertex_only_transcribe_cost_map: None,
) -> None:
    cfg: Final = _vertex_config()
    cfg.transform_realtime_request(_audio_append_message(96000), _SYNTHETIC_TRANSCRIBE_MODEL)

    usage: Final = cfg.unbilled_usage_on_session_close(_SYNTHETIC_TRANSCRIBE_MODEL)

    assert usage is not None
    assert usage["input_token_details"]["audio_tokens"] > 0


def test_vertex_labels_and_bills_streamed_audio_at_the_declared_input_rate(
    vertex_only_transcribe_cost_map: None,
) -> None:
    cfg: Final = _vertex_config()
    cfg.record_accepted_session_update({"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}})

    forwarded: Final = cfg.transform_realtime_request(_audio_append_message(64000), _SYNTHETIC_TRANSCRIBE_MODEL)
    usage: Final = cfg.unbilled_usage_on_session_close(_SYNTHETIC_TRANSCRIBE_MODEL)

    assert json.loads(forwarded[0])["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=16000"
    assert usage is not None
    assert usage["input_token_details"]["audio_tokens"] == 50


def test_vertex_labels_streamed_audio_as_24khz_when_no_input_rate_is_declared() -> None:
    cfg: Final = _vertex_config()
    cfg.record_accepted_session_update({"type": "realtime"})

    forwarded: Final = cfg.transform_realtime_request(_audio_append_message(4800), "gemini-3.8-live")

    assert json.loads(forwarded[0])["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=24000"


def test_vertex_session_update_sends_a_declared_reasoning_effort_as_the_thinking_level() -> None:
    litellm.register_model(
        {
            f"vertex_ai/{_SYNTHETIC_LIVE_MODEL}": {
                "litellm_provider": "vertex_ai",
                "mode": "realtime",
                "reasoning_effort_levels": ["low", "high"],
            }
        }
    )

    messages: Final = _vertex_config().transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"reasoning": {"effort": "high"}}}),
        _SYNTHETIC_LIVE_MODEL,
        session_configuration_request=None,
    )

    assert json.loads(messages[0])["setup"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}


def test_vertex_session_ignores_thinking_levels_listed_only_for_google_ai_studio() -> None:
    litellm.register_model(
        {
            f"gemini/{_SYNTHETIC_LIVE_MODEL}": {
                "litellm_provider": "gemini",
                "mode": "realtime",
                "reasoning_effort_levels": ["low", "high"],
            },
            f"vertex_ai/{_SYNTHETIC_LIVE_MODEL}": {"litellm_provider": "vertex_ai", "mode": "realtime"},
        }
    )
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1", drop_params=True)

    messages: Final = cfg.transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"reasoning": {"effort": "high"}}}),
        _SYNTHETIC_LIVE_MODEL,
        session_configuration_request=None,
    )

    assert "thinkingConfig" not in json.loads(messages[0])["setup"]["generationConfig"]


def test_vertex_gemini_4_live_translate_cost_map_and_global_routing(local_model_cost_map: None) -> None:
    model_info: Final = litellm.get_model_info("vertex_ai/gemini-4-live-translate")

    assert model_info["litellm_provider"] == "vertex_ai"
    assert model_info["mode"] == "realtime"
    assert model_info["input_cost_per_audio_token"] == 3.5e-06
    assert model_info["output_cost_per_audio_token"] == 2.1e-05
    assert litellm.model_cost["vertex_ai/gemini-4-live-translate"]["supported_regions"] == ["global"]
    assert litellm.model_cost["vertex_ai/gemini-4-live-translate"]["gemini_live_translation"] is True
    assert VertexAIRealtimeConfig.health_check_mode("gemini-4-live-translate") == "realtime"

    async def _resolve_token() -> str:
        return "tok"

    cfg: Final = vertex_realtime_config(
        "gemini-4-live-translate",
        access_token="tok",
        resolve_access_token=_resolve_token,
        project="my-proj",
        location=None,
        drop_params=False,
    )
    assert isinstance(cfg, VertexAIRealtimeConfig)
    assert cfg.get_complete_url(api_base=None, model="gemini-4-live-translate") == (
        "wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
    )


@pytest.mark.parametrize("model", ["gemini-4-live-translate", "gemini-3.5-live-translate-preview"])
def test_vertex_live_translation_default_setup_sets_translation_config(local_model_cost_map: None, model: str) -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="global")

    health_setup: Final = json.loads(cfg.session_configuration_request(model))["setup"]
    session_setup: Final = json.loads(
        cfg.transform_realtime_request(
            json.dumps({"type": "session.update", "session": {}}),
            model,
            session_configuration_request=None,
        )[0]
    )["setup"]

    assert health_setup["generationConfig"]["translationConfig"] == {"targetLanguageCode": "en"}
    assert session_setup["generationConfig"]["translationConfig"] == {"targetLanguageCode": "en"}


def test_vertex_live_translation_maps_flat_and_nested_translation_params(local_model_cost_map: None) -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="global")

    flat_messages: Final = cfg.transform_realtime_request(
        json.dumps(
            {
                "type": "session.update",
                "session": {
                    "target_language_code": "es",
                    "echo_target_language": False,
                    "translation_config": {"target_language_code": "fr", "echo_target_language": True},
                },
            }
        ),
        "gemini-4-live-translate",
        session_configuration_request=None,
    )
    nested_messages: Final = cfg.transform_realtime_request(
        json.dumps(
            {
                "type": "session.update",
                "session": {"translation_config": {"targetLanguageCode": "fr", "echoTargetLanguage": True}},
            }
        ),
        "gemini-4-live-translate",
        session_configuration_request=None,
    )

    assert json.loads(flat_messages[0])["setup"]["generationConfig"]["translationConfig"] == {
        "targetLanguageCode": "es",
        "echoTargetLanguage": False,
    }
    assert json.loads(nested_messages[0])["setup"]["generationConfig"]["translationConfig"] == {
        "targetLanguageCode": "fr",
        "echoTargetLanguage": True,
    }


def test_vertex_non_translation_model_omits_default_translation_config(local_model_cost_map: None) -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    setup: Final = json.loads(cfg.session_configuration_request("gemini-live-2.5-flash"))["setup"]

    assert "translationConfig" not in setup["generationConfig"]


def test_vertex_live_translation_accepts_expanded_prebuilt_voices_and_drops_openai_stock_voices(
    local_model_cost_map: None,
) -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="global")
    prebuilt_voice: Final = "es-ES-Chirp3-HD-Aoede"

    assert (
        cfg.setup_session_update_rejection(
            "gemini-4-live-translate",
            {"target_language_code": "es", "voice": prebuilt_voice},
            setup_sent=False,
        )
        is None
    )
    prebuilt_setup: Final = json.loads(
        cfg.transform_realtime_request(
            json.dumps({"type": "session.update", "session": {"target_language_code": "es", "voice": prebuilt_voice}}),
            "gemini-4-live-translate",
            session_configuration_request=None,
        )[0]
    )["setup"]
    default_setup: Final = json.loads(
        cfg.transform_realtime_request(
            json.dumps({"type": "session.update", "session": {"target_language_code": "es", "voice": "alloy"}}),
            "gemini-4-live-translate",
            session_configuration_request=None,
        )[0]
    )["setup"]

    assert prebuilt_setup["generationConfig"]["speechConfig"] == {
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": prebuilt_voice}}
    }
    assert "speechConfig" not in default_setup["generationConfig"]


@pytest.mark.parametrize(
    ("session", "param"),
    [
        ({"target_language_code": ""}, "session.target_language_code"),
        ({"target_language_code": 123}, "session.target_language_code"),
        ({"echo_target_language": "yes"}, "session.echo_target_language"),
        ({"translation_config": "es"}, "session.translation_config"),
        ({"translation_config": {"target_language_code": ""}}, "session.translation_config.target_language_code"),
        ({"translation_config": {"echoTargetLanguage": "no"}}, "session.translation_config.echoTargetLanguage"),
    ],
)
def test_vertex_live_translation_rejects_invalid_translation_params(
    local_model_cost_map: None, session: dict[str, object], param: str
) -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="global")

    rejection: Final = cfg.setup_session_update_rejection("gemini-4-live-translate", session, setup_sent=False)

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", param)


def test_vertex_live_translation_accumulates_standalone_usage_and_bills_on_close(
    local_model_cost_map: None,
) -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="global")
    transform_input: Final = {
        "session_configuration_request": cfg.session_configuration_request("gemini-4-live-translate"),
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": [],
        "current_item_chunks": [],
        "current_delta_type": None,
    }
    usage_frame: Final = json.dumps(
        {
            "usageMetadata": {
                "promptTokenCount": 25,
                "candidatesTokenCount": 25,
                "totalTokenCount": 50,
                "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 25}],
                "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 25}],
            }
        }
    )

    for _ in range(3):
        cfg.transform_realtime_response(usage_frame, "gemini-4-live-translate", MagicMock(), transform_input)

    flushed: Final = cfg.unbilled_response_on_session_close("gemini-4-live-translate")

    assert flushed is not None
    assert flushed["response"]["status"] == "completed"
    assert flushed["response"]["status_details"] is None
    usage: Final = flushed["response"]["usage"]
    assert usage["input_tokens"] == 75
    assert usage["output_tokens"] == 75
    assert usage["total_tokens"] == 150
    assert usage["input_token_details"]["audio_tokens"] == 75
    assert usage["output_token_details"]["audio_tokens"] == 75
    cost: Final = litellm.completion_cost(
        completion_response=flushed["response"],
        model="vertex_ai/gemini-4-live-translate",
    )
    assert cost == pytest.approx(75 * 3.5e-06 + 75 * 2.1e-05)
    assert cfg.unbilled_response_on_session_close("gemini-4-live-translate") is None


def test_vertex_non_translation_model_keeps_last_standalone_usage_and_skips_close_flush(
    local_model_cost_map: None,
) -> None:
    cfg: Final = VertexAIRealtimeConfig(access_token="tok", project="my-proj", location="us-central1")
    transform_input: Final = {
        "session_configuration_request": cfg.session_configuration_request("gemini-live-2.5-flash"),
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": [],
        "current_item_chunks": [],
        "current_delta_type": None,
    }
    usage_frame: Final = json.dumps({"usageMetadata": {"promptTokenCount": 25, "candidatesTokenCount": 25}})

    cfg.transform_realtime_response(usage_frame, "gemini-live-2.5-flash", MagicMock(), transform_input)
    cfg.transform_realtime_response(usage_frame, "gemini-live-2.5-flash", MagicMock(), transform_input)

    assert cfg._pending_usage_metadata == {"promptTokenCount": 25, "candidatesTokenCount": 25}
    assert cfg.unbilled_response_on_session_close("gemini-live-2.5-flash") is None
