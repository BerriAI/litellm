import base64
import io
import wave
from typing import Final, Literal
from unittest.mock import MagicMock

import pytest

import litellm
from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS
from litellm.endpoints.speech.speech_to_completion_bridge.transformation import (
    SpeechToCompletionBridgeTransformationHandler,
)
from litellm.llms.vertex_ai.gemini.transformation import gemini_convert_messages_with_history
from litellm.types.utils import ChatCompletionAudioResponse, Choices, Message, ModelResponse

pytestmark = pytest.mark.usefixtures("local_model_cost_map")

GEMINI_TTS_MODEL: Final = "gemini-3.1-flash-tts-preview"
PCM_BYTES: Final = b"\x01\x02\x03\x04" * 6


def _model_response(model: str, pcm: bytes) -> ModelResponse:
    audio: Final = ChatCompletionAudioResponse(data=base64.b64encode(pcm).decode(), expires_at=0, transcript="hello")
    return ModelResponse(model=model, choices=[Choices(message=Message(content=None, audio=audio))])


def _bridge_request(response_format: str | None) -> dict:
    optional_params: Final = (
        {"temperature": 0.4} if response_format is None else {"temperature": 0.4, "response_format": response_format}
    )
    return SpeechToCompletionBridgeTransformationHandler().transform_request(
        model=GEMINI_TTS_MODEL,
        input="Hello from LiteLLM",
        voice="Kore",
        optional_params=optional_params,
        litellm_params={},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider="gemini",
    )


@pytest.mark.parametrize("response_format", ["wav", "pcm", None])
def test_gemini_tts_request_keeps_speech_response_format_out_of_chat_params(response_format: str | None) -> None:
    request: Final = _bridge_request(response_format)

    assert "response_format" not in request
    assert request["audio"] == {"voice": "Kore", "format": "pcm16"}
    assert request["temperature"] == 0.4
    assert request["modalities"] == ["audio"]

    gemini_params: Final = litellm.get_optional_params(
        model=GEMINI_TTS_MODEL,
        custom_llm_provider="gemini",
        **{param: value for param, value in request.items() if param in OPENAI_CHAT_COMPLETION_PARAMS},
    )
    assert gemini_params["speechConfig"] == {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}
    assert "responseMimeType" not in gemini_params


def test_non_gemini_request_forwards_speech_response_format_as_audio_format() -> None:
    request: Final = SpeechToCompletionBridgeTransformationHandler().transform_request(
        model="gpt-4o-audio-preview",
        input="Hello from LiteLLM",
        voice="alloy",
        optional_params={"response_format": "wav"},
        litellm_params={},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider="openai",
    )

    assert "response_format" not in request
    assert request["audio"] == {"voice": "alloy", "format": "wav"}


def test_gemini_request_keeps_voice_beside_nested_speech_config() -> None:
    request: Final = SpeechToCompletionBridgeTransformationHandler().transform_request(
        model=GEMINI_TTS_MODEL,
        input="Bonjour",
        voice={"speech_config": {"language_code": "fr-FR"}, "voice": "Kore"},
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider="gemini",
    )

    assert request["audio"]["speech_config"] == {
        "languageCode": "fr-FR",
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}},
    }


def test_gemini_request_keeps_voice_object_for_a_model_alias_map_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {"voice-alias": GEMINI_TTS_MODEL})

    request: Final = SpeechToCompletionBridgeTransformationHandler().transform_request(
        model="voice-alias",
        input="Hello there",
        voice={"voice": "Puck"},
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider="gemini",
    )

    assert request["audio"] == {
        "speech_config": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}},
        "format": "pcm16",
    }


@pytest.mark.parametrize("wrapper", (None, "speech_config", "speechConfig"))
def test_gemini_request_keeps_voice_and_language_without_audio_format(wrapper: str | None) -> None:
    voice: Final = {"language_code": "fr-FR", "voice": "Kore", "format": "pcm16"}
    request: Final = SpeechToCompletionBridgeTransformationHandler().transform_request(
        model=GEMINI_TTS_MODEL,
        input="Bonjour",
        voice=voice if wrapper is None else {wrapper: voice},
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider="gemini",
    )

    assert request["audio"]["speech_config"] == {
        "languageCode": "fr-FR",
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}},
    }


@pytest.mark.parametrize(
    ("drop_params", "voice_config"),
    [
        (True, {"prebuiltVoiceConfig": {"voiceName": "Kore"}}),
        (False, {"prebuiltVoiceConfig": {"voiceName": "Kore", "style": "calm"}, "tone": "warm"}),
    ],
)
def test_gemini_request_drops_unknown_nested_voice_fields_only_with_drop_params(
    drop_params: bool, voice_config: dict[str, object]
) -> None:
    request: Final = SpeechToCompletionBridgeTransformationHandler().transform_request(
        model=GEMINI_TTS_MODEL,
        input="Bonjour",
        voice={"voice_config": {"prebuilt_voice_config": {"voice_name": "Kore", "style": "calm"}, "tone": "warm"}},
        optional_params={},
        litellm_params={"drop_params": drop_params},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider="gemini",
    )

    assert request["audio"]["speech_config"] == {"voiceConfig": voice_config}


def test_gemini_request_reads_snake_case_wrapper_beside_null_camel_case_wrapper() -> None:
    request: Final = SpeechToCompletionBridgeTransformationHandler().transform_request(
        model=GEMINI_TTS_MODEL,
        input="Bonjour",
        voice={"speechConfig": None, "speech_config": {"voice_name": "Kore"}},
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider="gemini",
    )

    assert request["audio"]["speech_config"] == {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}


@pytest.mark.parametrize("response_format", ["mp3", "flac", "opus", "aac"])
def test_gemini_tts_request_rejects_formats_gemini_cannot_produce(response_format: str) -> None:
    with pytest.raises(litellm.BadRequestError) as excinfo:
        _bridge_request(response_format)

    assert excinfo.value.status_code == 400
    assert response_format in str(excinfo.value)
    assert "pcm" in str(excinfo.value)
    assert "wav" in str(excinfo.value)


def test_gemini_tts_pcm_response_returns_raw_pcm_bytes() -> None:
    response: Final = SpeechToCompletionBridgeTransformationHandler().transform_response(
        model_response=_model_response(GEMINI_TTS_MODEL, PCM_BYTES),
        model=GEMINI_TTS_MODEL,
        response_format="pcm",
    )

    assert response.response.content == PCM_BYTES
    assert response.response.headers["content-type"] == "audio/pcm"


@pytest.mark.parametrize("pcm", [PCM_BYTES, b"\xff\xff\x00\x00" * 6], ids=["pcm", "pcm-that-sniffs-as-mpeg"])
@pytest.mark.parametrize("response_format", ["wav", None])
def test_gemini_tts_wav_and_default_responses_wrap_pcm_in_wav(response_format: str | None, pcm: bytes) -> None:
    response: Final = SpeechToCompletionBridgeTransformationHandler().transform_response(
        model_response=_model_response(GEMINI_TTS_MODEL, pcm),
        model=GEMINI_TTS_MODEL,
        response_format=response_format,
    )

    body: Final = response.response.content
    assert body[:4] == b"RIFF"
    assert body[8:12] == b"WAVE"
    assert body[44:] == pcm
    assert response.response.headers["content-type"] == "audio/wav"


@pytest.mark.parametrize("response_format", ["wav", None])
def test_gemini_tts_wav_response_keeps_audio_that_is_already_wav_as_is(response_format: str | None) -> None:
    stereo_wav: Final = io.BytesIO()
    with wave.open(stereo_wav, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(PCM_BYTES)

    response: Final = SpeechToCompletionBridgeTransformationHandler().transform_response(
        model_response=_model_response(GEMINI_TTS_MODEL, stereo_wav.getvalue()),
        model=GEMINI_TTS_MODEL,
        response_format=response_format,
    )

    assert response.response.content == stereo_wav.getvalue()
    assert response.response.headers["content-type"] == "audio/wav"


def test_non_gemini_response_keeps_original_bytes_and_mpeg_content_type() -> None:
    response: Final = SpeechToCompletionBridgeTransformationHandler().transform_response(
        model_response=_model_response("gpt-4o-audio-preview", PCM_BYTES),
        model="gpt-4o-audio-preview",
        response_format="mp3",
    )

    assert response.response.content == PCM_BYTES
    assert response.response.headers["content-type"] == "audio/mpeg"


@pytest.mark.parametrize(
    ("requested_model", "served_model"),
    [(GEMINI_TTS_MODEL, "served-speech-alias"), ("requested-speech-alias", GEMINI_TTS_MODEL)],
)
def test_gemini_response_wraps_wav_when_either_model_name_is_gemini_tts(
    requested_model: str, served_model: str
) -> None:
    response: Final = SpeechToCompletionBridgeTransformationHandler().transform_response(
        model_response=_model_response(served_model, PCM_BYTES),
        model=requested_model,
        response_format=None,
    )

    assert response.response.content[:4] == b"RIFF"
    assert response.response.headers["content-type"] == "audio/wav"


def _bridge_request_with_instructions(
    instructions: object, custom_llm_provider: str, model: str, drop_params: bool = False
) -> dict[str, object]:
    return SpeechToCompletionBridgeTransformationHandler().transform_request(
        model=model,
        input="Hello from LiteLLM",
        voice="Kore",
        optional_params={"instructions": instructions, "response_format": "wav"},
        litellm_params={"drop_params": True} if drop_params else {},
        headers={},
        litellm_logging_obj=MagicMock(),
        custom_llm_provider=custom_llm_provider,
    )


def _declare_speech_style(monkeypatch: pytest.MonkeyPatch, model: str, vertex: bool, ai_studio: bool) -> None:
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{model}", {"supports_speech_style": vertex})
    monkeypatch.setitem(litellm.model_cost, f"gemini/{model}", {"supports_speech_style": ai_studio})


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "vertex_ai_beta", "gemini"])
def test_gemini_tts_request_sends_instructions_as_speech_metadata_style(
    monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str
) -> None:
    _declare_speech_style(monkeypatch, GEMINI_TTS_MODEL, vertex=True, ai_studio=True)
    request: Final = _bridge_request_with_instructions("Whisper, slowly", custom_llm_provider, GEMINI_TTS_MODEL)

    assert "instructions" not in request
    assert request["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello from LiteLLM", "speech_metadata": {"style": "Whisper, slowly"}}
            ],
        }
    ]


SPEECH_STYLE_MODEL: Final = "gemini-speech-style-tts"
STYLED_TEXT_BLOCK: Final = {"type": "text", "text": "Hello from LiteLLM", "speech_metadata": {"style": "Whisper, slowly"}}


def _convert_styled_text(model: str, custom_llm_provider: Literal["vertex_ai", "gemini"]) -> list[object]:
    return gemini_convert_messages_with_history(
        messages=[{"role": "user", "content": [STYLED_TEXT_BLOCK]}],
        model=model,
        custom_llm_provider=custom_llm_provider,
    )


@pytest.mark.parametrize(
    ("custom_llm_provider", "cost_map_row", "expected_part"),
    [
        pytest.param(
            "vertex_ai",
            {"supports_speech_style": True},
            {"text": "Hello from LiteLLM", "speechMetadata": {"style": "Whisper, slowly"}},
            id="vertex-supports-style",
        ),
        pytest.param(
            "gemini",
            {"supports_speech_style": True},
            {"text": "Hello from LiteLLM", "speechMetadata": {"style": "Whisper, slowly"}},
            id="ai-studio-supports-style",
        ),
        pytest.param(
            "gemini", {"supports_speech_style": False}, {"text": "Hello from LiteLLM"}, id="ai-studio-rejects-style"
        ),
        pytest.param("gemini", {"mode": "chat"}, {"text": "Hello from LiteLLM"}, id="chat-model-without-flag"),
        pytest.param("vertex_ai", None, {"text": "Hello from LiteLLM"}, id="model-not-in-cost-map"),
    ],
)
def test_gemini_conversion_sends_speech_metadata_only_when_the_cost_map_supports_style(
    monkeypatch: pytest.MonkeyPatch,
    custom_llm_provider: Literal["vertex_ai", "gemini"],
    cost_map_row: dict[str, object] | None,
    expected_part: dict[str, object],
) -> None:
    if cost_map_row is not None:
        monkeypatch.setitem(litellm.model_cost, f"{custom_llm_provider}/{SPEECH_STYLE_MODEL}", cost_map_row)

    assert _convert_styled_text(SPEECH_STYLE_MODEL, custom_llm_provider) == [
        {"role": "user", "parts": [expected_part]}
    ]


def test_gemini_conversion_reads_the_speech_style_flag_of_the_calling_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{SPEECH_STYLE_MODEL}", {"supports_speech_style": True})
    monkeypatch.setitem(litellm.model_cost, f"gemini/{SPEECH_STYLE_MODEL}", {"supports_speech_style": False})

    assert _convert_styled_text(SPEECH_STYLE_MODEL, "vertex_ai") == [
        {"role": "user", "parts": [{"text": "Hello from LiteLLM", "speechMetadata": {"style": "Whisper, slowly"}}]}
    ]
    assert _convert_styled_text(SPEECH_STYLE_MODEL, "gemini") == [
        {"role": "user", "parts": [{"text": "Hello from LiteLLM"}]}
    ]


@pytest.mark.parametrize(
    ("instructions", "custom_llm_provider", "model"),
    [
        pytest.param("Whisper, slowly", "openai", "gpt-4o-audio-preview", id="not-gemini"),
        pytest.param("", "vertex_ai", GEMINI_TTS_MODEL, id="empty-instructions"),
        pytest.param(None, "vertex_ai", GEMINI_TTS_MODEL, id="no-instructions"),
    ],
)
def test_request_keeps_plain_text_input_when_instructions_have_no_speech_metadata_target(
    instructions: object, custom_llm_provider: str, model: str
) -> None:
    request: Final = _bridge_request_with_instructions(instructions, custom_llm_provider, model)

    assert "instructions" not in request
    assert request["messages"] == [{"role": "user", "content": "Hello from LiteLLM"}]


@pytest.mark.parametrize(
    ("instructions", "custom_llm_provider", "vertex", "ai_studio", "message"),
    [
        pytest.param("Whisper", "gemini", True, False, "does not support instructions", id="ai-studio-flag-false"),
        pytest.param("Whisper", "vertex_ai", False, True, "does not support instructions", id="vertex-flag-false"),
        pytest.param("Whisper", "vertex_ai_beta", False, True, "does not support instructions", id="vertex-beta"),
        pytest.param({"style": "Whisper"}, "vertex_ai", True, True, "needs instructions to be a string", id="not-str"),
    ],
)
def test_gemini_tts_request_rejects_instructions_the_model_cannot_follow_unless_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    instructions: object,
    custom_llm_provider: str,
    vertex: bool,
    ai_studio: bool,
    message: str,
) -> None:
    _declare_speech_style(monkeypatch, GEMINI_TTS_MODEL, vertex=vertex, ai_studio=ai_studio)

    with pytest.raises(litellm.UnsupportedParamsError, match=message) as error:
        _bridge_request_with_instructions(instructions, custom_llm_provider, GEMINI_TTS_MODEL)
    assert error.value.status_code == 400

    dropped: Final = _bridge_request_with_instructions(
        instructions, custom_llm_provider, GEMINI_TTS_MODEL, drop_params=True
    )
    assert dropped["messages"] == [{"role": "user", "content": "Hello from LiteLLM"}]


def test_gemini_tts_request_rejects_instructions_for_a_model_missing_from_the_cost_map() -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="does not support instructions"):
        _bridge_request_with_instructions("Whisper", "vertex_ai", "gemini-speech-style-unlisted-tts")


@pytest.mark.parametrize(
    "speech_metadata",
    [
        pytest.param(None, id="absent"),
        pytest.param({}, id="no-style"),
        pytest.param({"style": ""}, id="empty-style"),
        pytest.param({"style": 3}, id="style-not-a-string"),
        pytest.param("Whisper", id="metadata-not-a-mapping"),
    ],
)
def test_gemini_user_text_part_without_a_usable_style_is_text_only(
    monkeypatch: pytest.MonkeyPatch, speech_metadata: object
) -> None:
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{GEMINI_TTS_MODEL}", {"supports_speech_style": True})
    text_block: Final = {"type": "text", "text": "Hello from LiteLLM"}
    block: Final = text_block if speech_metadata is None else {**text_block, "speech_metadata": speech_metadata}

    contents: Final = gemini_convert_messages_with_history(
        messages=[{"role": "user", "content": [block]}], model=GEMINI_TTS_MODEL, custom_llm_provider="vertex_ai"
    )

    assert contents == [{"role": "user", "parts": [{"text": "Hello from LiteLLM"}]}]
