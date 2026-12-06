import base64
import io
import wave
from typing import Final
from unittest.mock import MagicMock

import pytest

import litellm
from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS
from litellm.endpoints.speech.speech_to_completion_bridge.transformation import (
    SpeechToCompletionBridgeTransformationHandler,
)
from litellm.types.llms.openai import ChatCompletionUserMessage
from litellm.types.utils import ChatCompletionAudioResponse, Choices, Message, ModelResponse

GEMINI_TTS_MODEL: Final = "gemini-3.1-flash-tts-preview"
PCM_BYTES: Final = b"\x01\x02\x03\x04" * 6


def _model_response(model: str, pcm: bytes) -> ModelResponse:
    audio: Final = ChatCompletionAudioResponse(
        data=base64.b64encode(pcm).decode(), expires_at=0, transcript="hello"
    )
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
        response_format="pcm",
    )

    assert response.response.content == PCM_BYTES
    assert response.response.headers["content-type"] == "audio/pcm"


@pytest.mark.parametrize("pcm", [PCM_BYTES, b"\xff\xff\x00\x00" * 6], ids=["pcm", "pcm-that-sniffs-as-mpeg"])
@pytest.mark.parametrize("response_format", ["wav", None])
def test_gemini_tts_wav_and_default_responses_wrap_pcm_in_wav(response_format: str | None, pcm: bytes) -> None:
    response: Final = SpeechToCompletionBridgeTransformationHandler().transform_response(
        model_response=_model_response(GEMINI_TTS_MODEL, pcm),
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
        response_format=response_format,
    )

    assert response.response.content == stereo_wav.getvalue()
    assert response.response.headers["content-type"] == "audio/wav"


def test_non_gemini_response_keeps_original_bytes_and_mpeg_content_type() -> None:
    response: Final = SpeechToCompletionBridgeTransformationHandler().transform_response(
        model_response=_model_response("gpt-4o-audio-preview", PCM_BYTES),
        response_format="mp3",
    )

    assert response.response.content == PCM_BYTES
    assert response.response.headers["content-type"] == "audio/mpeg"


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


def _declare_speech_metadata(monkeypatch: pytest.MonkeyPatch, model: str, vertex: bool, ai_studio: bool) -> None:
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{model}", {"supports_speech_metadata": vertex})
    monkeypatch.setitem(litellm.model_cost, f"gemini/{model}", {"supports_speech_metadata": ai_studio})


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "vertex_ai_beta", "gemini"])
def test_gemini_tts_request_sends_instructions_as_speech_metadata_style(
    monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str
) -> None:
    _declare_speech_metadata(monkeypatch, GEMINI_TTS_MODEL, vertex=True, ai_studio=True)
    request: Final = _bridge_request_with_instructions("Whisper, slowly", custom_llm_provider, GEMINI_TTS_MODEL)

    styled_message: Final[ChatCompletionUserMessage] = {
        "role": "user",
        "content": [{"type": "text", "text": "Hello from LiteLLM", "speech_metadata": {"style": "Whisper, slowly"}}],
    }
    assert "instructions" not in request
    assert request["messages"] == [styled_message]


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
    _declare_speech_metadata(monkeypatch, GEMINI_TTS_MODEL, vertex=vertex, ai_studio=ai_studio)

    with pytest.raises(litellm.UnsupportedParamsError, match=message) as error:
        _bridge_request_with_instructions(instructions, custom_llm_provider, GEMINI_TTS_MODEL)
    assert error.value.status_code == 400

    dropped: Final = _bridge_request_with_instructions(
        instructions, custom_llm_provider, GEMINI_TTS_MODEL, drop_params=True
    )
    assert dropped["messages"] == [{"role": "user", "content": "Hello from LiteLLM"}]


def test_gemini_tts_request_sends_instructions_to_a_model_missing_from_the_cost_map() -> None:
    request: Final = _bridge_request_with_instructions("Whisper", "vertex_ai", "gemini-speech-style-unlisted-tts")

    assert request["messages"] == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Hello from LiteLLM", "speech_metadata": {"style": "Whisper"}}],
        }
    ]
