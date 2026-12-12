import io
import wave
from typing import Final

import litellm
import pytest
import respx

MODEL: Final = "openrouter/fish-audio/transcribe-2-pro:free"
PROVIDER_MODEL: Final = "fish-audio/transcribe-2-pro:free"
API_BASE: Final = "https://openrouter.ai/api/v1"
TRANSCRIPT: Final = "<|speaker:0|> Hello, this is an audio transcription test."


def _audio_bytes() -> bytes:
    buffer: Final = io.BytesIO()

    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)

    return buffer.getvalue()


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("reported_cost", (0.0, 0.0125))
@pytest.mark.parametrize("use_async", (False, True), ids=("sync", "async"))
async def test_openrouter_transcription_sends_multipart_audio(
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
    reported_cost: float,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "<OPENROUTER_KEY>")
    monkeypatch.setenv("OPENAI_API_KEY", "<OPENAI_KEY>")
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OR_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "openrouter_key", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    audio: Final = _audio_bytes()

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{API_BASE}/audio/transcriptions").respond(
            200,
            json={
                "text": TRANSCRIPT,
                "usage": {"seconds": 4, "cost": reported_cost},
            },
        )

        response: Final = (
            await litellm.atranscription(
                model=MODEL,
                file=("sample.wav", audio, "audio/wav"),
                max_retries=0,
            )
            if use_async
            else litellm.transcription(
                model=MODEL,
                file=("sample.wav", audio, "audio/wav"),
                max_retries=0,
            )
        )

        assert route.call_count == 1

        request: Final = route.calls.last.request

        assert request.headers["authorization"] == "Bearer <OPENROUTER_KEY>"
        assert request.headers["content-type"].startswith("multipart/form-data")
        assert b'name="model"' in request.content
        assert PROVIDER_MODEL.encode() in request.content
        assert b'name="file"' in request.content
        assert audio in request.content

    assert response.text == TRANSCRIPT
    assert response.usage is not None
    assert response.usage.type == "duration"
    assert response.usage.seconds == 4
    assert response._hidden_params["response_cost"] == pytest.approx(reported_cost)
    assert litellm.completion_cost(
        completion_response=response,
        model=MODEL,
        call_type="transcription",
    ) == pytest.approx(reported_cost)


@pytest.mark.usefixtures("local_model_cost_map")
def test_openrouter_transcription_does_not_use_openai_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OR_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "<OPENAI_KEY>")
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openrouter_key", None)
    monkeypatch.setattr(litellm, "openai_key", "<OPENAI_KEY>")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock(assert_all_called=False) as upstream:
        with pytest.raises(litellm.AuthenticationError):
            litellm.transcription(
                model=MODEL,
                file=("sample.wav", _audio_bytes(), "audio/wav"),
                max_retries=0,
            )

        assert upstream.calls.call_count == 0


@pytest.mark.usefixtures("local_model_cost_map")
def test_openrouter_transcription_explicit_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from email import policy
    from email.parser import BytesParser

    monkeypatch.setenv("OPENROUTER_API_KEY", "<ENV_KEY>")
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    custom_base: Final = "https://example.com/api/v1"

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{custom_base}/audio/transcriptions").respond(
            200,
            json={
                "text": TRANSCRIPT,
                "usage": {"seconds": 4, "cost": 0},
            },
        )

        response: Final = litellm.transcription(
            model=MODEL,
            file=("sample.wav", _audio_bytes(), "audio/wav"),
            api_key="<EXPLICIT_KEY>",
            api_base=custom_base,
            language="en",
            temperature=0.0,
            response_format="json",
            max_retries=0,
        )

        assert route.call_count == 1

        request: Final = route.calls.last.request
        assert request.headers["authorization"] == "Bearer <EXPLICIT_KEY>"

        message: Final = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content
        )

        fields: Final = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }

        assert fields["model"] == PROVIDER_MODEL.encode()
        assert fields["language"] == b"en"
        assert float(fields["temperature"]) == 0.0
        assert fields["response_format"] == b"json"
        assert fields["file"] == _audio_bytes()

    assert response.text == TRANSCRIPT


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("use_async", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize("status_code", (400, 401, 429, 500))
async def test_openrouter_transcription_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
    status_code: int,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "<API_KEY>")
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{API_BASE}/audio/transcriptions").respond(
            status_code,
            json={
                "error": {
                    "message": "Transcription request failed",
                    "code": status_code,
                },
            },
        )

        expected_error: Final = {
            400: litellm.BadRequestError,
            401: litellm.AuthenticationError,
            429: litellm.RateLimitError,
            500: litellm.APIError,
        }[status_code]

        if use_async:
            with pytest.raises(expected_error) as async_error:
                await litellm.atranscription(
                    model=MODEL,
                    file=("sample.wav", _audio_bytes(), "audio/wav"),
                    max_retries=0,
                )
            assert async_error.value.status_code == status_code
        else:
            with pytest.raises(expected_error) as sync_error:
                litellm.transcription(
                    model=MODEL,
                    file=("sample.wav", _audio_bytes(), "audio/wav"),
                    max_retries=0,
                )
            assert sync_error.value.status_code == status_code

        assert route.call_count == 1
