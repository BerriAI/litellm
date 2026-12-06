import io
from typing import Final

import httpx
import pytest
import respx

import litellm


@respx.mock
def test_transcription_sends_the_timestamp_granularities_groq_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_BASE", raising=False)
    route: Final = respx.post("https://api.groq.com/openai/v1/audio/transcriptions").mock(
        return_value=httpx.Response(
            200,
            json={
                "task": "transcribe",
                "language": "english",
                "duration": 0.5,
                "text": "hi",
                "words": [{"word": "hi", "start": 0.0, "end": 0.5}],
            },
        )
    )

    response = litellm.transcription(  # pyright: ignore[reportUnknownMemberType]  # transcription() takes untyped **kwargs
        model="groq/whisper-large-v3",
        file=("audio.wav", io.BytesIO(b"RIFF0000WAVEfmt "), "audio/wav"),
        api_key="test-key",
        response_format="verbose_json",
        timestamp_granularities=["word"],
    )

    assert route.call_count == 1
    sent_form: Final = route.calls.last.request.content
    assert b'name="timestamp_granularities[]"\r\n\r\nword' in sent_form
    assert isinstance(response, litellm.TranscriptionResponse)
    assert response.text == "hi"
