from typing import Final

_GROQ_WHISPER_TRANSCRIPTION_MODELS: Final = frozenset({"whisper-large-v3", "whisper-large-v3-turbo"})
_GROQ_MINIMUM_TRANSCRIPTION_SECONDS: Final = 10.0


def transcription_billed_duration(model: str, custom_llm_provider: str, duration: float) -> float:
    if custom_llm_provider == "groq" and model in _GROQ_WHISPER_TRANSCRIPTION_MODELS and duration > 0:
        return max(duration, _GROQ_MINIMUM_TRANSCRIPTION_SECONDS)
    return duration
