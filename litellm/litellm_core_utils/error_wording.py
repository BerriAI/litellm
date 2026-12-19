import re
from typing import Final

_RATE_LIMIT_WORDING: Final = re.compile(r"rate[\s_\-]*limit|service tier capacity exceeded", re.IGNORECASE)

_CONTEXT_WINDOW_WORDING: Final = (
    "exceed context limit",
    "this model's maximum context length is",
    "requested token count exceeds the model's maximum context length",
    "string too long. expected a string with maximum length",
    "model's maximum context limit",
    "is longer than the model's context length",
    "input tokens exceed the configured limit",
    "`inputs` tokens + `max_new_tokens` must be",
    "exceeds the available context size",  # llama.cpp/Lemonade
    "exceeds the maximum number of tokens allowed",  # Gemini
    '"code": "context_length_exceeded"',
    "prompt is too long",
)

_TIMEOUT_WORDING: Final = (
    "Request Timeout Error",
    "Request timed out",
    "Timed out generating response",
    "The read operation timed out",
)

_OVERLOADED_WORDING: Final = ("overloaded_error", "Overloaded")


def mentions_rate_limit(text: str) -> bool:
    return _RATE_LIMIT_WORDING.search(text) is not None


def mentions_context_window_exceeded(text: str) -> bool:
    lowered: Final = text.lower()
    # Exclude param validation errors (e.g. OpenAI "user" param max 64 chars)
    if "string_above_max_length" in lowered or ("invalid 'user'" in lowered and "string too long" in lowered):
        return False
    return (
        any(phrase in lowered for phrase in _CONTEXT_WINDOW_WORDING)
        or ("current length is" in lowered and "while limit is" in lowered)  # Cerebras
        or ("maximum input length is" in lowered and "tokens" in lowered)
        or ("input too long:" in lowered and "input tokens, limit is" in lowered)
    )


def mentions_timeout(text: str) -> bool:
    return any(phrase in text for phrase in _TIMEOUT_WORDING)


def mentions_overloaded(text: str) -> bool:
    return any(phrase in text for phrase in _OVERLOADED_WORDING)


def mentions_invalid_api_key(text: str) -> bool:
    return "Invalid API Key" in text
