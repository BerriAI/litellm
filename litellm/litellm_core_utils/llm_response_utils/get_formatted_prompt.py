from collections.abc import Iterator, Mapping
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    iter_items,
    joined,
    json_contains,
    require_get,
    subscript,
)

_INPUT_ITEMS: Final = TypeAdapter(tuple[object, ...])

FormattedPromptCallType: TypeAlias = Literal[
    "acompletion",
    "completion",
    "embedding",
    "aembedding",
    "image_generation",
    "aimage_generation",
    "audio_transcription",
    "atranscription",
    "transcription",
    "moderation",
    "amoderation",
    "text_completion",
    "atext_completion",
]


def _get_prompt_from_input(input_data: object, model: str) -> str:
    if isinstance(input_data, str):
        return input_data
    if not isinstance(input_data, (list, tuple)):
        return ""
    items: Final = _INPUT_ITEMS.validate_python(input_data)
    tokens: Final = tuple(token for token in items if isinstance(token, int) and not isinstance(token, bool))
    if tokens and len(tokens) == len(items):
        import litellm

        return str(litellm.decode(model=model, tokens=tokens))
    return "".join(item for item in items if isinstance(item, str))


def _get_batch_prompt(data: Mapping[str, object], field: str) -> str:
    value: Final = data.get(field)
    if isinstance(value, str):
        return value
    if not isinstance(value, (list, tuple)):
        return ""
    name: Final = data.get("model")
    model: Final = name if isinstance(name, str) else ""
    items: Final = _INPUT_ITEMS.validate_python(value)
    if any(isinstance(item, (list, tuple)) for item in items):
        return "".join(_get_prompt_from_input(item, model) for item in items)
    return _get_prompt_from_input(items, model)


def _chat_prompt_parts(messages: object) -> Iterator[object]:
    for message in iter_items(messages):
        fields = require_get(message)
        content = fields.get("content")
        if isinstance(content, str):
            yield content
        elif (parts := as_object_list(content)) is not None:
            for part in parts:
                if subscript(part, "type") == "text":
                    yield subscript(part, "text")
        for tool_call in iter_items(fields.get("tool_calls") or ()):
            if json_contains(tool_call, "function"):
                yield subscript(subscript(tool_call, "function"), "arguments")


def get_formatted_prompt(data: Mapping[str, object], call_type: FormattedPromptCallType) -> str:
    """Extract text from the request fields used by each call type."""
    if call_type in ("acompletion", "completion"):
        return joined("", _chat_prompt_parts(data["messages"]))
    if call_type in ("embedding", "aembedding", "moderation", "amoderation"):
        return _get_batch_prompt(data, "input")
    if call_type in ("text_completion", "atext_completion"):
        return _get_batch_prompt(data, "prompt")
    if (
        call_type in ("image_generation", "aimage_generation", "audio_transcription", "atranscription", "transcription")
        and "prompt" in data
        and isinstance(data["prompt"], str)
    ):
        return data["prompt"]
    return ""
