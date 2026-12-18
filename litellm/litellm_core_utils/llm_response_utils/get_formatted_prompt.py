from collections.abc import Iterator
from typing import Final, Literal

_INPUT_CALL_TYPES: Final = frozenset({"embedding", "aembedding", "moderation", "amoderation"})
_PROMPT_CALL_TYPES: Final = frozenset(
    {
        "text_completion",
        "atext_completion",
        "image_generation",
        "aimage_generation",
        "transcription",
        "atranscription",
        "audio_transcription",
    }
)


def get_formatted_prompt(
    data: dict,
    call_type: Literal[
        "acompletion",
        "completion",
        "embedding",
        "aembedding",
        "image_generation",
        "aimage_generation",
        "transcription",
        "atranscription",
        "audio_transcription",
        "moderation",
        "amoderation",
        "text_completion",
        "atext_completion",
    ],
) -> str:
    """
    Extracts the prompt from the input data based on the call type.

    Returns a string.
    """
    if call_type in _INPUT_CALL_TYPES or call_type in _PROMPT_CALL_TYPES:
        field: Final = "input" if call_type in _INPUT_CALL_TYPES else "prompt"
        if field not in data:
            return ""
        value: Final = data[field]
        if isinstance(value, str):
            return value
        if isinstance(value, list):

            def text_items() -> Iterator[str]:
                for item in value:
                    match item:
                        case str():
                            yield item
                        case {"text": str(text)}:
                            yield text
                        case _:
                            pass

            return "".join(text_items())
        return ""
    prompt = ""
    if call_type in {"acompletion", "completion"}:
        for message in data["messages"]:
            if message.get("content", None) is not None:
                content = message.get("content")
                if isinstance(content, str):
                    prompt += message["content"]
                elif isinstance(content, list):
                    for c in content:
                        if c["type"] == "text":
                            prompt += c["text"]
            if "tool_calls" in message:
                for tool_call in message["tool_calls"] or ():
                    if "function" in tool_call:
                        function_arguments = tool_call["function"]["arguments"]
                        prompt += function_arguments
    return prompt
