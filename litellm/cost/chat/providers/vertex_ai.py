"""The character counts Vertex AI bills a chat call by, which the Rust cost core prices."""

from collections.abc import Sequence

import litellm
from litellm.types.utils import ModelResponse


def vertex_prompt_characters(messages: Sequence[object], prompt_characters: int | None) -> int | None:
    if len(messages) == 0:
        return prompt_characters
    return litellm.utils.count_characters(
        text=litellm.utils.get_formatted_prompt(data={"messages": messages}, call_type="completion")
    )


def vertex_completion_characters(completion_response: object) -> int | None:
    if not isinstance(completion_response, ModelResponse):
        return None
    return litellm.utils.count_characters(text=litellm.utils.get_response_string(response_obj=completion_response))
