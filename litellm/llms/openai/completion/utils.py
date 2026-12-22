import inspect
from collections.abc import Mapping, Sequence
from functools import cache
from typing import (
    Any,  # noqa: TID251  # the SDK call only takes a splatted dict whose values are Any
    Final,
    cast,
)

from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_content_list_to_str,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    AllPromptValues,
    OpenAITextCompletionUserMessage,
)


@cache
def _create_keywords() -> frozenset[str]:
    from openai.resources.completions import Completions

    return frozenset(inspect.signature(Completions.create).parameters)


def as_create_arguments(
    request: Mapping[str, object],
) -> dict[str, Any]:  # mutable-ok: splatted into the SDK call, whose typed keywords only accept Any from a dict
    """Request fields `completions.create()` has no keyword for go in `extra_body`, so the provider still gets them."""
    create_keywords: Final = _create_keywords()
    body_only: Final = {key: value for key, value in request.items() if key not in create_keywords}
    if not body_only:
        return dict(request)
    extra_body: Final = request.get("extra_body")
    return {
        **{key: value for key, value in request.items() if key in create_keywords},
        "extra_body": {**body_only, **(extra_body if isinstance(extra_body, Mapping) else {})},
    }


def is_tokens_or_list_of_tokens(value: Sequence[object]) -> bool:
    # Check if it's a list of integers (tokens)
    if isinstance(value, list) and all(isinstance(item, int) for item in value):
        return True
    # Check if it's a list of lists of integers (list of tokens)
    if isinstance(value, list) and all(
        isinstance(item, list) and all(isinstance(i, int) for i in item) for item in value
    ):
        return True
    return False


def transform_prompt(
    messages: list[AllMessageValues] | list[OpenAITextCompletionUserMessage],
) -> AllPromptValues:
    if len(messages) == 1:  # base case
        message_content: Final = messages[0].get("content")
        if message_content and isinstance(message_content, list) and is_tokens_or_list_of_tokens(message_content):
            openai_prompt: AllPromptValues = cast(AllPromptValues, message_content)
        else:
            openai_prompt = ""
            content = convert_content_list_to_str(cast(AllMessageValues, messages[0]))
            openai_prompt += content
    else:
        prompt_str_list: Final[list[str]] = []
        for m in messages:
            try:  # expect list of int/list of list of int to be a 1 message array only.
                content = convert_content_list_to_str(cast(AllMessageValues, m))
                prompt_str_list.append(content)
            except Exception as e:
                raise e
        openai_prompt = prompt_str_list
    return openai_prompt


_transform_prompt = transform_prompt
