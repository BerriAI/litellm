from typing import Final

from litellm.exceptions import ModifyResponseException
from litellm.types.utils import Choices, Message, ModelResponse, TextChoices, TextCompletionResponse, Usage


def blocked_reply_usage(original_response: object | None) -> Usage:
    """
    Token usage for a synthetic guardrail-blocked response.

    A post-call block replaces the LLM's response with the violation message,
    but the upstream call already consumed tokens -- report that real usage
    (carried on ``ModifyResponseException.original_response``) rather than
    discarding it. Pre-call blocks never invoked the LLM (no original_response),
    so usage is zero.
    """
    usage: Final = getattr(original_response, "usage", None) if original_response is not None else None
    if isinstance(usage, Usage):
        return usage
    return Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)


def chat_passthrough_reply(block: ModifyResponseException) -> ModelResponse:
    return ModelResponse(
        model=block.model,
        choices=[Choices(message=Message(content=block.message), finish_reason="content_filter")],
        usage=blocked_reply_usage(block.original_response),
    )


def text_completion_passthrough_reply(block: ModifyResponseException) -> TextCompletionResponse:
    return TextCompletionResponse(
        model=block.model,
        choices=[TextChoices(index=0, text=block.message, finish_reason="content_filter")],
        usage=blocked_reply_usage(block.original_response),
    )
