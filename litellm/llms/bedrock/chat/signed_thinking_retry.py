from collections.abc import Callable, Coroutine, Iterable, Sequence
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from litellm._logging import verbose_logger
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.chat.native_output_fallback import (
    NativeOutputAttemptResult,
    NativeOutputResponse,
    build_bedrock_recovered_provider_error,
)
from litellm.llms.bedrock.common_utils import bedrock_converse_target_unidentified
from litellm.types.llms.openai import AllMessageValues, ChatCompletionAssistantMessage

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

SignedThinkingAttempt: TypeAlias = Callable[[], NativeOutputAttemptResult]
SignedThinkingResend: TypeAlias = Callable[[tuple[AllMessageValues, ...]], NativeOutputAttemptResult]
Item = TypeVar("Item")

_TRIGGER: Final = "signed_thinking_drop"
_SIGNED_REASONING_REJECTIONS: Final = (
    "doesn't support the reasoningContent.reasoningText",
    "User messages cannot contain reasoning content",
    "The model returned the following errors: invalid encrypted reasoning",
    "The model returned the following errors: The provided request is not valid",
)


def is_bedrock_signed_reasoning_rejection(error: BaseLLMException) -> bool:
    return error.status_code == 400 and any(marker in error.message for marker in _SIGNED_REASONING_REJECTIONS)


def _is_signed_thinking(item: object) -> bool:
    match item:
        case {"type": "thinking" | "redacted_thinking", "signature": str() as signature} if signature:
            return True
        case _:
            return False


def _carries_signed_thinking(message: AllMessageValues) -> bool:
    if message["role"] != "assistant":
        return False
    content: Final = message.get("content")
    return any(map(_is_signed_thinking, message.get("thinking_blocks") or ())) or (
        isinstance(content, list) and any(map(_is_signed_thinking, content))
    )


def _without_signed(items: Iterable[Item]) -> tuple[Item, ...]:
    return tuple(item for item in items if not _is_signed_thinking(item))


def _assistant_without_signed_thinking(message: ChatCompletionAssistantMessage) -> ChatCompletionAssistantMessage:
    content: Final = message.get("content")
    return {
        **message,
        "thinking_blocks": list(_without_signed(message.get("thinking_blocks") or ())),
        "content": list(_without_signed(content)) if isinstance(content, list) else content,
    }


def _message_without_signed_thinking(message: AllMessageValues) -> AllMessageValues:
    if message["role"] != "assistant" or not _carries_signed_thinking(message):
        return message
    return _assistant_without_signed_thinking(message)


def without_signed_thinking(messages: Sequence[AllMessageValues]) -> tuple[AllMessageValues, ...] | None:
    if not any(map(_carries_signed_thinking, messages)):
        return None
    return tuple(map(_message_without_signed_thinking, messages))


def _warn_resending(model: str, error: BaseLLMException) -> None:
    verbose_logger.warning(
        "Bedrock answered %s to a request for %s that replays signed thinking, and this ARN names no model and has "
        "no base_model, so litellm is sending it again without that thinking (trigger=%s). Set model_info.base_model "
        "to the profile's model to skip the first call.",
        error.status_code,
        model,
        _TRIGGER,
    )


def _report_recovered(logging_obj: "LiteLLMLoggingObj", error: BaseLLMException) -> None:
    logging_obj.record_recovered_provider_errors(
        (
            build_bedrock_recovered_provider_error(attempt=1, error=error, trigger=_TRIGGER),
            *(logging_obj.recovered_provider_errors or ()),
        )
    )


def _resend(
    model: str,
    error: BaseLLMException,
    resend_messages: tuple[AllMessageValues, ...],
    resend: SignedThinkingResend,
    logging_obj: "LiteLLMLoggingObj",
) -> NativeOutputAttemptResult:
    _warn_resending(model, error)
    with logging_obj.preserving_original_request_for_retry():
        response: Final = resend(resend_messages)
    if isinstance(response, Coroutine):
        return _await_resend(response, error, logging_obj)
    _report_recovered(logging_obj, error)
    return response


async def _await_resend(
    resend: Coroutine[object, object, NativeOutputResponse],
    error: BaseLLMException,
    logging_obj: "LiteLLMLoggingObj",
) -> NativeOutputResponse:
    with logging_obj.preserving_original_request_for_retry():
        response: Final = await resend
    _report_recovered(logging_obj, error)
    return response


async def _await_or_resend(
    first: Coroutine[object, object, NativeOutputResponse],
    model: str,
    resend_messages: tuple[AllMessageValues, ...],
    resend: SignedThinkingResend,
    logging_obj: "LiteLLMLoggingObj",
) -> NativeOutputResponse:
    try:
        return await first
    except BaseLLMException as error:
        if not is_bedrock_signed_reasoning_rejection(error):
            raise
        resent: Final = _resend(model, error, resend_messages, resend, logging_obj)
    return await resent if isinstance(resent, Coroutine) else resent


def call_with_signed_thinking_retry(
    model: str,
    base_model: object,
    messages: Sequence[AllMessageValues],
    logging_obj: "LiteLLMLoggingObj",
    attempt: SignedThinkingAttempt,
    resend: SignedThinkingResend,
) -> NativeOutputAttemptResult:
    deployment_base_model: Final = base_model if isinstance(base_model, str) else None
    resend_messages: Final = (
        without_signed_thinking(messages)
        if bedrock_converse_target_unidentified(model, deployment_base_model)
        else None
    )
    if resend_messages is None:
        return attempt()
    try:
        first: Final = attempt()
    except BaseLLMException as error:
        if not is_bedrock_signed_reasoning_rejection(error):
            raise
        return _resend(model, error, resend_messages, resend, logging_obj)
    if isinstance(first, Coroutine):
        return _await_or_resend(first, model, resend_messages, resend, logging_obj)
    return first
