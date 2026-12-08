from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeVar

from litellm.litellm_core_utils.prompt_templates.common_utils import (
    messages_have_anthropic_pdf_document,
    messages_have_pdf_file_part,
    messages_without_anthropic_pdf_documents,
    messages_without_pdf_file_parts,
)
from litellm.main import pdf_input_unreadable, pdf_only_request_error
from litellm.types.utils import TokenCountMessagesFormat
from litellm.utils import supported_chat_params

TOOL_PARAMS: Final = frozenset({"tools", "tool_choice", "parallel_tool_calls"})
_Message = TypeVar("_Message", bound=Mapping[str, object])


@dataclass(frozen=True, slots=True)
class DroppingCompletionTarget:
    model: str
    custom_llm_provider: str
    model_info: Mapping[str, object] | None
    base_model: str | None
    allowed_openai_params: object


@dataclass(frozen=True, slots=True)
class PdfOnlyRequest:
    message: str


def _has_pdf(messages: Sequence[Mapping[str, object]], messages_format: TokenCountMessagesFormat) -> bool:
    match messages_format:
        case "anthropic":
            return messages_have_anthropic_pdf_document(messages)
        case "openai":
            return messages_have_pdf_file_part(messages)


def _without_pdfs(messages: Sequence[_Message], messages_format: TokenCountMessagesFormat) -> tuple[_Message, ...]:
    match messages_format:
        case "anthropic":
            return messages_without_anthropic_pdf_documents(messages)
        case "openai":
            return messages_without_pdf_file_parts(messages)


def pdf_free_messages(
    messages: Sequence[_Message], messages_format: TokenCountMessagesFormat, target: DroppingCompletionTarget | None
) -> tuple[_Message, ...] | PdfOnlyRequest | None:
    if (
        target is None
        or not _has_pdf(messages, messages_format)
        or not pdf_input_unreadable(
            target.model, target.custom_llm_provider, target.model_info, target.base_model, drop_params=True
        )
    ):
        return None
    kept: Final = _without_pdfs(messages, messages_format)
    if not any(message.get("role") == "user" for message in kept):
        return PdfOnlyRequest(message=pdf_only_request_error(target.model, target.custom_llm_provider))
    return kept


def dropped_tool_params(target: DroppingCompletionTarget | None, sent_params: Mapping[str, object]) -> frozenset[str]:
    if target is None or not any(sent_params.get(name) is not None for name in TOOL_PARAMS):
        return frozenset()
    return TOOL_PARAMS - supported_chat_params(
        target.model, target.custom_llm_provider, target.base_model, sent_params, target.allowed_openai_params
    )
