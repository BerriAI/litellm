import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeVar

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import allowed_openai_param_names
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    content_parts,
    messages_have_anthropic_pdf_document,
    messages_have_pdf_file_part,
    messages_have_user_turn,
    messages_without_anthropic_pdf_documents,
    messages_without_pdf_file_parts,
)
from litellm.litellm_core_utils.tool_fields import drop_policy
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.llms.perplexity.responses.transformation import perplexity_agent_api_tool_params
from litellm.main import pdf_input_unreadable, pdf_only_request_error
from litellm.responses.bridge_check import responses_api_bridge_check
from litellm.responses.litellm_completion_transformation.count_request import COUNTED_CHAT_PARAMS
from litellm.types.llms.anthropic import AnthropicThinkingParam
from litellm.types.utils import TokenCountMessagesFormat
from litellm.utils import supported_chat_params, tools_go_into_prompt

TOOL_PARAMS: Final = frozenset({"tools", "tool_choice", "parallel_tool_calls"})
CHAT_ROUTE_PARAMS: Final = TOOL_PARAMS | frozenset(COUNTED_CHAT_PARAMS)
_Message = TypeVar("_Message", bound=Mapping[str, object])
_THINKING: Final = TypeAdapter(AnthropicThinkingParam)


@dataclass(frozen=True, slots=True)
class DroppingCompletionTarget:
    model: str
    custom_llm_provider: str
    model_info: Mapping[str, object] | None
    base_model: str | None
    litellm_params: Mapping[str, object]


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


def _is_anthropic_tool_result(part: object) -> bool:
    match part:
        case {"type": "tool_result"}:
            return True
        case _:
            return False


def _is_anthropic_user_turn(message: Mapping[str, object]) -> bool:
    return message.get("role") == "user" and (
        not isinstance(message.get("content"), list)
        or not all(_is_anthropic_tool_result(part) for part in content_parts(message))
    )


def _has_user_turn(messages: Sequence[Mapping[str, object]], messages_format: TokenCountMessagesFormat) -> bool:
    match messages_format:
        case "anthropic":
            return any(_is_anthropic_user_turn(message) for message in messages)
        case "openai":
            return messages_have_user_turn(messages)


async def pdf_free_messages(
    messages: Sequence[_Message],
    messages_format: TokenCountMessagesFormat,
    target: DroppingCompletionTarget | None,
    continues_conversation: bool,
) -> tuple[_Message, ...] | PdfOnlyRequest | None:
    if target is None or not _has_pdf(messages, messages_format):
        return None
    if not await asyncio.to_thread(
        pdf_input_unreadable,
        target.model,
        target.custom_llm_provider,
        target.model_info,
        target.base_model,
        drop_params=True,
    ):
        return None
    kept: Final = _without_pdfs(messages, messages_format)
    if not continues_conversation and not _has_user_turn(kept, messages_format):
        return PdfOnlyRequest(message=pdf_only_request_error(target.model, target.custom_llm_provider))
    return kept


def _responses_reasoning_effort(responses_request: Mapping[str, object] | None) -> Mapping[str, object]:
    match None if responses_request is None else responses_request.get("reasoning"):
        case {"effort": str() as effort}:
            return {"reasoning_effort": effort}
        case str() as effort if effort:
            return {"reasoning_effort": effort}
        case _:
            return {}


def _anthropic_thinking_params(thinking: object, model: str) -> Mapping[str, object]:
    try:
        return LiteLLMAnthropicMessagesAdapter.translate_thinking_for_model(_THINKING.validate_python(thinking), model)
    except ValidationError:
        return {}


def inference_chat_params(
    request_params: Mapping[str, object],
    messages_format: TokenCountMessagesFormat,
    count_options: Mapping[str, object],
    responses_request: Mapping[str, object] | None,
    target: DroppingCompletionTarget | None,
) -> Mapping[str, object]:
    if target is None:
        return request_params
    match messages_format:
        case "anthropic":
            return {**request_params, **_anthropic_thinking_params(count_options.get("thinking"), target.model)}
        case "openai":
            return {**request_params, **_responses_reasoning_effort(responses_request)}


def _api_base(litellm_params: Mapping[str, object]) -> str | None:
    match litellm_params.get("api_base"):
        case str() as api_base:
            return api_base
        case _:
            return None


def _responses_bridge_tool_params(target: DroppingCompletionTarget) -> tuple[str, ...]:
    agent_api_tool_params: Final = perplexity_agent_api_tool_params(target.model, target.custom_llm_provider)
    if not agent_api_tool_params:
        return ()
    bridged_model_info, _ = responses_api_bridge_check(
        model=target.model,
        custom_llm_provider=target.custom_llm_provider,
        api_base=_api_base(target.litellm_params),
        deployment_model_info=target.model_info,
        model_is_provider_local=True,
    )
    return agent_api_tool_params if bridged_model_info.get("mode") == "responses" else ()


def dropped_tool_params(
    target: DroppingCompletionTarget | None, sent_params: Mapping[str, object], configured_drops: frozenset[str]
) -> frozenset[str]:
    configured: Final = TOOL_PARAMS & configured_drops
    if target is None or not any(sent_params.get(name) is not None for name in TOOL_PARAMS):
        return configured
    prompt_tools: Final[frozenset[str]] = (
        frozenset({"tools"}) if tools_go_into_prompt(target.custom_llm_provider) else frozenset()
    )
    return configured | (
        TOOL_PARAMS
        - prompt_tools
        - supported_chat_params(
            target.model,
            target.custom_llm_provider,
            target.base_model,
            {**target.litellm_params, **sent_params},
            (
                *allowed_openai_param_names(target.litellm_params.get("allowed_openai_params")),
                *_responses_bridge_tool_params(target),
            ),
            tuple(drop_policy(target.litellm_params).additional_drop_params),
            target.model_info,
            _api_base(target.litellm_params),
        )
    )
