"""An Anthropic Messages turn whose model answered in chat completion or Responses shape.

Headroom reads a turn's answers, and writes its re-drives, in the shape the caller's request had. When LiteLLM serves
``/v1/messages`` from a non-Anthropic model, the agentic loop runs on the translated call, so the answer is translated
to Messages shape for Headroom and the re-drive back to the shape the model is called in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import takewhile
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.tool_fields import truncate_tool_name
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.llms.anthropic.messages.responses_adapters.transformation import LiteLLMAnthropicToResponsesAPIAdapter
from litellm.proxy.guardrails.guardrail_hooks.headroom.gateway_turn import RedriveRequest
from litellm.types.llms.anthropic import AnthropicMessagesRequest
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import ModelResponse

_SYSTEM_ROLES: Final = frozenset(("system", "developer"))
_MESSAGES_ROLES: Final = frozenset(("system", "user", "assistant"))


def _tool_name_mapping(tools: Sequence[Mapping[str, object]]) -> Mapping[str, str]:
    """The truncated names a chat model saw, mapped back to the tool names the Messages request sent."""
    names: Final = (tool.get("name") for tool in tools)
    return {
        truncate_tool_name(name): name for name in names if isinstance(name, str) and truncate_tool_name(name) != name
    }


def messages_answer(response: object, tools: Sequence[Mapping[str, object]]) -> Mapping[str, object] | None:
    """The answer in Messages shape, or None when it already is."""
    match response:
        case ModelResponse():
            return dict(
                LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
                    response, tool_name_mapping=dict(_tool_name_mapping(tools))
                )
            )
        case ResponsesAPIResponse():
            return dict(LiteLLMAnthropicToResponsesAPIAdapter().translate_response(response))
        case _:
            return None


def _rows(listed: object) -> tuple[Mapping[str, object], ...]:
    return tuple(row for row in map(as_str_mapping, as_object_list(listed) or ()) if row)


def _leading_system_rows(rows: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    return tuple(takewhile(lambda row: row.get("role") in _SYSTEM_ROLES, rows))


def _in_answer_shape(
    redrive: AnthropicMessagesRequest, response: object, custom_llm_provider: str
) -> tuple[Mapping[str, object], str] | None:
    match response:
        case ModelResponse():
            chat: Final = as_str_mapping(
                LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
                    redrive, custom_llm_provider=custom_llm_provider
                )[0]
            )
            return chat or {}, "messages"
        case ResponsesAPIResponse():
            return LiteLLMAnthropicToResponsesAPIAdapter().translate_request(redrive), "input"
        case _:
            return None


def redrive_in_answer_shape(
    request: RedriveRequest,
    sent_tools: Sequence[Mapping[str, object]],
    response: object,
    sent_rows: object,
    model: str,
    custom_llm_provider: str,
) -> RedriveRequest:
    """Headroom's Messages re-drive in the shape of the call ``response`` answered, whose rows were ``sent_rows``.

    The caller's system prompt is not among Headroom's rows but leads ``sent_rows``, so it is put back. Tools that did
    not change stay as the call had them. Raises ValueError for rows the translation would drop.
    """
    if any(row.get("role") not in _MESSAGES_ROLES for row in request.messages):
        raise ValueError("a Messages re-drive holds only system, user and assistant rows")
    redrive: Final = AnthropicMessagesRequest(
        model=model,
        messages=[dict(row) for row in request.messages],
        tools=[dict(tool) for tool in request.tools or ()],
    )
    shaped: Final = _in_answer_shape(redrive, response, custom_llm_provider)
    if shaped is None:
        return request
    translated, row_key = shaped
    rows: Final = _rows(translated.get(row_key))
    own_system: Final = _leading_system_rows(rows)
    if len(own_system) == len(rows):
        raise ValueError("the re-drive has no message left once translated")
    sent_system: Final = _leading_system_rows(_rows(sent_rows))
    tools_changed: Final = request.tools is not None and request.tools != tuple(sent_tools)
    return replace(
        request,
        messages=(*sent_system[: len(sent_system) - len(own_system)], *rows),
        tools=_rows(translated.get("tools")) if tools_changed else None,
    )
