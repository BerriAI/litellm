from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
)
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

CLIENT_SYSTEM_PROMPT_FIELD: Final = "litellm_system_prompt"
_CHAT_CALL_TYPES: Final = frozenset({"completion", "acompletion"})


def _client_system_prompt(request: Mapping[str, object]) -> str | None:
    prompt: Final = request.get(CLIENT_SYSTEM_PROMPT_FIELD)
    return prompt if isinstance(prompt, str) and prompt.strip() else None


def folded_client_system_prompt(request: Mapping[str, object], call_type: CallTypesLiteral) -> Mapping[str, object]:
    prompt: Final = _client_system_prompt(request)
    messages: Final = as_object_list(request.get("messages"))
    if call_type not in _CHAT_CALL_TYPES or prompt is None or messages is None:
        return MappingProxyType({})
    return MappingProxyType(
        {"messages": [{"role": "system", "content": prompt}, *messages], CLIENT_SYSTEM_PROMPT_FIELD: ""}
    )


def unfolded_client_system_prompt(request: Mapping[str, object], fold: Mapping[str, object]) -> Mapping[str, object]:
    folded_messages: Final = as_object_list(fold.get("messages"))
    messages: Final = as_object_list(request.get("messages"))
    if folded_messages is None or messages is None or len(messages) != len(folded_messages):
        return MappingProxyType({})
    match messages[0]:
        case {"role": "system", "content": str() as prompt}:
            return MappingProxyType({"messages": list(messages[1:]), CLIENT_SYSTEM_PROMPT_FIELD: prompt})
        case _:
            return MappingProxyType({})


def _holds(request: Mapping[str, object], key: str, value: object) -> bool:
    return key in request and request[key] is value


@dataclass(frozen=True, slots=True)
class ViewChanges:
    updates: Mapping[str, object]
    removed: frozenset[str]


def changes_made_to_view(
    view: Mapping[str, object], view_at_start: Mapping[str, object], fold: Mapping[str, object]
) -> ViewChanges:
    return ViewChanges(
        updates=MappingProxyType(
            {key: value for key, value in view.items() if key not in fold and not _holds(view_at_start, key, value)}
        ),
        removed=frozenset(key for key in view_at_start if key not in view and key not in fold),
    )


async def scanned_client_system_prompt(
    guardrail: "CustomGuardrail",
    request_data: dict[str, object],  # mutable-ok: guardrails annotate the hook's request dict in place
    logging_obj: "LiteLLMLoggingObj | None",
) -> Mapping[str, object]:
    sent: Final = request_data.get(CLIENT_SYSTEM_PROMPT_FIELD)
    if sent is not None and not isinstance(sent, str):
        raise HTTPException(status_code=400, detail=f"{CLIENT_SYSTEM_PROMPT_FIELD} must be a string")
    prompt: Final = _client_system_prompt(request_data)
    if (
        prompt is None
        or effective_skip_system_message_for_guardrail(guardrail)
        or effective_scan_only_tool_results_for_guardrail(guardrail)
    ):
        return MappingProxyType({})
    guarded: Final = await guardrail.apply_guardrail(  # pyright: ignore[reportUnknownMemberType]  # apply_guardrail's request_data parameter is an untyped dict
        inputs=GenericGuardrailAPIInputs(texts=[prompt]),
        request_data=request_data,
        input_type="request",
        logging_obj=logging_obj,
    )
    match guarded.get("texts"):
        case None:
            return MappingProxyType({})
        case [str() as text]:
            return MappingProxyType({} if text == prompt else {CLIENT_SYSTEM_PROMPT_FIELD: text})
        case _:
            raise HTTPException(
                status_code=400,
                detail={"error": "Content blocked: the guardrail did not return exactly one system prompt text"},
            )
