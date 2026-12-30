from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.litellm_core_utils.prompt_templates.common_utils import add_system_prompt_to_messages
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
    messages: Final = request.get("messages")
    if call_type not in _CHAT_CALL_TYPES or prompt is None or not isinstance(messages, list):
        return MappingProxyType({})
    return MappingProxyType(
        {
            "messages": add_system_prompt_to_messages(
                messages,  # pyright: ignore[reportUnknownArgumentType]  # request messages arrive untyped and stay as sent
                prompt,
                merge_with_first_system=True,
            ),
            CLIENT_SYSTEM_PROMPT_FIELD: "",
        }
    )


async def scanned_client_system_prompt(
    guardrail: "CustomGuardrail",
    request_data: dict[str, object],  # mutable-ok: guardrails annotate the hook's request dict in place
    logging_obj: "LiteLLMLoggingObj | None",
) -> Mapping[str, object]:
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
