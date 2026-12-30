from collections.abc import Callable, Mapping, Sequence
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


def _system_message(prompt: str) -> object:
    return {"role": "system", "content": prompt}


def _system_message_text(item: object) -> str | None:
    match item:
        case {"role": "system", "content": str() as prompt}:
            return prompt
        case _:
            return None


def _text(item: object) -> object:
    return item


def _plain_text(item: object) -> str | None:
    return item if isinstance(item, str) else None


def _any_items(items: Sequence[object]) -> bool:
    return True


def _string_items(items: Sequence[object]) -> bool:
    return all(isinstance(item, str) for item in items)


@dataclass(frozen=True, slots=True)
class _FoldTarget:
    field: str
    folds: Callable[[Sequence[object]], bool]
    folded: Callable[[str], object]
    unfolded: Callable[[object], str | None]


_MESSAGES: Final = _FoldTarget("messages", _any_items, _system_message, _system_message_text)
_INPUT: Final = _FoldTarget("input", _any_items, _system_message, _system_message_text)
_PROMPT: Final = _FoldTarget("prompt", _string_items, _text, _plain_text)
_FOLD_TARGETS: Final = MappingProxyType(
    {
        "completion": _MESSAGES,
        "acompletion": _MESSAGES,
        "responses": _INPUT,
        "aresponses": _INPUT,
        "text_completion": _PROMPT,
        "atext_completion": _PROMPT,
    }
)
_FOLD_TARGETS_BY_FIELD: Final = MappingProxyType({target.field: target for target in _FOLD_TARGETS.values()})


def _client_system_prompt(request: Mapping[str, object]) -> str | None:
    prompt: Final = request.get(CLIENT_SYSTEM_PROMPT_FIELD)
    return prompt if isinstance(prompt, str) and prompt.strip() else None


def folded_client_system_prompt(request: Mapping[str, object], call_type: CallTypesLiteral) -> Mapping[str, object]:
    target: Final = _FOLD_TARGETS.get(call_type)
    prompt: Final = _client_system_prompt(request)
    if target is None or prompt is None:
        return MappingProxyType({})
    items: Final = as_object_list(request.get(target.field))
    if items is None or not target.folds(items):
        return MappingProxyType({})
    return MappingProxyType({target.field: [target.folded(prompt), *items], CLIENT_SYSTEM_PROMPT_FIELD: ""})


def unfolded_client_system_prompt(request: Mapping[str, object], fold: Mapping[str, object]) -> Mapping[str, object]:
    target: Final = next((_FOLD_TARGETS_BY_FIELD[key] for key in fold if key in _FOLD_TARGETS_BY_FIELD), None)
    if target is None:
        return MappingProxyType({})
    folded_items: Final = as_object_list(fold.get(target.field))
    items: Final = as_object_list(request.get(target.field))
    if folded_items is None or items is None or len(items) != len(folded_items):
        return MappingProxyType({})
    prompt: Final = target.unfolded(items[0])
    if prompt is None:
        return MappingProxyType({})
    return MappingProxyType({target.field: list(items[1:]), CLIENT_SYSTEM_PROMPT_FIELD: prompt})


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
