import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias

from fastapi import HTTPException
from typing_extensions import assert_never

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
)
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

CLIENT_SYSTEM_PROMPT_FIELD: Final = "litellm_system_prompt"
_SEPARATOR: Final = "\n\n"
_SEPARATOR_PATTERN: Final = re.compile(re.escape(_SEPARATOR))
_ROUTE_TEXT_FIELDS: Final = MappingProxyType(
    {
        "completion": "messages",
        "acompletion": "messages",
        "responses": "input",
        "aresponses": "input",
        "text_completion": "prompt",
        "atext_completion": "prompt",
    }
)


@dataclass(frozen=True, slots=True)
class _MessageListFold:
    field: str
    length: int


@dataclass(frozen=True, slots=True)
class _TextFold:
    field: str
    prompt: str
    sent: str


@dataclass(frozen=True, slots=True)
class _TextListFold:
    field: str
    prompt: str
    sent: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _InputItemFold:
    field: str


_FoldShape: TypeAlias = _MessageListFold | _TextFold | _TextListFold | _InputItemFold


@dataclass(frozen=True, slots=True)
class ClientSystemPromptFold:
    updates: Mapping[str, object]
    shape: _FoldShape | None


_NOT_FOLDED: Final = ClientSystemPromptFold(updates=MappingProxyType({}), shape=None)


def _client_system_prompt(request: Mapping[str, object]) -> str | None:
    prompt: Final = request.get(CLIENT_SYSTEM_PROMPT_FIELD)
    return prompt if isinstance(prompt, str) and prompt.strip() else None


def _joined(prompt: str, text: str) -> str:
    return f"{prompt}{_SEPARATOR}{text}"


def _strings(items: Sequence[object]) -> tuple[str, ...] | None:
    texts: Final = tuple(item for item in items if isinstance(item, str))
    return texts if texts and len(texts) == len(items) else None


def _fold_shape(field: str, prompt: str, sent: object) -> tuple[object, _FoldShape] | None:
    items: Final = as_object_list(sent)
    texts: Final = _strings(items) if items is not None and field == "prompt" else None
    if isinstance(sent, str) and field != "messages":
        return _joined(prompt, sent), _TextFold(field, prompt, sent)
    if texts is not None:
        return [_joined(prompt, text) for text in texts], _TextListFold(field, prompt, texts)
    if items is not None and field != "prompt":
        return [{"role": "system", "content": prompt}, *items], _MessageListFold(field, len(items) + 1)
    item: Final = as_str_mapping(sent) if field == "input" else None
    if item is not None:
        return [{"role": "system", "content": prompt}, item], _InputItemFold(field)
    return None


def folded_client_system_prompt(request: Mapping[str, object], call_type: CallTypesLiteral) -> ClientSystemPromptFold:
    field: Final = _ROUTE_TEXT_FIELDS.get(call_type)
    prompt: Final = _client_system_prompt(request)
    if field is None or prompt is None:
        return _NOT_FOLDED
    folded: Final = _fold_shape(field, prompt, request.get(field))
    if folded is None:
        return _NOT_FOLDED
    value, shape = folded
    return ClientSystemPromptFold(updates=MappingProxyType({field: value, CLIENT_SYSTEM_PROMPT_FIELD: ""}), shape=shape)


def _trailing_newlines(text: str) -> int:
    return len(text) - len(text.rstrip("\n"))


def _split(guarded: object, prompt: str, sent: str) -> tuple[str, str] | None:
    if not isinstance(guarded, str):
        return None
    starts: Final = (match.start() for match in _SEPARATOR_PATTERN.finditer(guarded))
    start: Final = next(islice(starts, prompt.count(_SEPARATOR), None), None)
    if start is None:
        return None
    boundary: Final = start + _trailing_newlines(prompt) % 2
    if guarded[boundary : boundary + len(_SEPARATOR)] != _SEPARATOR:
        return None
    rest: Final = guarded[boundary + len(_SEPARATOR) :]
    return (guarded[:boundary], rest) if rest.count(_SEPARATOR) == sent.count(_SEPARATOR) else None


def _unfolded_message_list(request: Mapping[str, object], fold: _MessageListFold) -> Mapping[str, object]:
    items: Final = as_object_list(request.get(fold.field))
    if items is None or len(items) != fold.length:
        return MappingProxyType({})
    match items[0]:
        case {"role": "system", "content": str() as prompt}:
            return MappingProxyType({fold.field: list(items[1:]), CLIENT_SYSTEM_PROMPT_FIELD: prompt})
        case _:
            return MappingProxyType({})


def _unfolded_input_item(request: Mapping[str, object], fold: _InputItemFold) -> Mapping[str, object]:
    items: Final = as_object_list(request.get(fold.field))
    item: Final = as_str_mapping(items[1]) if items is not None and len(items) == 2 else None
    match items:
        case [{"role": "system", "content": str() as prompt}, _] if item is not None:
            return MappingProxyType({fold.field: item, CLIENT_SYSTEM_PROMPT_FIELD: prompt})
        case _:
            return MappingProxyType({})


def _unfolded_text(request: Mapping[str, object], fold: _TextFold) -> Mapping[str, object]:
    split: Final = _split(request.get(fold.field), fold.prompt, fold.sent)
    if split is None:
        return MappingProxyType({})
    prompt, text = split
    return MappingProxyType({fold.field: text, CLIENT_SYSTEM_PROMPT_FIELD: prompt})


def _unfolded_text_list(request: Mapping[str, object], fold: _TextListFold) -> Mapping[str, object]:
    items: Final = as_object_list(request.get(fold.field))
    if items is None or len(items) != len(fold.sent):
        return MappingProxyType({})
    splits: Final = tuple(_split(item, fold.prompt, sent) for item, sent in zip(items, fold.sent, strict=True))
    complete: Final = tuple(split for split in splits if split is not None)
    prompts: Final = frozenset(prompt for prompt, _ in complete)
    if len(complete) != len(splits) or len(prompts) != 1:
        return MappingProxyType({})
    return MappingProxyType(
        {fold.field: [text for _, text in complete], CLIENT_SYSTEM_PROMPT_FIELD: next(iter(prompts))}
    )


def unfolded_client_system_prompt(request: Mapping[str, object], fold: ClientSystemPromptFold) -> Mapping[str, object]:
    match fold.shape:
        case None:
            return MappingProxyType({})
        case _MessageListFold():
            return _unfolded_message_list(request, fold.shape)
        case _TextFold():
            return _unfolded_text(request, fold.shape)
        case _TextListFold():
            return _unfolded_text_list(request, fold.shape)
        case _InputItemFold():
            return _unfolded_input_item(request, fold.shape)
        case _:
            assert_never(fold.shape)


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
