import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NoReturn, TypeAlias

from fastapi import HTTPException
from typing_extensions import assert_never

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_system_message_for_guardrail,
)
from litellm.proxy._types import ProxyException
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail

CLIENT_SYSTEM_PROMPT_FIELD: Final = "litellm_system_prompt"
_SEPARATOR: Final = "\n\n"
_SEPARATOR_PATTERN: Final = re.compile(re.escape(_SEPARATOR))
_RouteKind: TypeAlias = Literal["chat", "responses", "completions", "interactions"]
_ROUTES: Final[Mapping[str, tuple[str, _RouteKind]]] = MappingProxyType(
    {
        "completion": ("messages", "chat"),
        "acompletion": ("messages", "chat"),
        "responses": ("input", "responses"),
        "aresponses": ("input", "responses"),
        "text_completion": ("prompt", "completions"),
        "atext_completion": ("prompt", "completions"),
        "create_interaction": ("input", "interactions"),
        "acreate_interaction": ("input", "interactions"),
    }
)
_COPY_NOT_REMOVABLE: Final = (
    "A pre_call hook changed litellm_system_prompt and also rewrote the request text, so the proxy cannot remove "
    "the copy of the client system prompt that guardrails scanned. The request was not sent."
)


@dataclass(frozen=True, slots=True)
class _MessageListFold:
    field: str
    inserted: Mapping[str, object]
    sent_item: Mapping[str, object]
    text_key: str
    length: int
    single_item: bool


@dataclass(frozen=True, slots=True)
class _TextFold:
    field: str
    sent: str


@dataclass(frozen=True, slots=True)
class _TextListFold:
    field: str
    sent: tuple[str, ...]


_FoldShape: TypeAlias = _MessageListFold | _TextFold | _TextListFold


@dataclass(frozen=True, slots=True)
class ClientSystemPromptFold:
    prompt: str
    updates: Mapping[str, object]
    shape: _FoldShape | None


@dataclass(frozen=True, slots=True)
class _Found:
    prompt: str | None
    rest: object


@dataclass(frozen=True, slots=True)
class _CopyNotRemovable:
    field: str


_NOT_FOLDED: Final = ClientSystemPromptFold(prompt="", updates=MappingProxyType({}), shape=None)
_ACTIVE_FOLD: Final[ContextVar[ClientSystemPromptFold | None]] = ContextVar(
    "active_client_system_prompt_fold", default=None
)


def _client_system_prompt(request: Mapping[str, object]) -> str | None:
    prompt: Final = request.get(CLIENT_SYSTEM_PROMPT_FIELD)
    return prompt if isinstance(prompt, str) and prompt.strip() else None


def _joined(prompt: str, text: str) -> str:
    return f"{prompt}{_SEPARATOR}{text}"


def _strings(items: Sequence[object]) -> tuple[str, ...] | None:
    texts: Final = tuple(item for item in items if isinstance(item, str))
    return texts if texts and len(texts) == len(items) else None


def _all_carry(items: Sequence[object], key: str) -> bool:
    mappings: Final = tuple(fields for fields in map(as_str_mapping, items) if fields is not None)
    return bool(items) and len(mappings) == len(items) and all(key in fields for fields in mappings)


def _message_list_fold(
    field: str, inserted: Mapping[str, object], text_key: str, items: Sequence[object]
) -> tuple[object, _FoldShape]:
    shape: Final = _MessageListFold(field, inserted, MappingProxyType(dict(inserted)), text_key, len(items) + 1, False)
    return [inserted, *items], shape


def _single_item_fold(
    field: str, inserted: Mapping[str, object], text_key: str, item: Mapping[str, object]
) -> tuple[object, _FoldShape]:
    shape: Final = _MessageListFold(field, inserted, MappingProxyType(dict(inserted)), text_key, 2, True)
    return [inserted, item], shape


def _text_fold(field: str, prompt: str, sent: object) -> tuple[object, _FoldShape] | None:
    return (_joined(prompt, sent), _TextFold(field, sent)) if isinstance(sent, str) else None


def _chat_fold(field: str, prompt: str, sent: object) -> tuple[object, _FoldShape] | None:
    items: Final = as_object_list(sent)
    return None if items is None else _message_list_fold(field, {"role": "system", "content": prompt}, "content", items)


def _responses_fold(field: str, prompt: str, sent: object) -> tuple[object, _FoldShape] | None:
    items: Final = as_object_list(sent)
    item: Final = as_str_mapping(sent)
    inserted: Final[Mapping[str, object]] = {"role": "system", "content": prompt}
    if items is not None:
        return _message_list_fold(field, inserted, "content", items)
    if item is not None:
        return _single_item_fold(field, inserted, "content", item)
    return _text_fold(field, prompt, sent)


def _completions_fold(field: str, prompt: str, sent: object) -> tuple[object, _FoldShape] | None:
    items: Final = as_object_list(sent)
    texts: Final = _strings(items) if items is not None else None
    if texts is not None:
        return [_joined(prompt, text) for text in texts], _TextListFold(field, texts)
    return _text_fold(field, prompt, sent)


def _interactions_fold(field: str, prompt: str, sent: object) -> tuple[object, _FoldShape] | None:
    items: Final = as_object_list(sent)
    item: Final = as_str_mapping(sent)
    text_part: Final[Mapping[str, object]] = {"type": "text", "text": prompt}
    if items is not None and _all_carry(items, "role"):
        return _message_list_fold(field, {"role": "user", "content": prompt}, "content", items)
    if items is not None and _all_carry(items, "type"):
        return _message_list_fold(field, text_part, "text", items)
    if item is not None and "type" in item:
        return _single_item_fold(field, text_part, "text", item)
    return _text_fold(field, prompt, sent)


def _fold_shape(field: str, kind: _RouteKind, prompt: str, sent: object) -> tuple[object, _FoldShape] | None:
    match kind:
        case "chat":
            return _chat_fold(field, prompt, sent)
        case "responses":
            return _responses_fold(field, prompt, sent)
        case "completions":
            return _completions_fold(field, prompt, sent)
        case "interactions":
            return _interactions_fold(field, prompt, sent)
        case _:
            assert_never(kind)


def folded_client_system_prompt(request: Mapping[str, object], call_type: CallTypesLiteral) -> ClientSystemPromptFold:
    route: Final = _ROUTES.get(call_type)
    prompt: Final = _client_system_prompt(request)
    if route is None or prompt is None:
        return _NOT_FOLDED
    field, kind = route
    folded: Final = _fold_shape(field, kind, prompt, request.get(field))
    if folded is None:
        return _NOT_FOLDED
    value, shape = folded
    return ClientSystemPromptFold(prompt=prompt, updates=MappingProxyType({field: value}), shape=shape)


@contextmanager
def client_system_prompt_folded_for(fold: ClientSystemPromptFold) -> Generator[None, None, None]:
    token: Final = _ACTIVE_FOLD.set(fold)
    try:
        yield
    finally:
        _ACTIVE_FOLD.reset(token)


def _inserted_text(item: object, fold: _MessageListFold) -> str | None:
    fields: Final = as_str_mapping(item)
    if fields is None:
        return None
    kind_matches: Final = all(fields.get(key) == value for key, value in fold.sent_item.items() if key != fold.text_key)
    text: Final = fields.get(fold.text_key)
    return text if kind_matches and isinstance(text, str) else None


def _rest_of_messages(rest: Sequence[object], fold: _MessageListFold) -> object:
    item: Final = as_str_mapping(rest[0]) if fold.single_item and len(rest) == 1 else None
    return list(rest) if item is None else item


def _without(items: Sequence[object], position: int) -> tuple[object, ...]:
    return (*items[:position], *items[position + 1 :])


def _found_by_position(items: Sequence[object], fold: _MessageListFold) -> _Found | None:
    if len(items) != fold.length or _inserted_text(items[0], fold) is None:
        return None
    if fold.single_item and as_str_mapping(items[-1]) is None:
        return None
    return _Found(_inserted_text(items[0], fold), _rest_of_messages(items[1:], fold))


def _found_in_messages(request: Mapping[str, object], fold: _MessageListFold) -> _Found | None:
    items: Final = as_object_list(request.get(fold.field))
    if items is None:
        return None
    by_identity: Final = next((index for index, item in enumerate(items) if item is fold.inserted), None)
    position: Final = (
        by_identity
        if by_identity is not None
        else next((index for index, item in enumerate(items) if item == fold.sent_item), None)
    )
    if position is None:
        return _found_by_position(items, fold)
    text: Final = as_str_mapping(items[position])
    guarded: Final = text.get(fold.text_key) if text is not None else None
    return _Found(guarded if isinstance(guarded, str) else None, _rest_of_messages(_without(items, position), fold))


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
    keeps_shape: Final = rest.count(_SEPARATOR) == sent.count(_SEPARATOR)
    return (guarded[:boundary], rest) if keeps_shape or (sent and rest.startswith(sent)) else None


def _found_in_text(request: Mapping[str, object], prompt: str, fold: _TextFold) -> _Found | None:
    split: Final = _split(request.get(fold.field), prompt, fold.sent)
    return None if split is None else _Found(split[0], split[1])


def _found_in_text_list(request: Mapping[str, object], prompt: str, fold: _TextListFold) -> _Found | None:
    items: Final = as_object_list(request.get(fold.field))
    if items is None or len(items) != len(fold.sent):
        return None
    splits: Final = tuple(_split(item, prompt, sent) for item, sent in zip(items, fold.sent, strict=True))
    complete: Final = tuple(split for split in splits if split is not None)
    prompts: Final = frozenset(guarded for guarded, _ in complete)
    if len(complete) != len(splits) or len(prompts) != 1:
        return None
    return _Found(next(iter(prompts)), [text for _, text in complete])


def _found(request: Mapping[str, object], prompt: str, shape: _FoldShape) -> _Found | None:
    match shape:
        case _MessageListFold():
            return _found_in_messages(request, shape)
        case _TextFold():
            return _found_in_text(request, prompt, shape)
        case _TextListFold():
            return _found_in_text_list(request, prompt, shape)
        case _:
            assert_never(shape)


def _keeps_client_prompt(request: Mapping[str, object], fold: ClientSystemPromptFold) -> bool:
    return CLIENT_SYSTEM_PROMPT_FIELD in request and request[CLIENT_SYSTEM_PROMPT_FIELD] == fold.prompt


def _folding_is_active() -> bool:
    fold: Final = _ACTIVE_FOLD.get()
    return fold is not None and fold.shape is not None


def _unfold(request: Mapping[str, object], fold: ClientSystemPromptFold) -> Mapping[str, object] | _CopyNotRemovable:
    if fold.shape is None:
        return MappingProxyType({})
    found: Final = _found(request, fold.prompt, fold.shape)
    if not _keeps_client_prompt(request, fold):
        return (
            _CopyNotRemovable(fold.shape.field) if found is None else MappingProxyType({fold.shape.field: found.rest})
        )
    if found is None or found.prompt is None:
        return MappingProxyType({CLIENT_SYSTEM_PROMPT_FIELD: ""})
    return MappingProxyType({fold.shape.field: found.rest, CLIENT_SYSTEM_PROMPT_FIELD: found.prompt})


def _raise_public(failure: _CopyNotRemovable) -> NoReturn:
    match failure:
        case _CopyNotRemovable(field=field):
            raise ProxyException(message=_COPY_NOT_REMOVABLE, type="internal_server_error", param=field, code=500)
        case _:
            assert_never(failure)


def unfolded_client_system_prompt(request: Mapping[str, object], fold: ClientSystemPromptFold) -> Mapping[str, object]:
    outcome: Final = _unfold(request, fold)
    if isinstance(outcome, _CopyNotRemovable):
        _raise_public(outcome)
    return outcome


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


def _logging_obj(request: Mapping[str, object]) -> LiteLLMLoggingObj | None:
    logging_obj: Final = request.get("litellm_logging_obj")
    return logging_obj if isinstance(logging_obj, LiteLLMLoggingObj) else None


async def scanned_client_system_prompt(
    guardrail: "CustomGuardrail",
    request_data: dict[str, object],  # mutable-ok: guardrails annotate the hook's request dict in place
    call_type: CallTypesLiteral,
) -> Mapping[str, object]:
    if call_type not in _ROUTES:
        return MappingProxyType({})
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
    if _folding_is_active():
        return MappingProxyType({})
    guarded: Final = await guardrail.apply_guardrail(  # pyright: ignore[reportUnknownMemberType]  # apply_guardrail's request_data parameter is an untyped dict
        inputs=GenericGuardrailAPIInputs(texts=[prompt]),
        request_data=request_data,
        input_type="request",
        logging_obj=_logging_obj(request_data),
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
