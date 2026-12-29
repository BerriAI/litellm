import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.constants import CALLER_FIELDS_KWARG, OPENAI_CHAT_COMPLETION_PARAMS, PROXY_CALLER_FIELDS_KEY
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values
from litellm.litellm_core_utils.get_litellm_params import SUPPLEMENTAL_KWARGS_KEYS
from litellm.litellm_core_utils.routing_common_utils import ROUTER_ONLY_CALL_KWARGS
from litellm.litellm_core_utils.tool_fields import drop_policy
from litellm.router_attempt import ROUTING_KEYS
from litellm.types.decisions import (
    MAX_DECISION_QUESTIONS,
    OpenAIDecisionQuestion,
    OpenAIDecisionRequest,
    OpenAIDecisionRequestBody,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import DynamicPromptManagementParamLiteral, is_litellm_owned_kwarg

_LITELLM_ONLY_FIELDS: Final = frozenset(
    (
        *GenericLiteLLMParams.model_fields,
        *ROUTING_KEYS,
        *ROUTER_ONLY_CALL_KWARGS,
        *SUPPLEMENTAL_KWARGS_KEYS,
        *DynamicPromptManagementParamLiteral.list_all_params(),
        "additional_drop_params",
        "base_url",
        "callbacks",
        "default_headers",
        "deployment_id",
        "disable_global_guardrails",
        "extra_body",
        "extra_headers",
        "extra_query",
        "failure_callback",
        "guardrail_config",
        "guardrail_to_apply",
        "include_guardrail_response",
        "litellm_params",
        "mock_tool_calls",
        "model_id",
        "original_function",
        "original_generic_function",
        "policies",
        "policy_version",
        "priority",
        "router_settings_override",
        "success_callback",
        "user",
        "user_config",
    )
)
_FIELDS_EXTRA_BODY_CANNOT_SET: Final = frozenset(("model", "input", "questions", "extra_query"))
FIELDS_OPENAI_DECISIONS_CANNOT_TAKE: Final = ("images", "assets", "state", "stream", "tools")
_MODELED_FIELDS: Final = frozenset((*OpenAIDecisionRequest.model_fields, *FIELDS_OPENAI_DECISIONS_CANNOT_TAKE))
_FIELDS_ONLY_A_CALLERS_EXTRA_BODY_CAN_SET: Final = frozenset(("stream", "tools"))
_CHAT_FIELDS_DECISIONS_CANNOT_TAKE: Final = frozenset(OPENAI_CHAT_COMPLETION_PARAMS).difference(
    OpenAIDecisionRequestBody.model_fields
)
_TEXT_PART_FIELDS: Final = frozenset(("type", "text"))

_RECORDED_NAMES_ADAPTER: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])
_OBJECT_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_JSON_ADAPTER: Final[TypeAdapter[object]] = TypeAdapter(object)
_EXTRA_BODY_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(
    Mapping[str, object] | None, config=ConfigDict(title="extra_body")
)
_TRANSLATABLE_QUESTIONS_ADAPTER: Final[TypeAdapter[tuple[OpenAIDecisionQuestion, ...]]] = TypeAdapter(
    Annotated[tuple[OpenAIDecisionQuestion, ...], Field(min_length=1, max_length=MAX_DECISION_QUESTIONS)]
)


@dataclass(frozen=True, slots=True)
class UnsupportedParams:
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NothingLeftAfterDrop:
    names: tuple[str, ...]
    missing: Literal["input to decide on", "questions to answer", "question instructions"]


@dataclass(frozen=True, slots=True)
class TranslatedQuestions:
    questions: object


@dataclass(frozen=True, slots=True)
class UnmodeledFields:
    top_level: tuple[str, ...]
    in_extra_body: tuple[str, ...]


def _recorded_names(value: object) -> frozenset[str]:
    try:
        return frozenset(_RECORDED_NAMES_ADAPTER.validate_python(value, strict=True))
    except ValidationError:
        return frozenset()


def _own_field_names(kwargs: Mapping[str, object]) -> frozenset[str]:
    if CALLER_FIELDS_KWARG in kwargs:
        return _recorded_names(kwargs[CALLER_FIELDS_KWARG])
    credential_name: Final = kwargs.get("litellm_credential_name")
    credential: Final = (
        CredentialAccessor.find_credential(credential_name) if isinstance(credential_name, str) else None
    )
    credential_values: Final = None if credential is None else as_str_mapping(credential.credential_values)
    return frozenset(kwargs).difference(credential_values or ())


def _is_litellm_only(name: str) -> bool:
    return name in _LITELLM_ONLY_FIELDS or name.startswith(("_", "user_api_key")) or is_litellm_owned_kwarg(name)


def _sent_field_names(kwargs: Mapping[str, object]) -> frozenset[str]:
    own: Final = _own_field_names(kwargs)
    proxy_request: Final = as_str_mapping(kwargs.get("proxy_server_request")) or MappingProxyType({})
    return (
        own & _recorded_names(proxy_request.get(PROXY_CALLER_FIELDS_KEY)) if "proxy_server_request" in kwargs else own
    )


def _forwarded_names(sent: frozenset[str]) -> frozenset[str]:
    return frozenset(name for name in sent if not _is_litellm_only(name))


def unmodeled_fields(request: Mapping[str, object]) -> UnmodeledFields | None:
    proxy_request: Final = as_str_mapping(request.get("proxy_server_request")) or MappingProxyType({})
    if PROXY_CALLER_FIELDS_KEY not in proxy_request:
        return None
    sent: Final = _sent_field_names(request)
    forwarded: Final = _forwarded_names(sent) - _MODELED_FIELDS
    extra_body: Final = (as_str_mapping(request.get("extra_body")) if "extra_body" in sent else None) or {}
    return UnmodeledFields(
        top_level=tuple(name for name in request if name in forwarded),
        in_extra_body=tuple(name for name in extra_body if name not in _MODELED_FIELDS | _FIELDS_EXTRA_BODY_CANNOT_SET),
    )


def _json_default(value: object) -> object:
    if isinstance(value, BaseModel):
        model_fields: Final = _OBJECT_ADAPTER.validate_python(dict(value))
        return {name: field for name, field in model_fields.items() if field is not None}
    if isinstance(value, Mapping):
        return dict(_OBJECT_ADAPTER.validate_python(value))
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def json_value(value: object) -> object:
    return _JSON_ADAPTER.validate_json(json.dumps(value, default=_json_default, allow_nan=False))


def caller_body(kwargs: Mapping[str, object], named_fields: Mapping[str, object]) -> Mapping[str, object]:
    sent: Final = _sent_field_names(kwargs)
    dropped: Final = _CHAT_FIELDS_DECISIONS_CANNOT_TAKE if drop_policy(kwargs).drop_params else frozenset[str]()
    names: Final = _forwarded_names(sent) - dropped
    extra_body: Final = _EXTRA_BODY_ADAPTER.validate_python(kwargs.get("extra_body")) or MappingProxyType({})
    unsettable: Final = (
        _FIELDS_EXTRA_BODY_CANNOT_SET
        if "extra_body" in sent
        else _FIELDS_EXTRA_BODY_CANNOT_SET | _FIELDS_ONLY_A_CALLERS_EXTRA_BODY_CAN_SET
    )
    merged: Final = MappingProxyType(
        {
            **{name: value for name, value in kwargs.items() if name in names and value is not None},
            **{name: value for name, value in extra_body.items() if name not in unsettable},
            **{name: value for name, value in named_fields.items() if value is not None},
        }
    )
    body: Final = _OBJECT_ADAPTER.validate_python(json_value(merged))
    return delete_nested_values(body, sorted(drop_policy(kwargs).additional_drop_params))


def _part_text(part: object) -> str | None:
    fields: Final = as_str_mapping(part) or MappingProxyType({})
    text: Final = fields.get("text")
    return text if fields.get("type") == "input_text" and isinstance(text, str) else None


def _instruction_parts(question: object) -> Sequence[object]:
    fields: Final = as_str_mapping(question) or MappingProxyType({})
    return as_object_list(fields.get("instructions")) or ()


def _textless_part(part_type: object) -> str:
    match part_type:
        case "input_text":
            return "input_text without text"
        case str():
            return part_type
        case _:
            return "a part without a type"


def _untranslatable_text_field(name: str, value: object) -> bool:
    if name == "prompt_cache_breakpoint":
        return value is not None
    return name not in _TEXT_PART_FIELDS


def _untranslatable(part: object) -> tuple[str, ...]:
    fields: Final = as_str_mapping(part) or MappingProxyType({})
    if _part_text(part) is None:
        return (_textless_part(fields.get("type")),)
    return tuple(name for name, value in fields.items() if _untranslatable_text_field(name, value))


def _instruction_texts(parts: Sequence[object]) -> tuple[str, ...]:
    return tuple(text for text in map(_part_text, parts) if text is not None)


def _with_joined_instructions(question: object) -> object:
    fields: Final = as_str_mapping(question)
    parts: Final = _instruction_parts(question)
    if fields is None or not parts:
        return question
    return MappingProxyType({**fields, "instructions": "\n\n".join(_instruction_texts(parts))})


def _unknown_field_locations(questions: object) -> frozenset[tuple[int | str, ...]]:
    try:
        _TRANSLATABLE_QUESTIONS_ADAPTER.validate_python(questions)
    except ValidationError as error:
        return frozenset(
            (detail["loc"][0], *detail["loc"][2:])
            for detail in error.errors(include_url=False)
            if detail["type"] == "extra_forbidden"
        )
    return frozenset()


def _without_fields(value: object, at: tuple[int | str, ...], removed: frozenset[tuple[int | str, ...]]) -> object:
    fields: Final = as_str_mapping(value)
    if fields is None:
        return value
    return MappingProxyType({name: field for name, field in fields.items() if (*at, name) not in removed})


def _without_option_fields(
    value: object, at: tuple[int | str, ...], removed: frozenset[tuple[int | str, ...]]
) -> object:
    options: Final = as_object_list(value)
    if options is None:
        return value
    return tuple(_without_fields(option, (*at, index), removed) for index, option in enumerate(options))


def _without_question_fields(index: int, question: object, removed: frozenset[tuple[int | str, ...]]) -> object:
    fields: Final = as_str_mapping(_without_fields(question, (index,), removed))
    if fields is None:
        return question
    return MappingProxyType(
        {name: _without_option_fields(value, (index, name), removed) for name, value in fields.items()}
    )


def translated_questions(
    questions: object, drops_params: bool
) -> TranslatedQuestions | UnsupportedParams | NothingLeftAfterDrop:
    converted: Final = json_value(questions)
    entries: Final = as_object_list(converted)
    if entries is None:
        return TranslatedQuestions(questions=converted)
    instructions: Final = tuple(map(_instruction_parts, entries))
    untranslatable: Final = tuple(
        f"{name} in question instructions"
        for name in dict.fromkeys(chain.from_iterable(map(_untranslatable, chain.from_iterable(instructions))))
    )
    if untranslatable and not drops_params:
        return UnsupportedParams(names=untranslatable)
    if any(parts and not _instruction_texts(parts) for parts in instructions):
        return NothingLeftAfterDrop(names=untranslatable, missing="question instructions")
    joined: Final = tuple(map(_with_joined_instructions, entries))
    if not drops_params:
        return TranslatedQuestions(questions=joined)
    unknown: Final = _unknown_field_locations(joined)
    if not unknown:
        return TranslatedQuestions(questions=joined)
    return TranslatedQuestions(
        questions=tuple(_without_question_fields(index, question, unknown) for index, question in enumerate(joined))
    )


def questions_translate(questions: object, drops_params: bool) -> bool:
    try:
        translated: Final = translated_questions(questions, drops_params)
        if not isinstance(translated, TranslatedQuestions):
            return False
        _TRANSLATABLE_QUESTIONS_ADAPTER.validate_python(translated.questions)
    except ValidationError:
        return False
    except (TypeError, ValueError):
        return True
    return True
