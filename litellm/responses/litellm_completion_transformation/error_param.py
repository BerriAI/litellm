import re
from collections.abc import Generator, Iterable, Mapping
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from types import MappingProxyType
from typing import Final

import openai

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.exception_mapping_utils import provider_origin_status
from litellm.litellm_core_utils.prompt_templates.common_utils import invalid_type_message
from litellm.types.llms.openai import ResponsesAPIRequestParams

_RESPONSES_REQUEST_FIELDS: Final = (
    ResponsesAPIRequestParams.__required_keys__ | ResponsesAPIRequestParams.__optional_keys__
)
_RESPONSES_FIELD_BY_BRIDGED_FIELD: Final[Mapping[str, str]] = MappingProxyType(
    {
        "max_tokens": "max_output_tokens",
        "max_completion_tokens": "max_output_tokens",
        "reasoning_effort": "reasoning.effort",
        "reasoning_summary": "reasoning.summary",
        "response_format": "text.format",
        "tool_choice": "tool_choice",
        "tools": "tools",
        "verbosity": "text.verbosity",
        "web_search_options": "tools",
    }
)
_FIELDS_ONLY_THE_BRIDGE_SENDS: Final = frozenset({"stream_options"})
_PARAM_PATH_SEPARATOR: Final = re.compile(r"[.\[]")
_FIRST_MESSAGE: Final = re.compile(r"messages\.?\[0\]")
_BRIDGED_SCHEMA_PARAM: Final = "response_format.json_schema.schema"
_RESPONSES_SCHEMA_PARAM: Final = "text.format.schema"
_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def responses_error_param(
    chat_completion_param: object, caller_fields: AbstractSet[str], request: Mapping[str, object]
) -> str | None:
    if not isinstance(chat_completion_param, str):
        return None
    root: Final = _PARAM_PATH_SEPARATOR.split(chat_completion_param, maxsplit=1)[0]
    if root == "messages":
        return _message_field(chat_completion_param, request)
    responses_field: Final = _RESPONSES_FIELD_BY_BRIDGED_FIELD.get(root)
    if responses_field is not None:
        return responses_field if _caller_sent(responses_field, request) else None
    if root in _FIELDS_ONLY_THE_BRIDGE_SENDS or root not in caller_fields:
        return None
    return chat_completion_param


def _caller_sent(responses_field: str, request: Mapping[str, object]) -> bool:
    return request.get(_PARAM_PATH_SEPARATOR.split(responses_field, maxsplit=1)[0]) is not None


def _message_field(chat_completion_param: str, request: Mapping[str, object]) -> str | None:
    if request.get("previous_response_id"):
        return None
    if request.get("instructions") and _FIRST_MESSAGE.match(chat_completion_param):
        return "instructions"
    return "input"


def _text_format_schema(request: Mapping[str, object]) -> object:
    text: Final = as_str_mapping(request.get("text")) or _NO_FIELDS
    text_format: Final = as_str_mapping(text.get("format")) or _NO_FIELDS
    return text_format.get("schema", _NO_FIELDS)


def _schema_error_named_as_a_responses_field(
    error: openai.APIError, request: Mapping[str, object]
) -> BadRequestError | None:
    if not isinstance(error, BadRequestError) or error.param != _BRIDGED_SCHEMA_PARAM:
        return None
    if provider_origin_status(error) is not None:
        return None
    schema: Final = _text_format_schema(request)
    if invalid_type_message(_BRIDGED_SCHEMA_PARAM, schema, expected="an object") not in error.message:
        return None
    message: Final = invalid_type_message(_RESPONSES_SCHEMA_PARAM, schema, expected="an object")
    return BadRequestError(
        message=message,
        model=error.model,
        llm_provider=error.llm_provider,
        body={"message": message, "type": "invalid_request_error", "param": _RESPONSES_SCHEMA_PARAM},
    )


@contextmanager
def error_param_named_as_a_responses_field(
    caller_kwargs: Iterable[str], request: Mapping[str, object]
) -> Generator[None]:
    caller_fields: Final = _RESPONSES_REQUEST_FIELDS.union(caller_kwargs)
    try:
        yield
    except openai.APIError as error:
        schema_error: Final = _schema_error_named_as_a_responses_field(error, request)
        if schema_error is not None:
            raise schema_error from error
        error.param = responses_error_param(error.param, caller_fields, request)
        raise
