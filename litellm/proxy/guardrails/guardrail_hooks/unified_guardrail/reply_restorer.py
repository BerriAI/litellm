from collections.abc import Mapping
from typing import ClassVar, Final, Literal

from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # decorator is untyped upstream
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.guardrail_token_map import (
    RestoredText,
    TokenMap,
    restored_json,
    restored_json_reply,
    restored_text,
    token_maps_of,
)
from litellm.types.utils import GenericGuardrailAPIInputs

_JSON_REPLY_FORMATS: Final = ("json_object", "json_schema")


def _asks_for_a_json_reply(request_data: Mapping[str, object], logging_obj: object) -> bool:
    """The model that answered can set the format itself, as ``text`` when it is called through the Responses API."""
    model_params: Final = as_str_mapping(attribute_or_none(logging_obj, "optional_params")) or {}
    text: Final = as_str_mapping(model_params.get("text")) or {}
    asked: Final = (request_data.get("response_format"), model_params.get("response_format"), text.get("format"))
    formats: Final = (as_str_mapping(each) or {} for each in asked)
    return any(each.get("type") in _JSON_REPLY_FORMATS for each in formats)


def _with_restored_arguments(tool_call: object, token_map: TokenMap) -> object:
    call: Final = as_str_mapping(tool_call) or {}
    function: Final = as_str_mapping(call.get("function")) or {}
    arguments: Final = function.get("arguments")
    if not isinstance(arguments, str):
        return tool_call
    return {**call, "function": {**function, "arguments": restored_json(arguments, token_map)}}


class ReplyRestorer(CustomGuardrail):
    records_own_guardrail_information: ClassVar[bool] = True

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        token_maps: Final = token_maps_of(logging_obj)
        token_map: Final = token_maps.restoring
        as_json: Final = _asks_for_a_json_reply(request_data, logging_obj)
        is_whole_json: Final = as_json and not token_maps.serves_a_stream
        texts: Final = tuple(
            RestoredText(restored_json_reply(text, token_map), 0)
            if is_whole_json
            else restored_text(text, token_map, as_json=as_json)
            for text in inputs.get("texts", [])
        )
        tool_calls: Final = [_with_restored_arguments(call, token_map) for call in inputs.get("tool_calls") or ()]
        return {
            "texts": [text.text for text in texts],
            "stream_holdback_chars": [text.unsettled for text in texts],
            "tool_calls": tool_calls,  # pyright: ignore[reportReturnType]  # the calls as sent, with the same keys
        }
