from collections.abc import Mapping
from typing import ClassVar, Final, Literal

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.guardrail_token_map import TokenMap, restored_text, token_maps_of
from litellm.types.utils import GenericGuardrailAPIInputs

_JSON_REPLY_FORMATS: Final = frozenset({"json_object", "json_schema"})


def _asks_for_a_json_reply(request_data: Mapping[str, object]) -> bool:
    response_format: Final = as_str_mapping(request_data.get("response_format"))
    return response_format is not None and response_format.get("type") in _JSON_REPLY_FORMATS


def _with_restored_arguments(tool_call: object, token_map: TokenMap) -> object:
    call: Final = as_str_mapping(tool_call) or {}
    function: Final = as_str_mapping(call.get("function")) or {}
    arguments: Final = function.get("arguments")
    if not isinstance(arguments, str):
        return tool_call
    return {**call, "function": {**function, "arguments": restored_text(arguments, token_map, as_json=True).text}}


class ReplyRestorer(CustomGuardrail):
    """Stand-in handed to the endpoint translation in place of a guardrail service. It writes the values of the
    request's token maps into the reply and records nothing about it."""

    records_own_guardrail_information: ClassVar[bool] = True

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        token_map: Final = token_maps_of(logging_obj).restoring
        as_json: Final = _asks_for_a_json_reply(request_data)
        texts: Final = tuple(restored_text(text, token_map, as_json=as_json) for text in inputs.get("texts", []))
        tool_calls: Final = [_with_restored_arguments(call, token_map) for call in inputs.get("tool_calls") or ()]
        return {
            "texts": [text.text for text in texts],
            "stream_holdback_chars": [text.unsettled for text in texts],
            "tool_calls": tool_calls,  # pyright: ignore[reportReturnType]  # the calls as sent, with the same keys
        }
