from typing import Final

from pydantic import ValidationError

from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.types.llms.openai import ResponseAPIUsage

MAX_EVENT_BYTES: Final = 1024 * 1024


def lens_request_payload(raw: object) -> object:
    payload: Final = as_str_mapping(raw)
    if payload is None or payload.get("call_type") != "pass_through_endpoint":
        return raw
    wrapper: Final = as_str_mapping(payload.get("response"))
    body: Final = wrapper.get("response") if wrapper else None
    if not isinstance(body, str) or len(body) > MAX_EVENT_BYTES:
        return raw
    response: Final = loads_json_object(body)
    if response is None or response.get("object") != "response" or response.get("usage") is None:
        return raw
    try:
        usage: Final = ResponseAPIUsage.model_validate(response["usage"])
    except ValidationError:
        return raw
    return {
        **payload,
        "response": response,
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
    }
