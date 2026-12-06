from typing import Final

from litellm.exceptions import MissingResponsesMessageRoleError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping


def _is_message_without_role(item: object) -> bool:
    fields: Final = as_str_mapping(item)
    if fields is None or fields.get("role"):
        return False
    item_type: Final = fields.get("type")
    return item_type == "message" or (item_type is None and "content" in fields)


def _param_without_role(input: object) -> str | None:
    items: Final = as_object_list(input)
    if items is None:
        return "input.role" if _is_message_without_role(input) else None
    index: Final = next((index for index, item in enumerate(items) if _is_message_without_role(item)), None)
    return None if index is None else f"input[{index}].role"


def missing_message_role(input: object, model: str, provider: str | None) -> MissingResponsesMessageRoleError | None:
    param: Final = _param_without_role(input)
    if param is None:
        return None
    message: Final = f"Missing required parameter: '{param}'."
    return MissingResponsesMessageRoleError(
        message=message,
        model=model,
        llm_provider=provider,
        body={"message": message, "type": "invalid_request_error", "param": param, "code": "invalid_value"},
    )
