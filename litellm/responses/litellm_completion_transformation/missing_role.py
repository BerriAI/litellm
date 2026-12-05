from typing import Final

from litellm.exceptions import MissingResponsesMessageRoleError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.llms.openai import ResponseInputParam


def _is_message_without_role(item: object) -> bool:
    fields: Final = as_str_mapping(item)
    if fields is None or fields.get("role"):
        return False
    item_type: Final = fields.get("type")
    return item_type == "message" or (item_type is None and "content" in fields)


def _param_without_role(input: str | ResponseInputParam) -> str | None:
    if not isinstance(input, list):
        return "input.role" if _is_message_without_role(input) else None
    index: Final = next((index for index, item in enumerate(input) if _is_message_without_role(item)), None)
    return None if index is None else f"input[{index}].role"


def missing_message_role(
    input: str | ResponseInputParam, model: str, provider: str | None
) -> MissingResponsesMessageRoleError | None:
    param: Final = _param_without_role(input)
    if param is None:
        return None
    return MissingResponsesMessageRoleError(
        message=f"Missing required parameter: '{param}'.",
        model=model,
        llm_provider=provider,
        body={"type": "invalid_request_error", "param": param},
    )
