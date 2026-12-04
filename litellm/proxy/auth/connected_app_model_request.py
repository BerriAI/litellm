from collections.abc import Mapping
from typing import Final

from openai.types.chat.completion_create_params import CompletionCreateParamsBase
from openai.types.responses.response_compact_params import ResponseCompactParams
from openai.types.responses.response_create_params import ResponseCreateParamsBase

from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import is_str_keyed_dict
from litellm.proxy.auth.connected_app_admission import ConnectedRoute
from litellm.types.llms.openai import ChatCompletionRequest, ResponsesAPIRequestParams

_WIRE_FIELDS: Final = {
    ConnectedRoute.CHAT: frozenset(CompletionCreateParamsBase.__annotations__)
    | ChatCompletionRequest.__annotations__.keys()
    | {"stream"},
    ConnectedRoute.RESPONSES: frozenset(ResponseCreateParamsBase.__annotations__)
    | ResponsesAPIRequestParams.__annotations__.keys(),
    ConnectedRoute.COMPACT: frozenset(ResponseCompactParams.__annotations__),
}
_FORBIDDEN_FIELDS: Final = frozenset(
    {
        "background",
        "background_options",
        "conversation",
        "previous_response_id",
        "prompt",
        "safety_identifier",
        "user",
    }
)
_IDENTITY_METADATA: Final = frozenset(
    {
        "agent_id",
        "api_key",
        "end_user",
        "end_user_id",
        "key_alias",
        "key_id",
        "org_id",
        "organization_id",
        "project_id",
        "team_id",
        "user",
        "user_id",
        "user_role",
    }
)


class InvalidConnectedModelRequest(ValueError):
    pass


def _invalid_metadata_key(key: object) -> bool:
    return (
        not isinstance(key, str)
        or key.lower() in _IDENTITY_METADATA
        or key.lower().startswith(("user_api_key_", "litellm_", "_"))
    )


def _invalid_code_interpreter_container(tool: object) -> bool:
    if not is_str_keyed_dict(tool) or tool.get("type") != "code_interpreter":
        return False
    container: Final = tool.get("container")
    return not is_str_keyed_dict(container) or container.get("type") != "auto"


def validate_connected_model_request(route: ConnectedRoute, body: Mapping[str, object]) -> Mapping[str, object]:
    if body.keys() - _WIRE_FIELDS[route] or body.keys() & _FORBIDDEN_FIELDS:
        raise InvalidConnectedModelRequest("Connected requests cannot override Gateway routing, auth or identity")
    if "store" in body and body["store"] is not False:
        raise InvalidConnectedModelRequest("Connected requests cannot store a response")
    model: Final = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise InvalidConnectedModelRequest("Connected requests require an explicit model")
    metadata: Final = body.get("metadata")
    if metadata is not None and (not is_str_keyed_dict(metadata) or any(map(_invalid_metadata_key, metadata))):
        raise InvalidConnectedModelRequest("Connected requests cannot set Gateway identity metadata")
    if any(
        is_str_keyed_dict(tool) and tool.get("type") in ("mcp", "file_search")
        for tool in as_object_list(body.get("tools")) or ()
    ):
        raise InvalidConnectedModelRequest("Model scope does not authorize MCP or stored vector stores")
    if any(map(_invalid_code_interpreter_container, as_object_list(body.get("tools")) or ())):
        raise InvalidConnectedModelRequest("Connected code interpreter tools require an auto container")
    if route is ConnectedRoute.CHAT:
        if not isinstance(body.get("messages"), list):
            raise InvalidConnectedModelRequest("Connected chat requires explicit messages")
    else:
        response_input: Final = body.get("input")
        input_items: Final = as_object_list(response_input)
        if not isinstance(response_input, str) and (
            input_items is None
            or any(is_str_keyed_dict(item) and item.get("type") == "item_reference" for item in input_items)
        ):
            raise InvalidConnectedModelRequest("Connected Responses requests require explicit input")
    return {**body, **({"store": False} if route is ConnectedRoute.RESPONSES else {})}
