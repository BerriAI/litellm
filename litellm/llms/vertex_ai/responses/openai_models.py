from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.exceptions import UnsupportedParamsError
from litellm.llms.openai.responses.transformation import drops_params
from litellm.llms.vertex_ai.responses.publisher import FIELDS, OBJECTS, VertexResponsesPublisher, tool_types
from litellm.types.router import GenericLiteLLMParams

_PUBLISHER_PREFIX: Final = "openai/"
_GPT_PREFIX: Final = "gpt-"
_HOSTED_TOOL_TYPES: Final = frozenset({"file_search", "code_interpreter", "mcp"})
_WEB_SEARCH_TOOL_PREFIX: Final = "web_search"
_CHAT_PARAMS: Final = (
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "reasoning_effort",
    "verbosity",
    "user",
    "store",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "extra_headers",
)


def is_vertex_openai_responses_model(model: str | None) -> bool:
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import PartnerModelPrefixes
    from litellm.utils import catalog_with_runtime_registrations

    name: Final = (model or "").removeprefix("vertex_ai/")
    if not name.startswith(_PUBLISHER_PREFIX):
        return False
    row: Final = catalog_with_runtime_registrations().get(f"vertex_ai/{name}")
    mode: Final = None if row is None else row.get("mode")
    if mode is not None:
        return mode == "responses"
    return name.removeprefix(_PUBLISHER_PREFIX).startswith(_GPT_PREFIX) and not name.startswith(
        PartnerModelPrefixes.GPT_OSS_PREFIX
    )


def _is_hosted_tool_type(tool_type: object) -> bool:
    return isinstance(tool_type, str) and (
        tool_type in _HOSTED_TOOL_TYPES or tool_type.startswith(_WEB_SEARCH_TOOL_PREFIX)
    )


def _hosted_tool_types(tool: object) -> tuple[str, ...]:
    if not isinstance(tool, Mapping):
        return ()
    tool_type: Final = FIELDS.validate_python(tool).get("type")
    return (str(tool_type),) if _is_hosted_tool_type(tool_type) else ()


def _client_tools(tools: object) -> tuple[object, ...]:
    if not isinstance(tools, list | tuple):
        return ()
    return tuple(tool for tool in OBJECTS.validate_python(tools) if not _hosted_tool_types(tool))


def _names_hosted_tool(tool_choice: object) -> bool:
    return isinstance(tool_choice, Mapping) and _is_hosted_tool_type(FIELDS.validate_python(tool_choice).get("type"))


def _openai_request_params(
    model: str, params: Mapping[str, object], litellm_params: GenericLiteLLMParams
) -> Mapping[str, object]:
    drops_unsupported: Final = drops_params(litellm_params)
    if OPENAI_PUBLISHER.refuses_location(litellm_params) and not drops_unsupported:
        raise UnsupportedParamsError(
            status_code=400,
            message="Vertex AI serves OpenAI models from the global and us locations only. "
            "Set vertex_location to global or us, or drop_params=True.",
        )
    if not drops_unsupported:
        return params
    hosted_tool_types: Final = tool_types(params.get("tools"), _hosted_tool_types)
    kept_tools: Final = _client_tools(params.get("tools")) if hosted_tool_types else None
    orphans_tool_choice: Final = bool(hosted_tool_types) and (
        kept_tools == () or _names_hosted_tool(params.get("tool_choice"))
    )
    dropped_params: Final = (
        ({"background"} if params.get("background") else frozenset[str]())
        | ({"tools"} if kept_tools == () else frozenset[str]())
        | ({"tool_choice"} if orphans_tool_choice else frozenset[str]())
    )
    return {
        **{key: value for key, value in params.items() if key not in dropped_params},
        **({"tools": kept_tools} if kept_tools else {}),
    }


OPENAI_PUBLISHER: Final = VertexResponsesPublisher(
    name="openai",
    locations=("global", "us"),
    chat_params=_CHAT_PARAMS,
    unsupported_params=frozenset(),
    checked_params=_openai_request_params,
    fixed_fields=MappingProxyType({}),
    splits_namespaced_calls=False,
)
