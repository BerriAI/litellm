"""
Extract tool names from request body by route/call type.

Used by auth (check_tools_allowlist) and ToolPolicyGuardrail so tool-format
knowledge lives in one place. Uses guardrail translation handlers where available,
with standalone extractors for generate_content and MCP.
"""

from collections.abc import Callable, Iterator, Mapping
from typing import Final

from litellm.google_genai.adapters.transformation import google_genai_sent_config
from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route
from litellm.llms import load_guardrail_translation_mappings
from litellm.llms.base_llm.guardrail_translation.utils import list_field
from litellm.types.utils import CallTypes

# Call types that have no guardrail translation handler; we use standalone extractors
STANDALONE_EXTRACTORS: Final[dict[str, Callable[[Mapping[str, object]], list[str]]]] = {}

_FUNCTION_DECLARATION_KEYS: Final = ("functionDeclarations", "function_declarations")


def _generate_content_tools(data: Mapping[str, object]) -> Iterator[object]:
    sent_config: Final = google_genai_sent_config(data)
    yield from list_field(data, "tools")
    yield from list_field(sent_config[1] if sent_config is not None else None, "tools")
    yield from list_field(data.get("extra_body"), "tools")


def _function_declarations(data: Mapping[str, object]) -> Iterator[object]:
    for tool in _generate_content_tools(data):
        for key in _FUNCTION_DECLARATION_KEYS:
            yield from list_field(tool, key)


def _extract_generate_content_tool_names(data: Mapping[str, object]) -> list[str]:
    """Google generateContent: tools[].(functionDeclarations|function_declarations)[].name"""
    return [str(decl["name"]) for decl in _function_declarations(data) if isinstance(decl, dict) and decl.get("name")]


def _extract_mcp_tool_names(data: Mapping[str, object]) -> list[str]:
    """MCP call_tool: name or mcp_tool_name in body"""
    names: Final[list[str]] = []
    name: Final = data.get("name") or data.get("mcp_tool_name")
    if name:
        names.append(str(name))
    return names


def _register_standalone_extractors() -> None:
    if STANDALONE_EXTRACTORS:
        return
    STANDALONE_EXTRACTORS[CallTypes.generate_content.value] = _extract_generate_content_tool_names
    STANDALONE_EXTRACTORS[CallTypes.agenerate_content.value] = _extract_generate_content_tool_names
    STANDALONE_EXTRACTORS[CallTypes.generate_content_stream.value] = _extract_generate_content_tool_names
    STANDALONE_EXTRACTORS[CallTypes.agenerate_content_stream.value] = _extract_generate_content_tool_names
    STANDALONE_EXTRACTORS[CallTypes.call_mcp_tool.value] = _extract_mcp_tool_names


# Tool-capable call types (routes that can send tools in the request)
TOOL_CAPABLE_CALL_TYPES: Final = frozenset(
    {
        CallTypes.completion.value,
        CallTypes.acompletion.value,
        CallTypes.responses.value,
        CallTypes.aresponses.value,
        CallTypes.anthropic_messages.value,
        CallTypes.generate_content.value,
        CallTypes.agenerate_content.value,
        CallTypes.generate_content_stream.value,
        CallTypes.agenerate_content_stream.value,
        CallTypes.call_mcp_tool.value,
    }
)


def extract_request_tool_names(route: str, data: dict[str, object]) -> list[str]:
    """
    Extract tool names from the request body for the given route.
    Uses guardrail translation handlers when available, else standalone extractors
    for generate_content and MCP. Returns [] for non-tool-capable routes or when
    no tools are present.
    """
    call_types: Final = get_call_types_for_route(route)
    if not call_types:
        return []
    _register_standalone_extractors()
    mappings: Final = load_guardrail_translation_mappings()
    for call_type in call_types:
        if not isinstance(call_type, CallTypes):
            continue
        if call_type.value not in TOOL_CAPABLE_CALL_TYPES:
            continue
        if call_type.value in STANDALONE_EXTRACTORS:
            return STANDALONE_EXTRACTORS[call_type.value](data)
        handler_cls = mappings.get(call_type)
        if handler_cls is not None:
            names = handler_cls().extract_request_tool_names(data)
            if names:
                return names
    return []
