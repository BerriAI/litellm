import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping


@dataclass(frozen=True, slots=True)
class ToolChoiceTokens:
    none: int
    required: int
    named: int


OPENAI_TOOL_CHOICE_TOKENS: Final = ToolChoiceTokens(none=1, required=0, named=7)
_XAI_GROK_TOOL_CHOICE_TOKENS: Final = ToolChoiceTokens(none=21, required=11, named=12)
_SERVED_BY_XAI: Final = re.compile(r"^(?:xai/|(?:openrouter/)?x-ai/)?[^/]+$", re.IGNORECASE)
_BILLS_XAI_TOOL_CHOICE: Final = re.compile(r"^(?:xai/|perplexity/xai/|(?:openrouter/)?x-ai/)?[^/]+$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ChatTemplateToolSection:
    preamble_tokens: int
    implicit_system_turn_tokens: int
    render_tool_schemas: Callable[[Sequence[Mapping[str, object]]], str]
    renders_strict_only_when_true: bool = False
    xai_tool_choice_tokens: ToolChoiceTokens | None = None
    off_xai_renders_function_call_markup: bool = False
    off_xai_omits_tools_on_tool_choice_none: bool = False
    rendered_by_host: bool = False


def _json_line_tool_schemas(functions: Sequence[Mapping[str, object]]) -> str:
    return "\n".join(json.dumps(function, ensure_ascii=False) for function in functions)


def _compact_json_line_tool_schemas(functions: Sequence[Mapping[str, object]]) -> str:
    return "\n".join(json.dumps(function, ensure_ascii=False, separators=(",", ":")) for function in functions)


def _qwen3_5_tool_schemas(functions: Sequence[Mapping[str, object]]) -> str:
    return "".join(
        "\n" + json.dumps({"type": "function", "function": function}, ensure_ascii=False) for function in functions
    )


_GROK_4_1_TOOLS: Final = ChatTemplateToolSection(
    0,
    0,
    _compact_json_line_tool_schemas,
    renders_strict_only_when_true=True,
    xai_tool_choice_tokens=_XAI_GROK_TOOL_CHOICE_TOKENS,
    off_xai_renders_function_call_markup=True,
    off_xai_omits_tools_on_tool_choice_none=True,
)
_GROK_4_3_TOOLS: Final = ChatTemplateToolSection(
    0,
    0,
    _json_line_tool_schemas,
    renders_strict_only_when_true=True,
    xai_tool_choice_tokens=_XAI_GROK_TOOL_CHOICE_TOKENS,
)
_COST_MAP_TOOL_TEMPLATES: Final = MappingProxyType({"grok-4.1": _GROK_4_1_TOOLS, "grok-4.3": _GROK_4_3_TOOLS})


def _labeled_indented_tool_schema(function: Mapping[str, object]) -> str:
    description: Final = function.get("description")
    header: Final = f"{function.get('name')}: {description}" if description else f"{function.get('name')}"
    parameters: Final = json.dumps(function.get("parameters") or {}, ensure_ascii=False, indent=2)
    return f"{header}\nParameters: {parameters}"


def _labeled_indented_tool_schemas(functions: Sequence[Mapping[str, object]]) -> str:
    return "\n".join(map(_labeled_indented_tool_schema, functions))


_HOST_TOOL_TEMPLATES: Final = MappingProxyType(
    {
        "grok-4.3-mantle": ChatTemplateToolSection(
            0,
            0,
            _labeled_indented_tool_schemas,
            renders_strict_only_when_true=True,
            xai_tool_choice_tokens=_XAI_GROK_TOOL_CHOICE_TOKENS,
            off_xai_omits_tools_on_tool_choice_none=True,
            rendered_by_host=True,
        )
    }
)

_TOOL_SECTIONS: Final = (
    (
        re.compile(r"deepseek-v4(?:[-._]|p)1(?!\d)", re.IGNORECASE),
        ChatTemplateToolSection(211, 0, _json_line_tool_schemas),
    ),
    (
        re.compile(
            r"deepseek-v4(?![.\d]|p\d)|^(?:deepseek/)?deepseek-(?:chat|reasoner|flash)(?::free)?$", re.IGNORECASE
        ),
        ChatTemplateToolSection(222, 0, _json_line_tool_schemas),
    ),
    (re.compile(r"qwen3[._]?5(?!\d)", re.IGNORECASE), ChatTemplateToolSection(196, 5, _qwen3_5_tool_schemas)),
    (re.compile(r"grok-4[-.]1(?![.\d])", re.IGNORECASE), _GROK_4_1_TOOLS),
    (re.compile(r"grok-4[-.](?:[3567]|20)(?![.\d])|grok-build", re.IGNORECASE), _GROK_4_3_TOOLS),
)


def _untyped_cost_map() -> object:
    return litellm.model_cost  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # loaded untyped


def _cost_map_tool_template(entry: object) -> object:
    row: Final = as_str_mapping(entry)
    return None if row is None else row.get("token_count_tool_template")


def _cost_map_host_tool_section(entry: object) -> ChatTemplateToolSection | None:
    row: Final = as_str_mapping(entry)
    template: Final = None if row is None else row.get("token_count_host_tool_template")
    return _HOST_TOOL_TEMPLATES.get(template) if isinstance(template, str) else None


def has_host_tool_template(model: str) -> bool:
    cost_map: Final = as_str_mapping(_untyped_cost_map()) or {}
    return _cost_map_host_tool_section(cost_map.get(model)) is not None


def _cost_map_tool_section(model: str) -> ChatTemplateToolSection | None:
    cost_map: Final = as_str_mapping(_untyped_cost_map()) or {}
    host_section: Final = _cost_map_host_tool_section(cost_map.get(model))
    if host_section is not None:
        return host_section
    template: Final = _cost_map_tool_template(cost_map.get(model)) or _cost_map_tool_template(
        cost_map.get(f"xai/{model}")
    )
    return _COST_MAP_TOOL_TEMPLATES.get(template) if isinstance(template, str) else None


def chat_template_tool_section(model: str | None) -> ChatTemplateToolSection | None:
    if not model:
        return None
    from_cost_map: Final = _cost_map_tool_section(model)
    if from_cost_map is not None:
        return from_cost_map
    return next((section for pattern, section in _TOOL_SECTIONS if pattern.search(model)), None)


def served_by_xai(model: str) -> bool:
    return _SERVED_BY_XAI.match(model) is not None


def chat_template_tool_choice_tokens(model: str, section: ChatTemplateToolSection) -> ToolChoiceTokens | None:
    return section.xai_tool_choice_tokens if _BILLS_XAI_TOOL_CHOICE.match(model) is not None else None
