import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, TypeAlias

_TYPED_TOOL: Final = re.compile(r"(?P<family>[a-z0-9_]+?)_(?P<version>\d{8})")
_HANDLED_ON_THEIR_OWN_PATH: Final = frozenset(
    {"web_search", "advisor", "tool_search_tool_regex", "tool_search_tool_bm25"}
)
_TEXT_EDITOR_INSERT_TEXT_SINCE: Final = "20250429"
_COMPUTER_MODIFIERS_SINCE: Final = "20250124"
_COMPUTER_ZOOM_SINCE: Final = "20251124"
_COMPUTER_ACTIONS_20241022: Final = (
    "key",
    "type",
    "mouse_move",
    "left_click",
    "left_click_drag",
    "right_click",
    "middle_click",
    "double_click",
    "screenshot",
    "cursor_position",
)
_COMPUTER_ACTIONS_20250124: Final = (
    *_COMPUTER_ACTIONS_20241022,
    "left_mouse_down",
    "left_mouse_up",
    "scroll",
    "hold_key",
    "wait",
    "triple_click",
)
_COMPUTER_ACTIONS_20251124: Final = (*_COMPUTER_ACTIONS_20250124, "zoom")


def chat_route_sends_typed_tools_as_functions(
    provider: str | None, api_base: str | None, model: str | None = None, base_model: str | None = None
) -> bool:
    """On chat completions a Claude target keeps Anthropic's native types, and so does an ``openai/`` deployment
    pointed at another server, a gateway in front of Claude say, unless its ``base_model`` names a model."""
    from litellm.integrations.anthropic_cache_control_hook import targets_openai_api
    from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter

    names: Final = tuple(name for name in (model, base_model) if name)
    if any(map(LiteLLMAnthropicMessagesAdapter.is_claude_target_name, names)):
        return False
    return provider == "azure" or (provider == "openai" and (targets_openai_api(api_base) or base_model is not None))


@dataclass(frozen=True, slots=True)
class SchemaTool:
    name: str
    description: str
    parameters: Mapping[str, object]

    def responses_function(self) -> dict[str, object]:  # mutable-ok: API tool payload
        return {
            "type": "function",
            "name": self.name,
            "strict": False,
            "description": self.description,
            "parameters": dict(self.parameters),
        }


@dataclass(frozen=True, slots=True)
class NoOpenAIEquivalent:
    name: str
    description: str


TypedTool: TypeAlias = SchemaTool | NoOpenAIEquivalent


def _string(description: str) -> Mapping[str, object]:
    return {"type": "string", "description": description}


def _integer(description: str) -> Mapping[str, object]:
    return {"type": "integer", "description": description}


def _integers(count: int, description: str) -> Mapping[str, object]:
    return {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": count,
        "maxItems": count,
        "description": description,
    }


def _enum(values: Sequence[str]) -> Mapping[str, object]:
    return {"type": "string", "enum": list(values)}


def _function(name: str, description: str, properties: Mapping[str, object], required: Sequence[str]) -> SchemaTool:
    return SchemaTool(
        name=name,
        description=description,
        parameters={"type": "object", "properties": dict(properties), "required": list(required)},
    )


def _bash(name: str) -> SchemaTool:
    return _function(
        name,
        "Run a command in a persistent bash session. The working directory, environment, and files carry over "
        "between calls.",
        {
            "command": _string("The bash command to run. Required unless restart is true."),
            "restart": {"type": "boolean", "description": "Set to true to restart the bash session."},
        },
        (),
    )


def _text_editor(name: str, version: str) -> SchemaTool:
    takes_insert_text: Final = version >= _TEXT_EDITOR_INSERT_TEXT_SINCE
    commands: Final = ("view", "create", "str_replace", "insert", *(() if takes_insert_text else ("undo_edit",)))
    shared: Final[Mapping[str, object]] = {
        "command": _enum(commands),
        "path": _string("Absolute path to the file or directory."),
        "view_range": _integers(2, "Optional [start, end] line numbers for view. An end of -1 reads to the end."),
        "file_text": _string("Content of the new file, for create."),
        "old_str": _string("Exact text to replace, for str_replace. It must match exactly one place in the file."),
        "insert_line": _integer("Line number to insert after, for insert. 0 inserts at the start of the file."),
    }
    inserted_text: Final[Mapping[str, object]] = (
        {"new_str": _string("Replacement text, for str_replace."), "insert_text": _string("Text to add, for insert.")}
        if takes_insert_text
        else {"new_str": _string("Replacement text for str_replace, or the text to add for insert.")}
    )
    return _function(
        name,
        "View, create, and edit text files. view lists a directory or shows a file with line numbers.",
        {**shared, **inserted_text},
        ("command", "path"),
    )


def _memory(name: str) -> SchemaTool:
    return _function(
        name,
        "Read and write files in the /memories directory, which persists between conversations. View it before "
        "starting a task, and record progress and learnings as you work.",
        {
            "command": _enum(("view", "create", "str_replace", "insert", "delete", "rename")),
            "path": _string(
                "Absolute path starting with /memories, such as /memories/notes.md, for every command but rename."
            ),
            "view_range": _integers(2, "Optional [start, end] line numbers for view."),
            "file_text": _string("Content of the new file, for create."),
            "old_str": _string("Exact text to replace, for str_replace."),
            "new_str": _string("Replacement text, for str_replace. Send an empty string to delete old_str."),
            "insert_line": _integer("Line number to insert after, for insert."),
            "insert_text": _string("Text to add, for insert."),
            "old_path": _string("Current path starting with /memories, for rename."),
            "new_path": _string("New path starting with /memories, for rename."),
        },
        ("command",),
    )


def _computer_properties(version: str, zoom: bool) -> Mapping[str, object]:
    pointer: Final[Mapping[str, object]] = {
        "text": _string("Text to type for type, or keys to press for key, such as ctrl+s."),
        "coordinate": _integers(2, "[x, y] pixel position for a click, mouse_move, or the end of left_click_drag."),
        "start_coordinate": _integers(2, "[x, y] pixel position where left_click_drag starts."),
    }
    if version < _COMPUTER_MODIFIERS_SINCE:
        return {
            "action": _enum(_COMPUTER_ACTIONS_20241022),
            **pointer,
            "coordinate": _integers(
                2, "[x, y] pixel position for mouse_move or the end of left_click_drag. Clicks act where the cursor is."
            ),
        }
    modifiers: Final[Mapping[str, object]] = {
        **pointer,
        "text": _string(
            "Text to type for type, keys to press for key and hold_key, such as ctrl+s, or a modifier key to hold "
            "during scroll, such as shift."
        ),
        "scroll_direction": _enum(("up", "down", "left", "right")),
        "scroll_amount": _integer("Number of scroll steps, for scroll."),
        "duration": {"type": "number", "description": "Seconds to wait for wait, or to hold the keys for hold_key."},
        "key": _string("Modifier key to hold during a click, such as shift."),
    }
    if not zoom:
        return {"action": _enum(_COMPUTER_ACTIONS_20250124), **modifiers}
    return {
        "action": _enum(_COMPUTER_ACTIONS_20251124),
        **modifiers,
        "region": _integers(4, "[x0, y0, x1, y1] screen region to show at full resolution, for zoom."),
    }


def _computer(name: str, version: str, tool: Mapping[str, object]) -> SchemaTool:
    width: Final = tool.get("display_width_px")
    height: Final = tool.get("display_height_px")
    display: Final = (
        f"a {width}x{height} pixel display" if isinstance(width, int) and isinstance(height, int) else "a display"
    )
    clicks: Final = (
        " Clicks take no coordinate: mouse_move to the position first, then click."
        if version < _COMPUTER_MODIFIERS_SINCE
        else ""
    )
    return _function(
        name,
        f"Control {display} with the mouse and keyboard, and take screenshots to see it. Coordinates are pixels "
        f"from the top left.{clicks}",
        _computer_properties(version, zoom=version >= _COMPUTER_ZOOM_SINCE and tool.get("enable_zoom") is True),
        ("action",),
    )


def typed_tool(tool: Mapping[str, object]) -> TypedTool | None:
    """Anthropic's versioned tools carry no ``input_schema``, since Claude knows their inputs, so the Responses API
    needs the schema spelled out, or has no tool to run them with."""
    tool_type: Final = tool.get("type")
    versioned: Final = _TYPED_TOOL.fullmatch(tool_type) if isinstance(tool_type, str) else None
    if versioned is None or versioned["family"] in _HANDLED_ON_THEIR_OWN_PATH or "input_schema" in tool:
        return None
    raw_name: Final = tool.get("name")
    name: Final = raw_name if isinstance(raw_name, str) else ""
    family: Final = versioned["family"]
    version: Final = versioned["version"]
    match family:
        case "bash":
            return _bash(name)
        case "text_editor":
            return _text_editor(name, version)
        case "memory":
            return _memory(name)
        case "computer":
            return _computer(name, version, tool)
        case _:
            return NoOpenAIEquivalent(
                name=name, description=f"the {versioned.string} tool{f' {name!r}' if name else ''}"
            )


def strict_unsupported(tool: Mapping[str, object]) -> tuple[str, ...]:
    """Anthropic's schemas leave most inputs optional, which OpenAI's strict mode cannot express."""
    if tool.get("strict") is not True or not isinstance(typed_tool(tool), SchemaTool):
        return ()
    return (f"strict on the {tool.get('type')} tool {tool.get('name')!r}",)


def _as_sent(tool: Mapping[str, object]) -> Mapping[str, object] | None:
    match typed_tool(tool):
        case SchemaTool(name=name, description=description, parameters=parameters):
            return {"name": name, "description": description, "input_schema": parameters}
        case NoOpenAIEquivalent():
            return None
        case None:
            return tool


def tools_as_openai_sends(tools: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    """The Anthropic tools an OpenAI-bound request carries, each typed tool in the schema form inference sends it
    and every tool it drops left out, so a local token estimate counts what inference bills."""
    return tuple(sent for sent in map(_as_sent, tools) if sent is not None)


def without_openai_equivalent(tools: Iterable[Mapping[str, object]]) -> tuple[NoOpenAIEquivalent, ...]:
    return tuple(typed for typed in map(typed_tool, tools) if isinstance(typed, NoOpenAIEquivalent))


def has_openai_equivalent(tool: Mapping[str, object]) -> bool:
    return not isinstance(typed_tool(tool), NoOpenAIEquivalent)


def unsupported_typed_tools(tools: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    return (
        *(tool.description for tool in without_openai_equivalent(tools)),
        *chain.from_iterable(map(strict_unsupported, tools)),
    )


def sends_tool_choice(
    tool_choice: Mapping[str, object], dropped: Sequence[NoOpenAIEquivalent], sends_tools: bool
) -> bool:
    """Once ``drop_params`` drops a tool OpenAI has no equivalent for, a ``tool_choice`` forcing it, or any
    ``tool_choice`` left with no tools to pick from, would make OpenAI refuse the request."""
    if not dropped:
        return True
    if not sends_tools:
        return False
    return tool_choice.get("type") != "tool" or tool_choice.get("name") not in {tool.name for tool in dropped}
