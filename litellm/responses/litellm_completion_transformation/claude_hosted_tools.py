import json
from collections.abc import Callable, Mapping, Sequence
from functools import reduce
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from openai.types.responses import ResponseComputerToolCall
from openai.types.responses.response_computer_tool_call import (
    Action,
    ActionClick,
    ActionDoubleClick,
    ActionDrag,
    ActionDragPath,
    ActionKeypress,
    ActionMove,
    ActionScreenshot,
    ActionScroll,
    ActionType,
    ActionWait,
)
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.exceptions import UnsupportedParamsError
from litellm.integrations.anthropic_cache_control_hook import routed_model_info
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.responses.litellm_completion_transformation.custom_tools import serialize_tool_call_arguments
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.anthropic import ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX, CLAUDE_CODE_EXECUTION_TOOL_NAMES
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    ChatCompletionAssistantToolCall,
    ChatCompletionResponseMessage,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
)
from litellm.types.responses.main import (
    CLAUDE_CODE_EXECUTION_STDERR_MARK,
    OutputCodeInterpreterCall,
    claude_code_execution_code,
)
from litellm.types.utils import ChatCompletionMessageCustomToolCall, ChatCompletionMessageToolCall, Message

CLAUDE_COMPUTER_TOOLSET_TYPE: Final = "computer_toolset_20260801"
CLAUDE_CODE_EXECUTION_TOOL_TYPE: Final = "code_execution_20260521"
COMPUTER_TOOLSET_NAME: Final = "computer"
ClaudeHostedToolCall: TypeAlias = Literal["computer_call", "code_interpreter_call"]
COMPUTER_MEMBERS_WITHOUT_AN_OPENAI_ACTION: Final = (
    "zoom",
    "triple_click",
    "left_mouse_down",
    "left_mouse_up",
    "cursor_position",
    "hold_key",
)
_COMPUTER_MEMBERS: Final = frozenset(
    {
        "screenshot",
        "wait",
        "type",
        "key",
        "left_click",
        "right_click",
        "middle_click",
        "double_click",
        "mouse_move",
        "left_click_drag",
        "scroll",
        *COMPUTER_MEMBERS_WITHOUT_AN_OPENAI_ACTION,
    }
)
SCROLL_PIXELS_PER_WHEEL_CLICK: Final = 100
REPLAYED_WAIT_SECONDS: Final = 1

_COMPUTER_CALL_ITEM_ID_PREFIX: Final = "cu_"
OPENAI_CONTAINER_ID_PREFIX: Final = "cntr_"
_DROP_PARAMS_HINT: Final = "set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
_CLICK_BUTTON_BY_MEMBER: Final[Mapping[str, Literal["left", "right", "wheel"]]] = MappingProxyType(
    {"left_click": "left", "right_click": "right", "middle_click": "wheel"}
)
_CLICK_MEMBER_BY_BUTTON: Final = MappingProxyType(
    {button: member for member, button in _CLICK_BUTTON_BY_MEMBER.items()}
)
_SCROLL_VECTOR_BY_DIRECTION: Final = MappingProxyType({"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)})
_OPENAI_KEY_BY_XDOTOOL_KEY: Final = MappingProxyType(
    {
        "Return": "ENTER",
        "Escape": "ESC",
        "BackSpace": "BACKSPACE",
        "Tab": "TAB",
        "space": "SPACE",
        "Delete": "DELETE",
        "Home": "HOME",
        "End": "END",
        "Page_Up": "PAGEUP",
        "Page_Down": "PAGEDOWN",
        "Up": "ARROWUP",
        "Down": "ARROWDOWN",
        "Left": "ARROWLEFT",
        "Right": "ARROWRIGHT",
        "ctrl": "CTRL",
        "alt": "ALT",
        "shift": "SHIFT",
        "super": "CMD",
    }
)
_XDOTOOL_KEY_BY_OPENAI_KEY: Final = MappingProxyType(
    {
        **{openai_key: xdotool_key for xdotool_key, openai_key in _OPENAI_KEY_BY_XDOTOOL_KEY.items()},
        "ENTER": "Return",
        "ESCAPE": "Escape",
        "CONTROL": "ctrl",
        "OPTION": "alt",
        "META": "super",
        "SUPER": "super",
        "WIN": "super",
    }
)
_ACTION_ADAPTER: Final[TypeAdapter[Action]] = TypeAdapter(Action)


class _ClaudeMemberInput(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    coordinate: tuple[int, int] | None = None
    start_coordinate: tuple[int, int] | None = None
    text: str | None = None
    scroll_direction: Literal["up", "down", "left", "right"] | None = None
    scroll_amount: int | None = None
    action: str | None = None


def claude_tools_for_openai_hosted_tools(
    tools: Sequence[Mapping[str, object]], drop_params: bool, computer_use_tool_type: str | None
) -> tuple[Mapping[str, object], ...]:
    return tuple(_claude_tool_for(tool, drop_params, computer_use_tool_type) for tool in tools)


def _claude_tool_for(
    tool: Mapping[str, object], drop_params: bool, computer_use_tool_type: str | None
) -> Mapping[str, object]:
    match tool.get("type"), computer_use_tool_type:
        case "computer_use_preview", None:
            return {
                "type": CLAUDE_COMPUTER_TOOLSET_TYPE,
                "configs": {member: {"enabled": False} for member in COMPUTER_MEMBERS_WITHOUT_AN_OPENAI_ACTION},
            }
        case "computer_use_preview", str() as tool_type:
            return {
                "type": tool_type,
                "name": COMPUTER_TOOLSET_NAME,
                "display_width_px": tool.get("display_width"),
                "display_height_px": tool.get("display_height"),
            }
        case "code_interpreter", _:
            return _claude_code_execution_tool(_container_settings_claude_lacks(tool.get("container")), drop_params)
        case _:
            return tool


def _claude_code_execution_tool(settings_claude_lacks: tuple[str, ...], drop_params: bool) -> Mapping[str, object]:
    named_settings: Final = ", ".join(f"`{setting}`" for setting in settings_claude_lacks)
    if settings_claude_lacks and not drop_params:
        raise UnsupportedParamsError(
            message=(
                f"The `code_interpreter` tool's {named_settings} has no equivalent in Claude's code execution tool. "
                f"To drop it and keep code execution, {_DROP_PARAMS_HINT}"
            ),
            status_code=400,
        )
    if settings_claude_lacks:
        verbose_logger.warning(
            "Dropping the `code_interpreter` tool's %s (drop_params=True) because Claude's code execution tool "
            "has no equivalent of it.",
            named_settings,
        )
    return {"type": CLAUDE_CODE_EXECUTION_TOOL_TYPE, "name": "code_execution"}


def claude_container_named(container: object, drop_params: bool) -> str | None:
    if not isinstance(container, str) or not container:
        return None
    if not ResponsesAPIRequestUtils.decode_container_id_to_original(container).startswith(OPENAI_CONTAINER_ID_PREFIX):
        return container
    if not drop_params:
        raise UnsupportedParamsError(
            message=(
                "The `code_interpreter` tool names an OpenAI container, and Claude cannot run code in it. "
                f"To drop it and run in a new Claude container, {_DROP_PARAMS_HINT}"
            ),
            status_code=400,
        )
    verbose_logger.warning(
        "Dropping the `code_interpreter` tool's OpenAI container (drop_params=True) because Claude cannot run code "
        "in it."
    )
    return None


def _container_settings_claude_lacks(container: object) -> tuple[str, ...]:
    if container is None or isinstance(container, str):
        return ()
    settings: Final = as_str_mapping(container)
    if settings is None or settings.get("type") != "auto":
        return ("container",)
    return tuple(
        f"container.{key}"
        for key, value in settings.items()
        if key != "type" and not _claude_matches_container_setting(key, value)
    )


def _claude_matches_container_setting(key: str, value: object) -> bool:
    match key, value:
        case ("file_ids", [] | None) | ("memory_limit", None) | ("network_policy", {"type": "disabled"} | None):
            return True
        case _:
            return False


def routed_base_model(request_kwargs: Mapping[str, object]) -> object:
    base_model: Final = request_kwargs.get("base_model")
    if base_model:
        return base_model
    model_info: Final = routed_model_info(request_kwargs.get("model_info"))
    return None if model_info is None else model_info.get("base_model")


def claude_computer_use_tool_type(model: str, base_model: object) -> str | None:
    return AnthropicModelInfo.computer_use_tool_type(model) or (
        AnthropicModelInfo.computer_use_tool_type(base_model) if isinstance(base_model, str) else None
    )


def requests_openai_computer_use(tools: object) -> bool:
    return any(message_field(tool, "type") == "computer_use_preview" for tool in parts_of(tools))


def requests_openai_code_interpreter(tools: object) -> bool:
    return any(message_field(tool, "type") == "code_interpreter" for tool in parts_of(tools))


def claude_tool_calls_to_replay(builds_anthropic_request: bool, tools: object) -> frozenset[ClaudeHostedToolCall]:
    if not builds_anthropic_request:
        return frozenset()
    replayed_computer_calls: Final[frozenset[ClaudeHostedToolCall]] = (
        frozenset({"computer_call"}) if _declares_claude_computer_tool(tools) else frozenset()
    )
    replayed_code_calls: Final[frozenset[ClaudeHostedToolCall]] = (
        frozenset({"code_interpreter_call"}) if _runs_claude_code_execution(tools) else frozenset()
    )
    return replayed_computer_calls | replayed_code_calls


def _declares_claude_computer_tool(tools: object) -> bool:
    return any(
        message_field(tool, "type") == CLAUDE_COMPUTER_TOOLSET_TYPE or _is_native_computer_tool(tool)
        for tool in parts_of(tools)
    )


def is_computer_member_call(tool_call: object) -> bool:
    match (
        message_field(tool_call, "provider_specific_fields"),
        message_field(message_field(tool_call, "function"), "name"),
    ):
        case ({"toolset_name": "computer"}, _) | (_, "computer"):
            return True
        case _:
            return False


def openai_computer_call_for(
    tool_call: ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall, computer_use_requested: bool
) -> ResponseComputerToolCall | None:
    if (
        not computer_use_requested
        or not isinstance(tool_call, ChatCompletionMessageToolCall)
        or not is_computer_member_call(tool_call)
    ):
        return None
    return openai_computer_call(
        tool_call.id or "",
        tool_call.function.name or "",
        serialize_tool_call_arguments(tool_call.function.get("arguments")),
        "completed",
    )


def stored_claude_reply_to_replay(
    message: Message,
    computer_use_requested: bool,
    replayed_claude_tool_calls: frozenset[ClaudeHostedToolCall],
    replays_to_claude: bool = False,
) -> Message | None:
    tool_calls: Final = message.tool_calls or []
    if "computer_call" in replayed_claude_tool_calls or not tool_calls:
        return message
    kept: Final = [
        kept_call
        for tool_call in tool_calls
        if (kept_call := _tool_call_for_other_models(tool_call, computer_use_requested, replays_to_claude)) is not None
    ]
    if not kept and not message.content and "code_interpreter_call" not in replayed_claude_tool_calls:
        return None
    return message.model_copy(update={"tool_calls": kept or None})


def _tool_call_for_other_models(
    tool_call: ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall,
    computer_use_requested: bool,
    keeps_caller: bool,
) -> ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall | None:
    if not isinstance(tool_call, ChatCompletionMessageToolCall):
        return tool_call
    if openai_computer_call_for(tool_call, computer_use_requested) is not None:
        return None
    if keeps_caller or message_field(tool_call, "caller") is None:
        return tool_call
    return ChatCompletionMessageToolCall(
        function=tool_call.function,
        id=tool_call.id,
        type=tool_call.type,
        **(as_str_mapping(tool_call.model_dump(exclude={"caller", "function", "id", "type"})) or {}),
    )


def _runs_claude_code_execution(tools: object) -> bool:
    return any(
        isinstance(tool_type := message_field(tool, "type"), str) and tool_type.startswith("code_execution_")
        for tool in parts_of(tools)
    )


def latest_claude_container(messages: Sequence[object]) -> str | None:
    return next(filter(None, map(_claude_container_id, reversed(messages))), None)


def _claude_container_id(message: object) -> str | None:
    container: Final = message_field(message_field(message, "provider_specific_fields"), "container")
    container_id: Final = message_field(container, "id")
    return container_id if isinstance(container_id, str) and container_id else None


def is_claude_code_execution_use(call_id: str, tool_name: str) -> bool:
    return call_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX) and tool_name in CLAUDE_CODE_EXECUTION_TOOL_NAMES


def claude_code_execution_step_code(arguments: str) -> str | None:
    tool_input: Final = loads_json_object(arguments)
    return None if tool_input is None else claude_code_execution_code(tool_input)


def claude_code_step_message(item: Mapping[str, object]) -> ChatCompletionResponseMessage | None:
    try:
        step: Final = OutputCodeInterpreterCall.model_validate(
            {"code": None, "container_id": None, "outputs": None, **item}
        )
    except ValidationError:
        return None
    if not step.id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX):
        return None
    stdout, _, stderr = "".join(output.logs for output in step.outputs or ()).partition(
        CLAUDE_CODE_EXECUTION_STDERR_MARK
    )
    server_tool_calls: Final = (
        [
            ChatCompletionAssistantToolCall(
                id=step.id,
                type="function",
                function=ChatCompletionToolCallFunctionChunk(
                    name="bash_code_execution", arguments=json.dumps({"command": step.code})
                ),
            )
        ]
        if step.code
        else []
    )
    tool_results: Final = (
        [
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": step.id,
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": stdout,
                    "stderr": stderr,
                    "return_code": 0,
                    "content": [],
                },
            }
        ]
        if step.status == "completed"
        else []
    )
    return ChatCompletionResponseMessage(
        role="assistant",
        content=None,
        provider_specific_fields={"server_tool_calls": server_tool_calls, "tool_results": tool_results},
    )


def openai_computer_call(
    call_id: str, member: str, arguments: str, status: Literal["in_progress", "completed"]
) -> ResponseComputerToolCall | None:
    try:
        member_input: Final = _ClaudeMemberInput.model_validate_json(arguments or "{}")
    except ValidationError:
        return None
    action: Final = openai_computer_action(
        member_input.action or "" if member == COMPUTER_TOOLSET_NAME else member, member_input
    )
    if action is None:
        return None
    return ResponseComputerToolCall(
        id=f"{_COMPUTER_CALL_ITEM_ID_PREFIX}{call_id}",
        call_id=call_id,
        action=action,
        pending_safety_checks=[],
        status=status,
        type="computer_call",
    )


def openai_computer_action(member: str, member_input: _ClaudeMemberInput) -> Action | None:
    held_keys: Final = _held_openai_keys(member_input)
    match member, member_input.coordinate, member_input.text:
        case "screenshot", _, _:
            return ActionScreenshot(type="screenshot")
        case "wait", _, _:
            return ActionWait(type="wait")
        case "type", _, str() as text:
            return ActionType(type="type", text=text)
        case "key", _, str() as chord:
            return ActionKeypress(type="keypress", keys=list(_openai_keys(chord)))
        case ("left_click" | "right_click" | "middle_click") as click, (x, y), _:
            return ActionClick(
                type="click", button=_CLICK_BUTTON_BY_MEMBER[click], x=x, y=y, keys=list(held_keys) or None
            )
        case "double_click", (x, y), _:
            return ActionDoubleClick(type="double_click", x=x, y=y, keys=list(held_keys) or None)
        case "mouse_move", (x, y), _:
            return ActionMove(type="move", x=x, y=y)
        case "left_click_drag", (x, y), _:
            return _openai_drag(member_input, x, y)
        case "scroll", (x, y), _:
            return _openai_scroll(x, y, member_input)
        case _:
            return None


def _held_openai_keys(member_input: _ClaudeMemberInput) -> tuple[str, ...]:
    return _openai_keys(member_input.text) if member_input.text else ()


def _openai_keys(chord: str) -> tuple[str, ...]:
    return tuple(_OPENAI_KEY_BY_XDOTOOL_KEY.get(key, key) for key in chord.split("+"))


def _openai_drag(member_input: _ClaudeMemberInput, x: int, y: int) -> ActionDrag | None:
    start: Final = member_input.start_coordinate
    if start is None:
        return None
    return ActionDrag(
        type="drag",
        path=[ActionDragPath(x=start[0], y=start[1]), ActionDragPath(x=x, y=y)],
        keys=list(_held_openai_keys(member_input)) or None,
    )


def _openai_scroll(x: int, y: int, member_input: _ClaudeMemberInput) -> ActionScroll | None:
    if member_input.scroll_direction is None or member_input.scroll_amount is None:
        return None
    step_x, step_y = _SCROLL_VECTOR_BY_DIRECTION[member_input.scroll_direction]
    distance: Final = member_input.scroll_amount * SCROLL_PIXELS_PER_WHEEL_CLICK
    return ActionScroll(
        type="scroll",
        x=x,
        y=y,
        scroll_x=step_x * distance,
        scroll_y=step_y * distance,
        keys=list(_held_openai_keys(member_input)) or None,
    )


def claude_computer_member_call_message(computer_call: Mapping[str, object]) -> ChatCompletionResponseMessage | None:
    member_call: Final = claude_computer_member_call(computer_call.get("action"))
    if isinstance(member_call, UnsupportedParamsError):
        return None
    member, member_input = member_call
    call_id: Final = computer_call.get("call_id") or computer_call.get("id")
    return ChatCompletionResponseMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ChatCompletionToolCallChunk(
                id=call_id if isinstance(call_id, str) else "",
                type="function",
                function=ChatCompletionToolCallFunctionChunk(name=member, arguments=json.dumps(member_input)),
                index=0,
                provider_specific_fields={"toolset_name": COMPUTER_TOOLSET_NAME},
            )
        ],
    )


def with_computer_calls_as_declared(completion_request: Mapping[str, object]) -> Mapping[str, object]:
    tools: Final = parts_of(completion_request.get("tools"))
    if any(map(_is_native_computer_tool, tools)):
        return _with_computer_calls_rewritten(completion_request, _is_toolset_computer_call, _native_computer_call)
    if any(map(_is_computer_toolset, tools)) and not any(map(_is_function_named_computer, tools)):
        return _with_computer_calls_rewritten(completion_request, _is_native_computer_call, _toolset_computer_call)
    return completion_request


def _with_computer_calls_rewritten(
    completion_request: Mapping[str, object],
    needs_rewrite: Callable[[object], bool],
    rewritten: Callable[[object], object],
) -> Mapping[str, object]:
    return {
        **completion_request,
        "messages": [
            _with_rewritten_calls(message, needs_rewrite, rewritten)
            for message in parts_of(completion_request.get("messages"))
        ],
    }


def _with_rewritten_calls(
    message: object, needs_rewrite: Callable[[object], bool], rewritten: Callable[[object], object]
) -> object:
    tool_calls: Final = parts_of(message_field(message, "tool_calls"))
    fields: Final = _fields(message) if any(map(needs_rewrite, tool_calls)) else None
    if fields is None:
        return message
    return {**fields, "tool_calls": [rewritten(tool_call) for tool_call in tool_calls]}


def _is_computer_toolset(tool: object) -> bool:
    return message_field(tool, "type") == CLAUDE_COMPUTER_TOOLSET_TYPE


def _is_function_named_computer(tool: object) -> bool:
    return message_field(message_field(tool, "function"), "name") == COMPUTER_TOOLSET_NAME


def _is_native_computer_call(tool_call: object) -> bool:
    return _native_computer_action(tool_call) is not None


def _native_computer_action(tool_call: object) -> tuple[str, Mapping[str, object]] | None:
    function: Final = message_field(tool_call, "function")
    arguments: Final = message_field(function, "arguments")
    if (
        _is_toolset_computer_call(tool_call)
        or message_field(function, "name") != COMPUTER_TOOLSET_NAME
        or not isinstance(arguments, str)
    ):
        return None
    match loads_json_object(arguments):
        case {"action": str() as action, **member_input} if action in _COMPUTER_MEMBERS:
            return action, member_input
        case _:
            return None


def _toolset_computer_call(tool_call: object) -> object:
    fields: Final = _fields(tool_call)
    native_action: Final = _native_computer_action(tool_call)
    if fields is None or native_action is None:
        return tool_call
    member, member_input = native_action
    return {
        **fields,
        "function": {"name": member, "arguments": json.dumps(member_input)},
        "provider_specific_fields": {
            **(as_str_mapping(fields.get("provider_specific_fields")) or {}),
            "toolset_name": COMPUTER_TOOLSET_NAME,
        },
    }


def _is_native_computer_tool(tool: object) -> bool:
    tool_type: Final = message_field(tool, "type")
    return (
        isinstance(tool_type, str)
        and tool_type != CLAUDE_COMPUTER_TOOLSET_TYPE
        and tool_type.startswith("computer_")
        and message_field(tool, "name") == COMPUTER_TOOLSET_NAME
    )


def _fields(value: object) -> Mapping[str, object] | None:
    return as_str_mapping(value.model_dump() if isinstance(value, BaseModel) else value)


def _is_toolset_computer_call(tool_call: object) -> bool:
    toolset_name: Final = message_field(message_field(tool_call, "provider_specific_fields"), "toolset_name")
    return toolset_name == COMPUTER_TOOLSET_NAME


def _native_computer_call(tool_call: object) -> object:
    match _fields(tool_call):
        case {
            "provider_specific_fields": {"toolset_name": "computer"},
            "function": {"name": str() as member, "arguments": str() as arguments},
        } as fields:
            return {
                **{key: value for key, value in fields.items() if key != "provider_specific_fields"},
                "function": {
                    "name": COMPUTER_TOOLSET_NAME,
                    "arguments": json.dumps({"action": member, **(loads_json_object(arguments) or {})}),
                },
            }
        case _:
            return tool_call


def first_unrunnable_computer_call(input: str | Sequence[object]) -> UnsupportedParamsError | None:
    if isinstance(input, str):
        return None
    return next((error for error in map(_unrunnable_computer_call, input) if error is not None), None)


def _unrunnable_computer_call(item: object) -> UnsupportedParamsError | None:
    if message_field(item, "type") != "computer_call":
        return None
    member_call: Final = claude_computer_member_call(message_field(item, "action"))
    return member_call if isinstance(member_call, UnsupportedParamsError) else None


def claude_computer_member_call(action: object) -> tuple[str, Mapping[str, object]] | UnsupportedParamsError:
    try:
        parsed: Final = _ACTION_ADAPTER.validate_python(action)
    except ValidationError as error:
        return UnsupportedParamsError(
            message=f"A `computer_call` input item has no valid `action`: {error}", status_code=400
        )
    member_call: Final = _claude_member_call_for(parsed)
    if member_call is None:
        return UnsupportedParamsError(
            message=f"The `computer_call` action {parsed.model_dump_json()} has no equivalent in Claude's computer use.",
            status_code=400,
        )
    return member_call


def _claude_member_call_for(action: Action) -> tuple[str, Mapping[str, object]] | None:
    match action:
        case ActionScreenshot():
            return "screenshot", {}
        case ActionWait():
            return "wait", {"duration": REPLAYED_WAIT_SECONDS}
        case ActionType(text=text):
            return "type", {"text": text}
        case ActionKeypress(keys=keys):
            return "key", {"text": _xdotool_chord(keys)}
        case ActionClick(button=button, x=x, y=y, keys=keys):
            return _claude_click(_CLICK_MEMBER_BY_BUTTON.get(button), x, y, keys)
        case ActionDoubleClick(x=x, y=y, keys=keys):
            return "double_click", {"coordinate": [x, y], **_claude_held_keys(keys)}
        case ActionMove(x=x, y=y):
            return "mouse_move", {"coordinate": [x, y]}
        case ActionScroll(x=x, y=y, scroll_x=scroll_x, scroll_y=scroll_y, keys=keys):
            return "scroll", {"coordinate": [x, y], **_claude_scroll(scroll_x, scroll_y), **_claude_held_keys(keys)}
        case ActionDrag(path=[start, *_, end], keys=keys):
            return "left_click_drag", {
                "start_coordinate": [start.x, start.y],
                "coordinate": [end.x, end.y],
                **_claude_held_keys(keys),
            }
        case _:
            return None


def _claude_click(
    member: str | None, x: int, y: int, keys: Sequence[str] | None
) -> tuple[str, Mapping[str, object]] | None:
    if member is None:
        return None
    return member, {"coordinate": [x, y], **_claude_held_keys(keys)}


def _claude_held_keys(keys: Sequence[str] | None) -> Mapping[str, object]:
    return {"text": _xdotool_chord(keys)} if keys else {}


def _xdotool_chord(keys: Sequence[str]) -> str:
    return "+".join(_XDOTOOL_KEY_BY_OPENAI_KEY.get(key.upper(), key) for key in keys)


def _claude_scroll(scroll_x: int, scroll_y: int) -> Mapping[str, object]:
    vertical: Final = abs(scroll_y) >= abs(scroll_x)
    distance: Final = scroll_y if vertical else scroll_x
    forward_direction: Final = "down" if vertical else "right"
    backward_direction: Final = "up" if vertical else "left"
    return {
        "scroll_direction": forward_direction if distance >= 0 else backward_direction,
        "scroll_amount": max(1, round(abs(distance) / SCROLL_PIXELS_PER_WHEEL_CLICK)),
    }


HostedToolTextPath: TypeAlias = tuple[str | int, ...]


def hosted_tool_call_text_paths(item: object) -> tuple[HostedToolTextPath, ...]:
    match message_field(item, "type"):
        case "computer_call":
            return (*_text_path_if_set(item, ("action", "text")), *_listed_text_paths(item, "actions", "text"))
        case "code_interpreter_call":
            return (*_text_path_if_set(item, ("code",)), *_listed_text_paths(item, "outputs", "logs"))
        case _:
            return ()


def hosted_tool_call_texts(item: object) -> tuple[str, ...]:
    return tuple(str(hosted_tool_call_value_at(item, path)) for path in hosted_tool_call_text_paths(item))


_PAST_THE_LAST_ENTRY: Final = object()


def hosted_tool_call_value_at(item: object, path: HostedToolTextPath) -> object:
    found: Final = reduce(_value_under, path, item)
    return None if found is _PAST_THE_LAST_ENTRY else found


def _value_under(value: object, key: str | int) -> object:
    if value is _PAST_THE_LAST_ENTRY:
        return value
    if isinstance(key, str):
        return message_field(value, key)
    entries: Final = parts_of(value)
    return entries[key] if key < len(entries) else _PAST_THE_LAST_ENTRY


def with_hosted_tool_call_texts(item: Mapping[str, object], texts: Sequence[str]) -> Mapping[str, object] | None:
    paths: Final = hosted_tool_call_text_paths(item)
    if len(paths) != len(texts):
        return None
    return as_str_mapping(
        reduce(lambda rebuilt, change: _with_value_at(rebuilt, change[0], change[1]), zip(paths, texts), item)
    )


def _text_path_if_set(item: object, path: HostedToolTextPath) -> tuple[HostedToolTextPath, ...]:
    value: Final = hosted_tool_call_value_at(item, path)
    return (path,) if isinstance(value, str) and value else ()


def _listed_text_paths(item: object, list_field: str, text_field: str) -> tuple[HostedToolTextPath, ...]:
    return tuple(
        chain.from_iterable(
            _text_path_if_set(item, (list_field, index, text_field))
            for index in range(len(parts_of(message_field(item, list_field))))
        )
    )


def _with_value_at(value: object, path: HostedToolTextPath, new_value: str) -> object:
    containers: Final = tuple(reduce(_child_to_rewrite, path[:depth], value) for depth in range(len(path)))
    return reduce(
        lambda rewritten, step: _with_child(step[0], step[1], rewritten),
        reversed(tuple(zip(containers, path))),
        new_value,
    )


def _child_to_rewrite(value: object, key: str | int) -> object:
    return (_fields(value) or {}).get(key) if isinstance(key, str) else parts_of(value)[key]


def _with_child(container: object, key: str | int, child: object) -> object:
    if isinstance(key, str):
        return {**(_fields(container) or {}), key: child}
    entries: Final = parts_of(container)
    return [*entries[:key], child, *entries[key + 1 :]]
