import builtins
import itertools
import json
import shlex
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, Optional, TypeAlias, Union

from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
from openai.types.responses.response_function_web_search import (
    Action,
    ActionOpenPage,
    ActionSearch,
    ActionSearchSource,
    ResponseFunctionWebSearch,
)
from openai.types.responses.response_output_refusal import ResponseOutputRefusal
from pydantic import ConfigDict, Field, PrivateAttr, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject, LiteLLMBaseModel

Phase = Literal["commentary", "final_answer"] | None


class GenericResponseOutputItemContentAnnotation(BaseLiteLLMOpenAIResponseObject):
    """Annotation for content in a message"""

    type: str | None
    start_index: int | None
    end_index: int | None
    url: str | None
    title: str | None


class OutputText(BaseLiteLLMOpenAIResponseObject):
    """Text output content from an assistant message"""

    type: str | None  # "output_text"
    text: str | None
    annotations: list[GenericResponseOutputItemContentAnnotation] | None


class OutputFunctionToolCall(BaseLiteLLMOpenAIResponseObject):
    """A tool call to run a function"""

    arguments: str | None
    call_id: str | None
    name: str | None
    type: str | None  # "function_call"
    id: str | None
    status: Literal["in_progress", "completed", "incomplete"]
    phase: Phase = None


HOSTED_WEB_TOOL_NAMES: Final = frozenset({"web_search", "web_fetch"})


def _web_search_action(tool_input: object, content: object) -> ActionSearch:
    query: Final = tool_input.get("query", "") if isinstance(tool_input, Mapping) else ""
    result_items: Final = content if isinstance(content, Sequence) and not isinstance(content, (str, bytes)) else ()
    sources: Final = [
        ActionSearchSource(type="url", url=url)
        for item in result_items
        if isinstance(item, Mapping)
        and item.get("type") == "web_search_result"
        and isinstance((url := item.get("url")), str)
    ]
    return ActionSearch(
        type="search",
        query=query if isinstance(query, str) else "",
        queries=[query] if isinstance(query, str) and query else [],
        sources=sources,
    )


def _web_fetch_action(tool_input: object) -> ActionOpenPage:
    match tool_input:
        case {"url": str() as url}:
            return ActionOpenPage(type="open_page", url=url)
        case _:
            return ActionOpenPage(type="open_page", url=None)


def _result_content(result: object) -> object:
    match result:
        case {"content": object() as content}:
            return content
        case _:
            return None


def _is_tool_result_error(content: object, tool_name: str) -> bool:
    match content:
        case {"type": str() as content_type}:
            return content_type == f"{tool_name}_tool_result_error"
        case _:
            return False


WEB_SEARCH_CALL_ID_PREFIX: Final = "ws_"


def build_web_search_call(
    tool_id: str,
    tool_input: object,
    result: object,
    status: Literal["in_progress", "searching", "completed", "failed"] | None = None,
    tool_name: str = "web_search",
) -> ResponseFunctionWebSearch:
    content: Final = _result_content(result)
    return ResponseFunctionWebSearch(
        id=f"{WEB_SEARCH_CALL_ID_PREFIX}{tool_id}",
        type="web_search_call",
        status=status or ("failed" if _is_tool_result_error(content, tool_name) else "completed"),
        action=_web_fetch_action(tool_input) if tool_name == "web_fetch" else _web_search_action(tool_input, content),
    )


_REQUEST_INPUT_ITEMS: Final = TypeAdapter(list[object])


def _requested_web_search_action(request_input: object, call_id: str) -> Action | None:
    try:
        items: Final = _REQUEST_INPUT_ITEMS.validate_python(request_input)
    except ValidationError:
        return None
    for item in items:
        match item:
            case {"type": "web_search_call", "id": str() as item_id} if item_id == call_id:
                try:
                    return ResponseFunctionWebSearch.model_validate(item).action
                except ValidationError:
                    continue
            case _:
                continue
    return None


def with_requested_web_search_action(
    call: ResponseFunctionWebSearch, request_input: object, earlier_searches: Sequence[Mapping[str, object]] = ()
) -> ResponseFunctionWebSearch:
    """
    Anthropic can return a hosted search's result one response after its
    ``server_tool_use``, so the call built from that result alone has no query or
    url. The earlier ``web_search_call`` still has them, replayed in the request
    or kept in the turns a ``previous_response_id`` loaded.
    """
    match (
        call.action,
        (
            _requested_web_search_action(request_input, call.id)
            or _requested_web_search_action(earlier_searches, call.id)
        ),
    ):
        case ActionSearch(query="") as action, ActionSearch(query=query, queries=queries) if query:
            return call.model_copy(update={"action": action.model_copy(update={"query": query, "queries": queries})})
        case ActionOpenPage(url=None) as action, ActionOpenPage(url=str() as url):
            return call.model_copy(update={"action": action.model_copy(update={"url": url})})
        case _:
            return call


def web_search_call_tool_id(call_id: str) -> str | None:
    tool_id: Final = call_id.removeprefix(WEB_SEARCH_CALL_ID_PREFIX)
    return None if tool_id == call_id else tool_id


_HOSTED_WEB_TOOL_ARGUMENTS: Final = TypeAdapter(dict[str, object])


def hosted_web_tool_call(action: object) -> tuple[str, str] | None:
    match action:
        case ActionSearch(query=str() as query):
            return "web_search", json.dumps({"query": query})
        case ActionOpenPage(url=str() as url):
            return "web_fetch", json.dumps({"url": url})
        case _:
            return None


def _decoded_hosted_web_tool_arguments(arguments: str) -> Mapping[str, object]:
    try:
        return _HOSTED_WEB_TOOL_ARGUMENTS.validate_json(arguments)
    except ValidationError:
        return {}


def with_hosted_web_tool_arguments(action: Action, arguments: str) -> Action:
    match action, _decoded_hosted_web_tool_arguments(arguments):
        case ActionSearch(), {"query": str() as query}:
            return action.model_copy(update={"query": query, "queries": [query] if query else []})
        case ActionSearch(), _:
            return action.model_copy(update={"query": "", "queries": []})
        case ActionOpenPage(), {"url": str() as url}:
            return action.model_copy(update={"url": url})
        case ActionOpenPage(), _:
            return action.model_copy(update={"url": None})
        case _:
            return action


class OutputImageGenerationCall(BaseLiteLLMOpenAIResponseObject):
    """An image generation call output"""

    type: Literal["image_generation_call"]
    id: str
    status: Literal["in_progress", "completed", "incomplete", "failed"]
    result: str | None  # Base64 encoded image data (without data:image prefix)


class OutputCodeInterpreterCallLog(BaseLiteLLMOpenAIResponseObject):
    """Log output from a code interpreter call"""

    type: Literal["logs"]
    logs: str


class OutputCodeInterpreterCall(BaseLiteLLMOpenAIResponseObject):
    """A code interpreter / code execution call output"""

    type: Literal["code_interpreter_call"]
    id: str
    code: str | None
    container_id: str | None
    status: Literal["in_progress", "completed", "incomplete", "failed"]
    outputs: list[OutputCodeInterpreterCallLog] | None


CLAUDE_CODE_EXECUTION_RESULT_TYPES: Final = frozenset(
    {"bash_code_execution_tool_result", "text_editor_code_execution_tool_result"}
)


class _ClaudeFileView(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    command: Literal["view"]
    path: str
    view_range: tuple[int, int] | None = None


class _ClaudeFileCreate(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    command: Literal["create"]
    path: str
    file_text: str


class _ClaudeFileStrReplace(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    command: Literal["str_replace"]
    path: str
    old_str: str
    new_str: str = ""


class _ClaudeShellCommand(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    command: str


_CLAUDE_FILE_EDIT: Final[TypeAdapter[_ClaudeFileView | _ClaudeFileCreate | _ClaudeFileStrReplace]] = TypeAdapter(
    Annotated[_ClaudeFileView | _ClaudeFileCreate | _ClaudeFileStrReplace, Field(discriminator="command")]
)


class _ClaudeFileViewResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    type: Literal["text_editor_code_execution_view_result"]
    content: str


class _ClaudeFileStrReplaceResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    type: Literal["text_editor_code_execution_str_replace_result"]
    lines: tuple[str, ...] = ()


class _ClaudeFileEditError(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    type: Literal["text_editor_code_execution_tool_result_error"]
    error_code: str
    error_message: str | None = None


class _ClaudeShellResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    stdout: str | None = None
    stderr: str | None = None


_ClaudeCodeExecutionResult: TypeAlias = (
    _ClaudeFileViewResult | _ClaudeFileStrReplaceResult | _ClaudeFileEditError | _ClaudeShellResult
)
_CLAUDE_CODE_EXECUTION_RESULT: Final[TypeAdapter[_ClaudeCodeExecutionResult]] = TypeAdapter(
    Annotated[_ClaudeCodeExecutionResult, Field(union_mode="left_to_right")]
)


def claude_code_execution_code(tool_input: object) -> str:
    try:
        file_edit: Final = _CLAUDE_FILE_EDIT.validate_python(tool_input)
    except ValidationError:
        return _claude_shell_command(tool_input)
    path: Final = shlex.quote(file_edit.path)
    match file_edit:
        case _ClaudeFileView(view_range=view_range):
            return _file_view_command(path, view_range)
        case _ClaudeFileCreate(file_text=file_text) if not file_text.endswith("\n"):
            return f"printf %s {shlex.quote(file_text)} > {path}"
        case _ClaudeFileCreate(file_text=file_text):
            delimiter: Final = _heredoc_delimiter(file_text)
            return f"cat > {path} <<'{delimiter}'\n{file_text}{delimiter}"
        case _ClaudeFileStrReplace(old_str=old_str, new_str=new_str):
            return (
                "python3 - <<'EOF'\n"
                "from pathlib import Path\n"
                f"path = Path({file_edit.path!r})\n"
                f"path.write_text(path.read_text().replace({old_str!r}, {new_str!r}, 1))\n"
                "EOF"
            )


def _file_view_command(path: str, view_range: tuple[int, int] | None) -> str:
    if view_range is None:
        return f"cat {path}"
    start, end = view_range
    return f"sed -n '{start},{'$' if end == -1 else end}p' {path}"


def _claude_shell_command(tool_input: object) -> str:
    try:
        return _ClaudeShellCommand.model_validate(tool_input).command
    except ValidationError:
        return ""


def _heredoc_delimiter(text: str) -> str:
    lines: Final = frozenset(text.splitlines())
    return next(delimiter for delimiter in (f"EOF{'_' * n}" for n in itertools.count()) if delimiter not in lines)


CLAUDE_CODE_EXECUTION_STDERR_MARK: Final = "STDERR: "


def build_code_interpreter_log_outputs(
    content: object,
) -> list[OutputCodeInterpreterCallLog] | None:
    """Convert the result of one of Claude's code execution steps to log outputs.

    Shared by streaming (handler.py) and non-streaming (transformation.py) paths.
    """
    logs: Final = _claude_code_execution_logs(content)
    return [OutputCodeInterpreterCallLog(type="logs", logs=logs)] if logs else None


def _claude_code_execution_logs(content: object) -> str:
    try:
        result: Final = _CLAUDE_CODE_EXECUTION_RESULT.validate_python(content)
    except ValidationError:
        return ""
    match result:
        case _ClaudeFileViewResult(content=file_content):
            return file_content
        case _ClaudeFileStrReplaceResult(lines=lines):
            return "\n".join(lines)
        case _ClaudeFileEditError(error_code=error_code, error_message=error_message):
            return f"Error: {error_code}: {error_message}" if error_message else f"Error: {error_code}"
        case _ClaudeShellResult(stdout=stdout, stderr=stderr):
            return f"{stdout or ''}{f'{CLAUDE_CODE_EXECUTION_STDERR_MARK}{stderr}' if stderr else ''}"


class CustomToolCallOutputItem(BaseLiteLLMOpenAIResponseObject):
    """A custom/freeform tool call output item (e.g. apply_patch).

    Mirrors the ``custom_tool_call`` variant of OpenAI's Responses API output.
    Unlike ``OutputFunctionToolCall`` which uses ``arguments`` (JSON string),
    this uses ``input`` (raw string) for the tool payload.
    """

    type: Literal["custom_tool_call"]
    call_id: str
    id: str | None = None
    name: str
    input: str
    status: Literal["in_progress", "completed", "incomplete"] | None = None


class OutputToolSearchCall(BaseLiteLLMOpenAIResponseObject):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    id: str
    arguments: object
    call_id: str | None = None
    execution: Literal["server", "client"]
    status: Literal["in_progress", "completed", "incomplete"]
    type: Literal["tool_search_call"]


class OutputToolSearchOutput(BaseLiteLLMOpenAIResponseObject):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    id: str
    call_id: str | None = None
    execution: Literal["server", "client"]
    status: Literal["in_progress", "completed", "incomplete"]
    tools: tuple[Mapping[str, object], ...] = ()
    type: Literal["tool_search_output"]


class GenericResponseOutputItem(BaseLiteLLMOpenAIResponseObject):
    """
    Generic response API output item

    """

    type: str  # "message"
    id: str
    status: str  # "completed", "in_progress", etc.
    role: str  # "assistant", "user", etc.
    content: list[OutputText | ResponseOutputRefusal]
    phase: Phase = None


class DeleteResponseResult(BaseLiteLLMOpenAIResponseObject):
    """
    Result of a delete response request

    {
        "id": "resp_6786a1bec27481909a17d673315b29f6",
        "object": "response",
        "deleted": true
    }
    """

    id: str | None
    object: str | None
    deleted: bool | None

    # Define private attributes using PrivateAttr
    _hidden_params: dict[str, builtins.object] = PrivateAttr(default_factory=dict)

    @property
    def hidden_params(self) -> dict[str, builtins.object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, builtins.object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params


class DecodedResponseId(TypedDict, total=False):
    """Structure representing a decoded response ID"""

    custom_llm_provider: str | None
    model_id: str | None
    response_id: str
