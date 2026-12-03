import builtins
from collections.abc import Mapping, Sequence
from typing import Final, Literal, Optional, Union

from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
from openai.types.responses.response_function_web_search import ActionSearchSource, ResponseFunctionWebSearch
from pydantic import BaseModel, ConfigDict, PrivateAttr, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject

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


def build_web_search_call(
    tool_id: str,
    tool_input: object,
    result: object,
    status: Literal["in_progress", "searching", "completed", "failed"] | None = None,
) -> ResponseFunctionWebSearch:
    query: Final = tool_input.get("query", "") if isinstance(tool_input, Mapping) else ""
    content: Final = result.get("content") if isinstance(result, Mapping) else None
    result_items: Final = content if isinstance(content, Sequence) and not isinstance(content, (str, bytes)) else ()
    sources: Final = [
        ActionSearchSource(type="url", url=url)
        for item in result_items
        if isinstance(item, Mapping)
        and item.get("type") == "web_search_result"
        and isinstance((url := item.get("url")), str)
    ]
    failed: Final = isinstance(content, Mapping) and content.get("type") == "web_search_tool_result_error"
    return ResponseFunctionWebSearch(
        id=f"ws_{tool_id}",
        type="web_search_call",
        status=status or ("failed" if failed else "completed"),
        action={
            "type": "search",
            "query": query if isinstance(query, str) else "",
            "queries": [query] if isinstance(query, str) and query else [],
            "sources": sources,
        },
    )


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


CODE_RUN_STDERR_PREFIX: Final = "STDERR: "
CODE_RUN_EXIT_CODE_PREFIX: Final = "Exit code: "
CODE_RUN_FILES_PREFIX: Final = "Files: "
CODE_RUN_ERROR_PREFIX: Final = "Error: "


class _ClaudeCodeRunFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    file_id: str


class _ClaudeCodeRunResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["bash_code_execution_result"] = "bash_code_execution_result"
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0
    content: tuple[_ClaudeCodeRunFile, ...] = ()


class _ClaudeCodeRunError(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["bash_code_execution_tool_result_error"]
    error_code: str


_CLAUDE_CODE_RUN_CONTENT: Final[TypeAdapter[_ClaudeCodeRunError | _ClaudeCodeRunResult]] = TypeAdapter(
    _ClaudeCodeRunError | _ClaudeCodeRunResult
)


def _claude_code_run_content(content: object) -> _ClaudeCodeRunResult | _ClaudeCodeRunError | None:
    try:
        return _CLAUDE_CODE_RUN_CONTENT.validate_python(content)
    except ValidationError:
        return None


def _code_run_logs(content: _ClaudeCodeRunResult | _ClaudeCodeRunError | None) -> tuple[str, ...]:
    match content:
        case None:
            return ()
        case _ClaudeCodeRunError(error_code=error_code):
            return (f"{CODE_RUN_ERROR_PREFIX}{error_code}",)
        case _ClaudeCodeRunResult(stdout=stdout, stderr="", return_code=0, content=()):
            return (stdout,) if stdout else ()
        case _ClaudeCodeRunResult(stdout=stdout, stderr=stderr, return_code=return_code, content=files):
            listed: Final = (f"{CODE_RUN_FILES_PREFIX}{' '.join(file.file_id for file in files)}",) if files else ()
            return (stdout, f"{CODE_RUN_STDERR_PREFIX}{stderr}", f"{CODE_RUN_EXIT_CODE_PREFIX}{return_code}", *listed)


def build_code_interpreter_call(
    call_id: str,
    code: str,
    container_id: str | None,
    result_content: object,
) -> OutputCodeInterpreterCall:
    content: Final = _claude_code_run_content(result_content)
    return OutputCodeInterpreterCall(
        type="code_interpreter_call",
        id=call_id,
        code=code,
        container_id=container_id,
        status="failed" if isinstance(content, _ClaudeCodeRunError) else "completed",
        outputs=[OutputCodeInterpreterCallLog(type="logs", logs=entry) for entry in _code_run_logs(content)] or None,
    )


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
    content: list[OutputText]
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
    _hidden_params: dict = PrivateAttr(default_factory=dict)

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
