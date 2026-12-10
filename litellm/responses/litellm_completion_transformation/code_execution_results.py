import json
import re
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, TypeVar

from openai.types.responses.response_function_tool_call_param import ResponseFunctionToolCallParam
from openai.types.responses.response_input_param import ResponseInputItemParam
from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.types.llms.anthropic import ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import ResponseInputParam
from litellm.types.responses.main import OutputCodeInterpreterCall, OutputCodeInterpreterCallLog

from .tool_search_results import with_server_tool_results

_MessageT = TypeVar("_MessageT")

_BASH_CODE_EXECUTION_TOOL_NAME: Final = "bash_code_execution"
CODE_RUN_STDERR_PREFIX: Final = "STDERR: "
CODE_RUN_EXIT_CODE_PREFIX: Final = "Exit code: "
CODE_RUN_FILES_PREFIX: Final = "Files: "
CODE_RUN_ERROR_PREFIX: Final = "Error: "
_EXIT_CODE: Final = re.compile(rf"{re.escape(CODE_RUN_EXIT_CODE_PREFIX)}(-?\d+)")


class _ClaudeCodeRunFile(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    file_id: str


class _ClaudeCodeRunResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["bash_code_execution_result"] = "bash_code_execution_result"
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0
    content: tuple[_ClaudeCodeRunFile, ...] = ()


class _ClaudeCodeRunError(LiteLLMBaseModel):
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


def _raw_code_run_content(tool_results: object, call_id: str) -> object | None:
    return next(
        (
            message_field(result, "content")
            for result in parts_of(tool_results)
            if message_field(result, "type") == f"{_BASH_CODE_EXECUTION_TOOL_NAME}_tool_result"
            and message_field(result, "tool_use_id") == call_id
        ),
        None,
    )


def with_claude_code_run_detail(call: OutputCodeInterpreterCall, tool_results: object) -> OutputCodeInterpreterCall:
    raw: Final = _raw_code_run_content(tool_results, call.id)
    if raw is None:
        return call
    content: Final = _claude_code_run_content(raw)
    outputs: Final = [OutputCodeInterpreterCallLog(type="logs", logs=entry) for entry in _code_run_logs(content)]
    return call.model_copy(
        update={
            "status": "failed" if isinstance(content, _ClaudeCodeRunError) else "completed",
            "outputs": outputs or None,
        }
    )


class _ClaudeCodeRun(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    type: Literal["code_interpreter_call"]
    id: str
    code: str | None = None
    status: Literal["in_progress", "completed", "incomplete", "interpreting", "failed"] | None = None
    outputs: tuple[object, ...] | None = None


def _claude_code_run(item: object) -> _ClaudeCodeRun | None:
    if message_field(item, "type") != "code_interpreter_call":
        return None
    try:
        run: Final = _ClaudeCodeRun.model_validate(item)
    except ValidationError:
        return None
    replayable: Final = run.status in (None, "completed", "failed")
    return run if run.id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX) and replayable else None


def holds_claude_code_runs(input: str | ResponseInputParam) -> bool:
    return not isinstance(input, str) and any(_claude_code_run(item) is not None for item in input)


def _logs(run: _ClaudeCodeRun) -> tuple[str, ...]:
    return tuple(
        logs for logs in (message_field(output, "logs") for output in parts_of(run.outputs)) if isinstance(logs, str)
    )


def _command_output(stdout: str, stderr: str, return_code: int, file_ids: Sequence[str]) -> Mapping[str, object]:
    return {
        "type": f"{_BASH_CODE_EXECUTION_TOOL_NAME}_result",
        "stdout": stdout,
        "stderr": stderr,
        "return_code": return_code,
        "content": [{"type": f"{_BASH_CODE_EXECUTION_TOOL_NAME}_output", "file_id": file_id} for file_id in file_ids],
    }


def _detailed_command_output(logs: Sequence[str]) -> Mapping[str, object] | None:
    match logs:
        case (stdout, stderr, exit_code, *files) if (
            len(files) <= 1
            and stderr.startswith(CODE_RUN_STDERR_PREFIX)
            and (return_code := _EXIT_CODE.fullmatch(exit_code))
            and all(listed.startswith(CODE_RUN_FILES_PREFIX) for listed in files)
        ):
            return _command_output(
                stdout,
                stderr.removeprefix(CODE_RUN_STDERR_PREFIX),
                int(return_code.group(1)),
                files[0].removeprefix(CODE_RUN_FILES_PREFIX).split() if files else (),
            )
        case _:
            return None


def _error_code(logs: Sequence[str]) -> str:
    match logs:
        case (error,) if error.startswith(CODE_RUN_ERROR_PREFIX):
            return error.removeprefix(CODE_RUN_ERROR_PREFIX)
        case _:
            return "unavailable"


def _command_error(logs: Sequence[str]) -> Mapping[str, object]:
    return {"type": f"{_BASH_CODE_EXECUTION_TOOL_NAME}_tool_result_error", "error_code": _error_code(logs)}


def _anthropic_code_run_result(run: _ClaudeCodeRun) -> Mapping[str, object]:
    logs: Final = _logs(run)
    content: Final = (
        _command_error(logs)
        if run.status == "failed"
        else _detailed_command_output(logs) or _command_output("".join(logs), "", 0, ())
    )
    return {"type": f"{_BASH_CODE_EXECUTION_TOOL_NAME}_tool_result", "tool_use_id": run.id, "content": content}


def _replayed_item(item: ResponseInputItemParam) -> ResponseInputItemParam:
    run: Final = _claude_code_run(item)
    if run is None:
        return item
    return ResponseFunctionToolCallParam(
        type="function_call",
        call_id=run.id,
        name=_BASH_CODE_EXECUTION_TOOL_NAME,
        arguments=json.dumps({"command": run.code or ""}),
    )


def converted_with_code_runs_replayed(
    input: str | ResponseInputParam,
    convert: Callable[[str | ResponseInputParam], Sequence[_MessageT]],
) -> Sequence[_MessageT]:
    if isinstance(input, str):
        return convert(input)
    runs: Final = tuple(map(_claude_code_run, input))
    first_seen: Final = MappingProxyType(
        {run.id: index for index, run in reversed(tuple(enumerate(runs))) if run is not None}
    )
    if not first_seen:
        return convert(input)
    kept: Final = tuple(
        (item, run)
        for index, (item, run) in enumerate(zip(input, runs, strict=True))
        if run is None or first_seen[run.id] == index
    )
    results: Final = MappingProxyType({run.id: _anthropic_code_run_result(run) for _, run in kept if run is not None})
    replayed: Final = [_replayed_item(item) for item, _ in kept]
    return tuple(with_server_tool_results(message, results) for message in convert(replayed))
