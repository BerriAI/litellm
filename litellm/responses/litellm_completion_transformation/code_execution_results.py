import json
import re
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, TypeVar

from openai.types.responses.response_function_tool_call_param import ResponseFunctionToolCallParam
from openai.types.responses.response_input_param import ResponseInputItemParam
from pydantic import ConfigDict, ValidationError

from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.types.llms.anthropic import ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import ResponseInputParam
from litellm.types.responses.main import (
    CODE_RUN_ERROR_PREFIX,
    CODE_RUN_EXIT_CODE_PREFIX,
    CODE_RUN_FILES_PREFIX,
    CODE_RUN_STDERR_PREFIX,
)

from .tool_search_results import with_server_tool_results

_MessageT = TypeVar("_MessageT")

_BASH_CODE_EXECUTION_TOOL_NAME: Final = "bash_code_execution"
_EXIT_CODE: Final = re.compile(rf"{re.escape(CODE_RUN_EXIT_CODE_PREFIX)}(-?\d+)")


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


def holds_claude_code_runs(input: str | ResponseInputParam) -> bool:
    return not isinstance(input, str) and any(_claude_code_run(item) is not None for item in input)


def converted_with_code_runs_replayed(
    input: str | ResponseInputParam,
    convert: Callable[[str | ResponseInputParam], Sequence[_MessageT]],
) -> Sequence[_MessageT]:
    if isinstance(input, str):
        return convert(input)
    results: Final = MappingProxyType(
        {run.id: _anthropic_code_run_result(run) for run in map(_claude_code_run, input) if run is not None}
    )
    if not results:
        return convert(input)
    return tuple(with_server_tool_results(message, results) for message in convert(list(map(_replayed_item, input))))
