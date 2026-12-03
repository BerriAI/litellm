import json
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

from .tool_search_results import with_server_tool_results

_MessageT = TypeVar("_MessageT")

_BASH_CODE_EXECUTION_TOOL_NAME: Final = "bash_code_execution"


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
    return run if run.id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX) and run.status in (None, "completed") else None


def _logs(run: _ClaudeCodeRun) -> str:
    return "".join(
        logs for logs in (message_field(output, "logs") for output in parts_of(run.outputs)) if isinstance(logs, str)
    )


def _anthropic_code_run_result(run: _ClaudeCodeRun) -> Mapping[str, object]:
    return {
        "type": f"{_BASH_CODE_EXECUTION_TOOL_NAME}_tool_result",
        "tool_use_id": run.id,
        "content": {
            "type": f"{_BASH_CODE_EXECUTION_TOOL_NAME}_result",
            "stdout": _logs(run),
            "stderr": "",
            "return_code": 0,
            "content": [],
        },
    }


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
