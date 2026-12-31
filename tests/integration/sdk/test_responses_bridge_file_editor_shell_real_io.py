import json
import subprocess
from pathlib import Path
from typing import Final

import pytest
from integration._support.wire import Reply, wire_server
from pydantic import JsonValue

import litellm
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.responses.main import OutputCodeInterpreterCall

pytestmark: Final = pytest.mark.timeout(120)

_MODEL: Final = "anthropic/claude-sonnet-5-5"
_FILE_TEXT: Final = "total = 55\nprint(total)\n"


def _claude_edit_turn(editor_input: dict[str, JsonValue], editor_result: dict[str, JsonValue]) -> Reply:
    return Reply(
        body=json.dumps(
            {
                "id": "msg_file_edit",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [
                    {
                        "type": "server_tool_use",
                        "id": "srvtoolu_edit",
                        "name": "text_editor_code_execution",
                        "input": editor_input,
                    },
                    {
                        "type": "text_editor_code_execution_tool_result",
                        "tool_use_id": "srvtoolu_edit",
                        "content": editor_result,
                    },
                    {"type": "text", "text": "Done."},
                ],
                "container": {"id": "cntr_edit", "expires_at": "2026-12-21T18:00:00Z"},
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 30},
            }
        ).encode()
    )


@pytest.mark.parametrize(
    "editor_input, editor_result, printed, file_text_after",
    [
        (
            {"command": "view", "view_range": [2, -1]},
            {"type": "text_editor_code_execution_view_result", "file_type": "text", "content": "print(total)\n"},
            "print(total)\n",
            _FILE_TEXT,
        ),
        (
            {"command": "create", "file_text": "print(56)\nEOF\n"},
            {"type": "text_editor_code_execution_create_result", "is_file_update": True},
            "",
            "print(56)\nEOF\n",
        ),
        (
            {"command": "create", "file_text": "it's\nprint(56)"},
            {"type": "text_editor_code_execution_create_result", "is_file_update": True},
            "",
            "it's\nprint(56)",
        ),
        (
            {"command": "create", "file_text": ""},
            {"type": "text_editor_code_execution_create_result", "is_file_update": True},
            "",
            "",
        ),
        (
            {"command": "str_replace", "old_str": "55", "new_str": "56"},
            {"type": "text_editor_code_execution_str_replace_result", "lines": ["-total = 55", "+total = 56"]},
            "",
            "total = 56\nprint(total)\n",
        ),
    ],
    ids=["view_range", "create", "create_without_trailing_newline", "create_empty", "str_replace"],
)
def test_bash_running_the_code_interpreter_call_code_makes_claudes_file_edit(
    tmp_path: Path,
    editor_input: dict[str, JsonValue],
    editor_result: dict[str, JsonValue],
    printed: str,
    file_text_after: str,
) -> None:
    edited_file: Final = tmp_path / "fib.py"
    edited_file.write_text(_FILE_TEXT)

    reply: Final = _claude_edit_turn({**editor_input, "path": str(edited_file)}, editor_result)

    with wire_server(lambda _: reply) as wire:
        response: Final = litellm.responses(
            model=_MODEL,
            input="Edit the file.",
            tools=[{"type": "code_interpreter", "container": {"type": "auto"}}],
            api_base=wire.url,
            api_key="scripted-key",
        )

    assert isinstance(response, ResponsesAPIResponse), type(response)
    call: Final = response.output[0]
    assert isinstance(call, OutputCodeInterpreterCall), response.output
    assert call.code is not None, call
    ran: Final = subprocess.run(["bash", "-c", call.code], capture_output=True, text=True, check=True)
    assert (ran.stdout, edited_file.read_text()) == (printed, file_text_after)
