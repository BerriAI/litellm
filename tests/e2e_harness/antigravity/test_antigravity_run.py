from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest
from antigravity.run import McpCall, TokenUsage, antigravity_run
from pydantic import JsonValue, ValidationError

CONVERSATION: Final = "8d10cb87-c099-49b6-9fd3-2f4016aa4a17"


def _usage(*, thinking: int = 0, cached: int = 0) -> dict[str, JsonValue]:
    return {
        "input_tokens": 100,
        "output_tokens": 10,
        "thinking_tokens": thinking,
        "cache_read_tokens": cached,
        "total_tokens": 110,
    }


def _step(step_type: str, state: str = "DONE", **fields: JsonValue) -> str:
    return json.dumps(
        {
            "event": "step_update",
            "step_update": {"conversation_id": CONVERSATION, "step_type": step_type, "state": state, **fields},
        }
    )


def _tool(name: str, parameters: dict[str, JsonValue], output: str, state: str = "DONE") -> str:
    return _step("tool", state, tool_name=name, tool_info={"name": name, "parameters": parameters, "output": output})


def _result(status: str = "SUCCESS", **fields: JsonValue) -> str:
    body: Final[dict[str, JsonValue]] = {
        "conversation_id": CONVERSATION,
        "status": status,
        "response": "",
        "num_turns": 1,
        "usage": _usage(),
        **fields,
    }
    return json.dumps({"event": "result", "result": body})


def test_a_finished_turn_yields_its_tools_answer_and_token_usage() -> None:
    stdout: Final = "\n".join(
        (
            json.dumps({"event": "init", "init": {"model": "gemini-4-neon", "tools": ["run_command"]}}),
            _step("user_input"),
            _step("agent_response", usage=_usage(thinking=38)),
            _tool("run_command", {"CommandLine": "cat secret.txt"}, "", state="ACTIVE"),
            _tool("run_command", {"CommandLine": "cat secret.txt"}, "Command output:\nzebra\r\n"),
            _tool("call_mcp_tool", {"Arguments": {}, "ServerName": "vault", "ToolName": "read_secret"}, "mcp-one"),
            _tool("write_file", {"Path": "/work/copy.txt"}, ""),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {
                        "state": "DONE",
                        "step_type": "tool",
                        "tool_info": {
                            "name": "read_file",
                            "parameters": {"Path": "/work/gone.txt"},
                            "error": {"type": "TOOL_ERROR", "message": "file does not exist"},
                        },
                    },
                }
            ),
            _step("agent_response", text_delta="zebra\n", usage=_usage(cached=7195)),
            _result(response="zebra\n", usage=_usage(thinking=67, cached=7195), structured_output={"value": "zebra"}),
        )
    )

    run: Final = antigravity_run(exit_code=0, stdout=stdout, stderr="")

    assert run.succeeded
    assert run.conversation_id == CONVERSATION
    assert run.command_outputs == ("Command output:\nzebra\r\n",)
    assert run.mcp_calls == (McpCall(server="vault", tool="read_secret", output="mcp-one"),)
    assert run.written_files == (Path("/work/copy.txt"),)
    assert tuple(call.error for call in run.tool_calls) == ("", "", "", "file does not exist")
    assert run.answer == "zebra\n"
    assert run.structured_output == {"value": "zebra"}
    assert run.usage == TokenUsage(
        input_tokens=200, output_tokens=20, thinking_tokens=38, cache_read_tokens=7195, total_tokens=220
    )
    assert tuple(usage.thinking_tokens for usage in run.request_usages) == (38, 0)


def test_a_resumed_run_reports_only_its_own_usage_not_the_conversation_total() -> None:
    conversation_total: Final[dict[str, JsonValue]] = {
        "input_tokens": 18195,
        "output_tokens": 420,
        "thinking_tokens": 271,
        "cache_read_tokens": 29771,
        "total_tokens": 18615,
    }
    stdout: Final = "\n".join(
        (
            _step("agent_response", usage=_usage(thinking=135, cached=7497)),
            _step("agent_response", usage=_usage(thinking=30, cached=7735)),
            _result(usage=conversation_total),
        )
    )

    run: Final = antigravity_run(exit_code=0, stdout=stdout, stderr="")

    assert run.usage == TokenUsage(
        input_tokens=200, output_tokens=20, thinking_tokens=165, cache_read_tokens=15232, total_tokens=220
    )


def test_written_files_are_the_edits_and_writes_that_did_not_fail() -> None:
    failed_write: Final = _step(
        "tool",
        tool_info={
            "name": "write_file",
            "parameters": {"Path": "/work/locked.txt"},
            "error": {"type": "TOOL_ERROR", "message": "permission denied"},
        },
    )
    write_that_ended_in_the_error_state: Final = _step(
        "tool",
        "ERROR",
        tool_info={
            "name": "write_file",
            "parameters": {"Path": "/work/locked/f.txt"},
            "error": {"type": "TOOL_ERROR", "message": "open /work/locked/f.txt: permission denied"},
        },
    )
    stdout: Final = "\n".join(
        (
            _tool("edit_file", {"Path": "/work/notes.txt"}, ""),
            failed_write,
            write_that_ended_in_the_error_state,
            _tool("write_file", {"Path": "/work/new.txt"}, ""),
        )
    )

    run: Final = antigravity_run(exit_code=0, stdout=stdout, stderr="")

    assert run.written_files == (Path("/work/notes.txt"), Path("/work/new.txt"))
    assert tuple(call.error for call in run.tool_calls) == (
        "",
        "permission denied",
        "open /work/locked/f.txt: permission denied",
        "",
    )


def test_a_success_status_with_a_failing_exit_code_is_not_a_success() -> None:
    assert not antigravity_run(exit_code=1, stdout=_result(), stderr="").succeeded


def test_a_run_that_printed_no_result_event_has_no_conversation_and_did_not_succeed() -> None:
    run: Final = antigravity_run(exit_code=0, stdout=_step("user_input"), stderr="")

    assert not run.succeeded
    assert run.conversation_id is None
    assert run.usage is None


def test_an_event_the_parser_does_not_model_is_skipped() -> None:
    stdout: Final = "\n".join((json.dumps({"event": "heartbeat", "anything": [1, 2]}), "", _result(response="ok")))

    assert antigravity_run(exit_code=0, stdout=stdout, stderr="").answer == "ok"


def test_a_modelled_event_that_changed_shape_fails_loudly() -> None:
    renamed: Final = json.dumps({"event": "result", "result": {"conversation_id": CONVERSATION, "state": "SUCCESS"}})

    with pytest.raises(ValidationError):
        _ = antigravity_run(exit_code=0, stdout=renamed, stderr="")
