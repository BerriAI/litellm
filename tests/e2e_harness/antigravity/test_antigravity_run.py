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
    assert run.usage == TokenUsage.model_validate(_usage(thinking=67, cached=7195))
    assert tuple(usage.thinking_tokens for usage in run.request_usages) == (38, 0)


def test_a_provider_rejection_of_the_tool_schema_is_told_apart_from_other_failures() -> None:
    rejected: Final = antigravity_run(
        exit_code=3,
        stdout=_result("ERROR", error="OpenAIException - Invalid schema for function 'update_steps'"),
        stderr="AGY_ERROR",
    )
    throttled: Final = antigravity_run(exit_code=3, stdout=_result("ERROR", error="rate limited"), stderr="")

    assert not rejected.succeeded and rejected.tool_schema_rejected
    assert not throttled.succeeded and not throttled.tool_schema_rejected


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
