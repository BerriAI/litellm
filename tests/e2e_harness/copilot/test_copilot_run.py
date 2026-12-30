from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final

from copilot.run import CopilotError, copilot_run

SESSION_ID: Final = "0cb916db-26aa-40f2-86b5-1ba81b225fd2"


def _line(kind: str, data: Mapping[str, object]) -> str:
    return json.dumps({"type": kind, "data": data, "id": "event", "timestamp": "2026-12-16T21:03:18.686Z"})


def _tool_start(call_id: str, name: str, **extra: object) -> str:
    return _line("tool.execution_start", {"toolCallId": call_id, "toolName": name, "turnId": "0", **extra})


def _tool_complete(call_id: str, content: str, *, success: bool = True, **extra: object) -> str:
    result: Final = {"content": content, "detailedContent": content}
    return _line("tool.execution_complete", {"toolCallId": call_id, "success": success, "result": result, **extra})


def _message(content: str) -> str:
    return _line("assistant.message", {"messageId": content or "empty", "content": content, "toolRequests": []})


ROUND_TRIP: Final = "\n".join(
    (
        _line("session.start", {"sessionId": SESSION_ID, "copilotVersion": "1.0.125", "selectedModel": "e2e"}),
        _line("assistant.turn_start", {"turnId": "0"}),
        _line("assistant.message_delta", {"messageId": "a", "deltaContent": "I"}),
        _message(""),
        _tool_start("call_1", "bash", arguments={"command": "cat code.txt", "description": "Read code.txt"}),
        _tool_complete(
            "call_1", "marker-7f3a91\n<shellId: 0 completed with exit code 0>", shellExecution={"exitCode": 0}
        ),
        _message("marker-7f3a91"),
        _line("assistant.idle", {}),
        json.dumps({"type": "result", "sessionId": SESSION_ID, "exitCode": 0, "usage": {"premiumRequests": 0}}),
    )
)


class TestCopilotRun:
    def test_the_answer_is_the_last_message_with_text_and_a_shell_call_keeps_its_output(self) -> None:
        run: Final = copilot_run(exit_code=0, stdout=ROUND_TRIP, stderr="")

        assert run.session_id == SESSION_ID
        assert run.answer == "marker-7f3a91"
        assert run.model_calls == 2
        assert [(call.name, call.arguments, call.exit_code) for call in run.commands] == [
            ("bash", {"command": "cat code.txt", "description": "Read code.txt"}, 0)
        ]
        assert run.commands[0].output.startswith("marker-7f3a91\n")
        assert run.errors == ()

    def test_a_tool_that_never_finished_is_not_a_call_and_an_mcp_tool_is_told_apart_from_the_shell(self) -> None:
        stdout: Final = "\n".join(
            (
                _tool_start("call_1", "bash", arguments={"command": "sleep 100"}),
                _tool_start("call_2", "vault-read_secret", mcpServerName="vault", mcpToolName="read_secret"),
                _tool_complete("call_2", "marker-7f3a91"),
                _tool_complete("call_3", "a completion with no start"),
            )
        )

        run: Final = copilot_run(exit_code=0, stdout=stdout, stderr="")

        assert run.commands == ()
        assert [(call.mcp_server, call.mcp_tool, call.output) for call in run.mcp_calls] == [
            ("vault", "read_secret", "marker-7f3a91")
        ]

    def test_a_resumed_session_takes_its_id_from_the_result_line_since_it_prints_no_session_start(self) -> None:
        stdout: Final = "\n".join(
            (
                _line("session.resume", {"eventCount": 22, "selectedModel": "e2e"}),
                _message("marker-7f3a91"),
                json.dumps({"type": "result", "sessionId": SESSION_ID, "exitCode": 0}),
            )
        )

        run: Final = copilot_run(exit_code=0, stdout=stdout, stderr="")

        assert run.session_id == SESSION_ID

    def test_a_failed_turn_keeps_the_gateway_status_and_leaves_no_answer(self) -> None:
        stdout: Final = "\n".join(
            (
                _line("session.start", {"sessionId": SESSION_ID}),
                _line(
                    "session.error",
                    {"errorType": "query", "message": "400 litellm.UnsupportedParamsError", "statusCode": 400},
                ),
            )
        )

        run: Final = copilot_run(exit_code=1, stdout=stdout, stderr="")

        assert run.errors == (CopilotError(message="400 litellm.UnsupportedParamsError", status_code=400),)
        assert run.answer == ""
