from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import pytest
from copilot.harness import CopilotHarness, McpServer
from copilot.setups import SETUPS
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e

MCP_SERVER: Final = Path(__file__).parents[1] / "cli_harness" / "mcp_server.py"
TOOL_NAME: Final = "read_value"


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotMCPTool:
    def test_calls_a_local_mcp_tool_again_on_a_resumed_turn(self, copilot: CopilotHarness) -> None:
        value_file: Final = copilot.home / "value.txt"
        copilot.add_mcp_server(
            "notes",
            McpServer(
                command=sys.executable,
                args=(str(MCP_SERVER),),
                env={"SECRET_FILE": str(value_file), "TOOL_NAME": TOOL_NAME},
            ),
        )
        workspace: Final = copilot.new_workspace(files={})

        first_marker: Final = unique_marker()
        _ = value_file.write_text(first_marker)
        first: Final = copilot.exec(
            f"Call the {TOOL_NAME} tool of the notes MCP server, then reply with exactly what it returned.",
            cwd=workspace,
        )
        assert first.exit_code == 0, first
        assert first.session_id is not None, first
        assert first.tool_calls == first.mcp_calls, first
        assert any(first_marker in call.output for call in first.mcp_calls), first
        assert first_marker in first.answer, first

        second_marker: Final = unique_marker()
        _ = value_file.write_text(second_marker)
        second: Final = copilot.resume(
            first.session_id,
            f"The value has changed. Call the {TOOL_NAME} tool again, then reply with exactly what it returned.",
            cwd=workspace,
        )
        assert second.exit_code == 0, second
        assert second.tool_calls == second.mcp_calls, second
        assert any(second_marker in call.output for call in second.mcp_calls), second
        assert second_marker in second.answer, second
