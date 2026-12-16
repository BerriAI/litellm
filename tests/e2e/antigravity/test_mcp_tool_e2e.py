from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import pytest
from e2e_config import unique_marker

from antigravity.harness import AntigravityHarness, McpServer
from antigravity.setups import ModelSetup, with_known_gaps
from cli_harness.expected_failures import require_feature

pytestmark = pytest.mark.e2e

MCP_SERVER: Final = Path(__file__).resolve().parents[1] / "cli_harness" / "mcp_server.py"


@pytest.mark.parametrize("deployment", with_known_gaps())
class TestAntigravityMCPTool:
    def test_calls_a_local_mcp_tool_again_on_a_resumed_turn(
        self, antigravity: AntigravityHarness, setup: ModelSetup
    ) -> None:
        secret: Final = antigravity.home / "secret.txt"
        vault: Final = McpServer(command=sys.executable, args=(str(MCP_SERVER),), env={"SECRET_FILE": str(secret)})
        antigravity.add_mcp_server("vault", vault)
        workspace: Final = antigravity.new_workspace(files={})

        first_marker: Final = unique_marker()
        _ = secret.write_text(first_marker)
        first: Final = antigravity.exec(
            "Call the read_secret tool of the vault MCP server, then reply with exactly what it returned.",
            model=setup.model,
            cwd=workspace,
        )
        require_feature(not first.tool_schema_rejected, first)
        assert first.succeeded and first.conversation_id is not None, first
        assert any(first_marker in call.output for call in first.mcp_calls), first
        assert first_marker in first.answer, first

        second_marker: Final = unique_marker()
        _ = secret.write_text(second_marker)
        second: Final = antigravity.resume(
            first.conversation_id,
            "The secret has changed. Call the read_secret tool again, then reply with exactly what it returned.",
            model=setup.model,
            cwd=workspace,
        )
        assert second.succeeded, second
        assert any(second_marker in call.output for call in second.mcp_calls), second
        assert second_marker in second.answer, second
