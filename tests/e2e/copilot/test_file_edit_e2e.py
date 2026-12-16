from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import SETUPS
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotFileEdit:
    def test_changes_a_file_with_its_edit_tool(self, copilot: CopilotHarness) -> None:
        marker: Final = unique_marker()
        workspace: Final = copilot.new_workspace(files={"config.txt": "name = placeholder\n"})
        run: Final = copilot.exec(
            f"Use your file edit tool, not a shell command, to change `placeholder` to `{marker}` in config.txt."
            " Change nothing else.",
            cwd=workspace,
        )
        assert run.exit_code == 0, run
        assert run.commands == (), run
        assert any(call.succeeded for call in run.tool_calls), run
        assert (workspace / "config.txt").read_text() == f"name = {marker}\n", run
