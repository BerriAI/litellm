from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import SETUPS
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotCommandRoundTrip:
    def test_answers_with_what_a_command_printed(self, copilot: CopilotHarness) -> None:
        marker: Final = unique_marker()
        workspace: Final = copilot.new_workspace(files={"code.txt": marker})
        run: Final = copilot.exec("Run `cat code.txt`, then reply with exactly what it printed.", cwd=workspace)
        assert run.exit_code == 0, run
        assert any(marker in command.output for command in run.commands), run
        assert marker in run.answer, run
