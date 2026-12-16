from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import SETUPS
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotResumedSession:
    def test_remembers_a_value_from_the_first_turn_after_the_file_is_gone(self, copilot: CopilotHarness) -> None:
        marker: Final = unique_marker()
        workspace: Final = copilot.new_workspace(files={"code.txt": marker})
        first: Final = copilot.exec("Run `cat code.txt`, then reply with exactly what it printed.", cwd=workspace)
        assert first.exit_code == 0, first
        assert first.session_id is not None, first
        assert marker in first.answer, first

        (workspace / "code.txt").unlink()
        second: Final = copilot.resume(
            first.session_id,
            "code.txt has been deleted. Without running any command, reply with the value it held.",
            cwd=workspace,
        )
        assert second.exit_code == 0, second
        assert second.session_id == first.session_id, second
        assert second.tool_calls == (), second
        assert marker in second.answer, second
