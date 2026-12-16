from __future__ import annotations

from typing import Final

import pytest
from e2e_config import unique_marker

from antigravity.harness import AntigravityHarness
from antigravity.setups import ModelSetup, with_known_gaps
from cli_harness.expected_failures import require_feature

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", with_known_gaps())
class TestAntigravityCommandRoundTrip:
    def test_answers_with_what_a_command_printed(self, antigravity: AntigravityHarness, setup: ModelSetup) -> None:
        marker: Final = unique_marker()
        workspace: Final = antigravity.new_workspace(files={"secret.txt": marker})
        run: Final = antigravity.exec(
            "Run `cat secret.txt`, then reply with exactly what it printed.", model=setup.model, cwd=workspace
        )
        require_feature(not run.tool_schema_rejected, run)
        assert run.succeeded, run
        assert any(marker in output for output in run.command_outputs), run
        assert marker in run.answer, run
