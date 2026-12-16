from __future__ import annotations

from typing import Final

import pytest
from e2e_config import unique_marker

from antigravity.harness import AntigravityHarness
from antigravity.setups import ModelSetup, with_known_gaps
from cli_harness.expected_failures import require_feature

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", with_known_gaps())
class TestAntigravityFileEdit:
    def test_writes_a_file_holding_a_value_it_read_from_another(
        self, antigravity: AntigravityHarness, setup: ModelSetup
    ) -> None:
        marker: Final = unique_marker()
        workspace: Final = antigravity.new_workspace(files={"secret.txt": marker})
        run: Final = antigravity.exec(
            "Run `cat secret.txt`, then create a file named copy.txt in this directory holding exactly what it"
            " printed and nothing else. Create it with your file writing tool, never with a shell command. Reply done.",
            model=setup.model,
            cwd=workspace,
        )
        require_feature(not run.tool_schema_rejected, run)
        assert run.succeeded, run
        assert workspace / "copy.txt" in run.written_files, run
        assert (workspace / "copy.txt").read_text().strip() == marker, run
