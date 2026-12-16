from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import SETUPS, require_feature
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotPromptCaching:
    def test_reads_the_repeated_prefix_from_the_cache_on_the_next_request(self, copilot: CopilotHarness) -> None:
        marker: Final = unique_marker()
        workspace: Final = copilot.new_workspace(files={"code.txt": marker})
        run: Final = copilot.exec("Run `cat code.txt`, then reply with exactly what it printed.", cwd=workspace)
        assert run.exit_code == 0, run
        assert marker in run.answer, run
        assert run.model_calls >= 2, run
        require_feature(any(usage.cache_read_tokens > 0 for usage in run.usage.values()), run)
