from __future__ import annotations

from typing import Final

import pytest
from e2e_config import unique_marker

from antigravity.harness import AntigravityHarness
from antigravity.setups import ModelSetup, with_known_gaps, without_cli_effort_support
from cli_harness.expected_failures import require_feature

pytestmark = pytest.mark.e2e

EFFORT: Final = "high"


@pytest.mark.parametrize("deployment", without_cli_effort_support(with_known_gaps()))
class TestAntigravityReasoningEffort:
    def test_reports_reasoning_tokens_at_high_effort_over_numbers_it_read_through_the_gateway(
        self, antigravity: AntigravityHarness, setup: ModelSetup
    ) -> None:
        numbers: Final = tuple(100 + int(unique_marker()[:4], 16) % 900 for _ in range(3))
        workspace: Final = antigravity.new_workspace(files={"numbers.txt": "\n".join(map(str, numbers)) + "\n"})
        run: Final = antigravity.exec(
            "Run `cat numbers.txt` and no other command, then work out the sum of the squares of the numbers it"
            " printed yourself. Reply with that sum as digits only.",
            model=setup.model,
            cwd=workspace,
            effort=EFFORT,
        )
        require_feature(not run.tool_schema_rejected, run)
        assert run.succeeded, run
        assert str(sum(number * number for number in numbers)) in run.answer.replace(",", ""), run
        require_feature(run.usage is not None and run.usage.thinking_tokens > 0, run)
