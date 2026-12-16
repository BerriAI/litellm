from __future__ import annotations

from itertools import chain
from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import require_feature, with_expected_failures
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e

NO_CLAUDE_CACHE_MARKS: Final = (
    "Copilot sends no cache_control on chat completions, and the gateway adds none for Claude unless the"
    " deployment sets cache_control_injection_points."
)
SETUPS_WITHOUT_PROMPT_CACHING: Final = with_expected_failures(
    {
        "claude_bedrock-chat": NO_CLAUDE_CACHE_MARKS,
        "claude_azure_ai-chat": NO_CLAUDE_CACHE_MARKS,
    }
)


@pytest.mark.parametrize("deployment", SETUPS_WITHOUT_PROMPT_CACHING)
class TestCopilotPromptCaching:
    def test_reads_the_repeated_prefix_from_the_cache_on_a_later_request(self, copilot: CopilotHarness) -> None:
        marker: Final = unique_marker()
        workspace: Final = copilot.new_workspace(files={"code.txt": marker})
        first: Final = copilot.exec("Run `cat code.txt`, then reply with exactly what it printed.", cwd=workspace)
        assert first.exit_code == 0, first
        assert first.session_id is not None, first
        assert marker in first.answer, first
        second: Final = copilot.resume(
            first.session_id, "Without running any command, reply with that value again.", cwd=workspace
        )
        assert second.exit_code == 0, second
        assert marker in second.answer, second
        cache_reads: Final = tuple(
            usage.cache_read_tokens for usage in chain(first.usage.values(), second.usage.values())
        )
        require_feature(any(tokens > 0 for tokens in cache_reads), (first, second))
