from __future__ import annotations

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
        "vertex_ai-messages": (
            "Vertex reports the cached prefix on chat completions, but the gateway's /v1/messages answer for Gemini"
            " carries no cache_read_input_tokens, so Copilot sees no cached tokens."
        ),
    }
)


@pytest.mark.parametrize("deployment", SETUPS_WITHOUT_PROMPT_CACHING)
class TestCopilotPromptCaching:
    def test_reads_the_repeated_prefix_from_the_cache_on_the_next_request(self, copilot: CopilotHarness) -> None:
        marker: Final = unique_marker()
        workspace: Final = copilot.new_workspace(files={"code.txt": marker})
        run: Final = copilot.exec("Run `cat code.txt`, then reply with exactly what it printed.", cwd=workspace)
        assert run.exit_code == 0, run
        assert marker in run.answer, run
        assert run.model_calls >= 2, run
        require_feature(any(usage.cache_read_tokens > 0 for usage in run.usage.values()), run)
