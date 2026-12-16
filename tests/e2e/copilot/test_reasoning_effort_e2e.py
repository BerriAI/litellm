from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import ModelSetup, Wire, require_feature, with_expected_failures
from e2e_config import unique_marker
from models import SpendLogRow
from proxy_client import ProxyClient
from pydantic import BaseModel, ConfigDict

pytestmark = pytest.mark.e2e

EFFORT: Final = "high"
THINKING_ON: Final = frozenset({"enabled", "adaptive"})
DROPS_REASONING_TOKENS: Final = (
    "On /v1/messages the gateway answers a non-Claude model in Anthropic's format without"
    " usage.output_tokens_details.thinking_tokens, so Copilot sees no reasoning tokens (#36376)."
)
SETUPS_WITH_REASONING_USAGE: Final = with_expected_failures(
    {
        setup_id: DROPS_REASONING_TOKENS
        for setup_id in (
            "openai-messages",
            "azure_openai-messages",
            "bedrock_mantle-messages",
            "bedrock_runtime-messages",
            "vertex_ai-messages",
        )
    }
)


class _OutputConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    effort: str | None = None


class _Thinking(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str


class _ReasoningRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    reasoning_effort: str | None = None
    output_config: _OutputConfig | None = None
    thinking: _Thinking | None = None

    def asks_for_high_effort(self, wire: Wire) -> bool:
        match wire:
            case "chat":
                return self.reasoning_effort == EFFORT
            case "messages":
                return (self.output_config is not None and self.output_config.effort == EFFORT) or (
                    self.thinking is not None and self.thinking.type in THINKING_ON
                )


def _requests(rows: list[SpendLogRow]) -> tuple[_ReasoningRequest, ...]:
    assert all(row.proxy_server_request for row in rows), (
        "the gateway logged no request body, so this test needs store_prompts_in_spend_logs on",
        rows,
    )
    return tuple(_ReasoningRequest.model_validate(row.proxy_server_request) for row in rows)


@pytest.mark.parametrize("deployment", SETUPS_WITH_REASONING_USAGE)
class TestCopilotReasoningEffort:
    def test_reasons_at_high_effort_over_numbers_it_read_through_the_gateway(
        self, copilot: CopilotHarness, setup: ModelSetup, proxy: ProxyClient
    ) -> None:
        numbers: Final = tuple(100 + int(unique_marker()[:4], 16) % 900 for _ in range(3))
        workspace: Final = copilot.new_workspace(files={"numbers.txt": "\n".join(map(str, numbers)) + "\n"})
        run: Final = copilot.exec(
            "Run `cat numbers.txt` and no other command, then work out the sum of the squares of the numbers it"
            " printed yourself. Reply with that sum as digits only.",
            cwd=workspace,
            flags=(f"--reasoning-effort={EFFORT}",),
        )
        assert run.exit_code == 0, run
        assert str(sum(number * number for number in numbers)) in run.answer, run
        rows: Final = proxy.poll_logs_for_key(setup.api_key, min_rows=run.model_calls)
        requests: Final = _requests(rows)
        assert any(request.asks_for_high_effort(setup.wire) for request in requests), requests
        require_feature(any(usage.reasoning_tokens > 0 for usage in run.usage.values()), run)
