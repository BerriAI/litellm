from __future__ import annotations

from typing import Final

import pytest
from e2e_config import unique_marker

from antigravity.harness import AntigravityHarness
from antigravity.setups import ModelSetup, with_known_gaps
from cli_harness.expected_failures import require_feature

pytestmark = pytest.mark.e2e

TURNS: Final = 3


@pytest.mark.parametrize("deployment", with_known_gaps())
class TestAntigravityLongSession:
    def test_recalls_every_earlier_turn_after_resuming_the_conversation(
        self, antigravity: AntigravityHarness, setup: ModelSetup
    ) -> None:
        markers: Final = tuple(unique_marker() for _ in range(TURNS))
        workspace: Final = antigravity.new_workspace(
            files={f"secret{turn}.txt": marker for turn, marker in enumerate(markers)}
        )
        first: Final = antigravity.exec(
            "Run `cat secret0.txt`, then reply with exactly what it printed.", model=setup.model, cwd=workspace
        )
        require_feature(not first.tool_schema_rejected, first)
        assert first.succeeded and first.conversation_id is not None, first
        for turn in range(1, TURNS):
            run = antigravity.resume(  # rebind-ok: one resumed turn per loop pass
                first.conversation_id,
                f"Run `cat secret{turn}.txt`, then reply with exactly what it printed.",
                model=setup.model,
                cwd=workspace,
            )
            assert run.succeeded, run
            assert markers[turn] in run.answer, run
        for path in workspace.glob("secret*.txt"):
            path.unlink()
        recall: Final = antigravity.resume(
            first.conversation_id,
            "Without running any command, reply with every value the cat commands printed in this conversation.",
            model=setup.model,
            cwd=workspace,
        )
        assert recall.succeeded, recall
        assert all(marker in recall.answer for marker in markers), recall
