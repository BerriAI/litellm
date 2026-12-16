from __future__ import annotations

import json
from typing import Final

import pytest
from e2e_config import unique_marker

from antigravity.harness import AntigravityHarness
from antigravity.setups import ModelSetup, with_known_gaps
from cli_harness.expected_failures import require_feature

pytestmark = pytest.mark.e2e

SCHEMA: Final = json.dumps(
    {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }
)


@pytest.mark.parametrize("deployment", with_known_gaps())
class TestAntigravityStructuredOutput:
    def test_returns_a_command_output_in_the_requested_json_shape(
        self, antigravity: AntigravityHarness, setup: ModelSetup
    ) -> None:
        marker: Final = unique_marker()
        workspace: Final = antigravity.new_workspace(files={"secret.txt": marker})
        run: Final = antigravity.exec(
            "Run `cat secret.txt` and report exactly what it printed in the value field.",
            model=setup.model,
            cwd=workspace,
            json_schema=SCHEMA,
        )
        require_feature(not run.tool_schema_rejected, run)
        assert run.succeeded, run
        assert run.structured_output == {"value": marker}, run
