from __future__ import annotations

from datetime import datetime, timezone
from typing import Final

import pytest
from cli_harness.compat_results import KnownGap, Passed, read_results
from copilot.compat_results import RESULTS_PATH_ENV
from copilot.matrix_builder import CLI

pytest_plugins = ("pytester",)

CONFTEST: Final = """
from copilot.compat_results import pytest_runtest_makereport as pytest_runtest_makereport
"""
ROW: Final = """
import pytest
from cli_harness.expected_failures import require_feature


@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param(True, id="openai-chat"),
        pytest.param(False, id="vertex_ai-messages", marks=pytest.mark.xfail(strict=True, reason="no cached tokens")),
    ),
)
class TestCopilotMCPTool:
    def test_cell(self, deployment):
        require_feature(deployment, "no cache read")
"""


def test_a_copilot_row_is_recorded_under_its_own_results_path_and_named_without_its_class_prefix(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    results: Final = pytester.path / "copilot.jsonl"
    monkeypatch.setenv(RESULTS_PATH_ENV, str(results))
    _ = pytester.makeconftest(CONFTEST)
    _ = (pytester.path / "test_mcp_tool_e2e.py").write_text(ROW)

    run: Final = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:asyncio", "-p", "no:pytest-retry")

    run.assert_outcomes(passed=1, xfailed=1)
    matrix: Final = CLI.build_matrix(
        read_results(results),
        columns=("openai-chat", "vertex_ai-messages"),
        litellm_version="1.0.0",
        cli_version="1.0.125",
        generated_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    assert matrix.copilot_version == "1.0.125"
    assert [(row.id, row.name, dict(row.providers)) for row in matrix.features] == [
        (
            "mcp_tool",
            "MCP tool",
            {"openai-chat": Passed(), "vertex_ai-messages": KnownGap(reason="no cached tokens")},
        )
    ]
