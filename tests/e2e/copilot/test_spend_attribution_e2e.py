from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import SETUPS, ModelSetup
from e2e_config import unique_marker
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotSpendAttribution:
    def test_every_model_call_is_billed_to_the_key_and_deployment_it_used(
        self, copilot: CopilotHarness, setup: ModelSetup, proxy: ProxyClient
    ) -> None:
        marker: Final = unique_marker()
        workspace: Final = copilot.new_workspace(files={"code.txt": marker})
        run: Final = copilot.exec("Run `cat code.txt`, then reply with exactly what it printed.", cwd=workspace)
        assert run.exit_code == 0, run
        assert marker in run.answer, run

        rows: Final = proxy.poll_logs_for_key(setup.api_key, min_rows=run.model_calls)
        assert len(rows) == run.model_calls, rows
        assert all(row.model_id == setup.model_id for row in rows), rows
        assert all(row.status == "success" for row in rows), rows
        assert all((row.spend or 0) > 0 for row in rows), rows
