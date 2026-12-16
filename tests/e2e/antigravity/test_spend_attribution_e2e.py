from __future__ import annotations

import hashlib
from typing import Final

import pytest
from e2e_config import unique_marker
from proxy_client import ProxyClient

from antigravity.harness import AntigravityHarness
from antigravity.setups import ModelSetup, with_known_gaps
from cli_harness.expected_failures import require_feature

pytestmark = pytest.mark.e2e

CLIENT_TAG: Final = "User-Agent: antigravity"
MIN_TURN_REQUESTS: Final = 2


@pytest.mark.parametrize("deployment", with_known_gaps())
class TestAntigravitySpendAttribution:
    def test_logs_every_request_against_the_key_the_deployment_and_the_antigravity_client(
        self, antigravity: AntigravityHarness, setup: ModelSetup, proxy: ProxyClient
    ) -> None:
        marker: Final = unique_marker()
        workspace: Final = antigravity.new_workspace(files={"secret.txt": marker})
        run: Final = antigravity.exec(
            "Run `cat secret.txt`, then reply with exactly what it printed.", model=setup.model, cwd=workspace
        )
        require_feature(not run.tool_schema_rejected, run)
        assert run.succeeded, run
        assert marker in run.answer, run
        rows: Final = proxy.poll_logs_for_key(setup.api_key, min_rows=MIN_TURN_REQUESTS)
        assert len(rows) >= MIN_TURN_REQUESTS, ("the gateway logged fewer requests than one command round trip", rows)
        hashed_key: Final = hashlib.sha256(setup.api_key.encode()).hexdigest()
        assert all(row.api_key == hashed_key for row in rows), rows
        assert all(row.model_id == setup.model_id for row in rows), rows
        assert all((row.spend or 0) > 0 for row in rows), rows
        require_feature(all(CLIENT_TAG in (row.request_tags or ()) for row in rows), rows)
