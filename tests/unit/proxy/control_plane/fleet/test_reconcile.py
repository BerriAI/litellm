import asyncio
from typing import Final

import pytest

from litellm.proxy.control_plane.common.exceptions import ControlPlaneException, service_unavailable
from litellm.proxy.control_plane.fleet.reconcile import reconcile_targets


@pytest.mark.asyncio
async def test_reconcile_logs_expected_failure_without_a_traceback(caplog: pytest.LogCaptureFixture) -> None:
    async def reconcile(key: str) -> None:
        raise ControlPlaneException(service_unavailable(key))

    await reconcile_targets(asyncio.Semaphore(1), ("Runtime config snapshot is invalid.",), reconcile)

    record: Final = next(record for record in caplog.records if record.name == "litellm.control_plane.fleet")
    assert record.getMessage() == "Fleet target reconciliation failed (str): Runtime config snapshot is invalid."
    assert record.exc_info is None
