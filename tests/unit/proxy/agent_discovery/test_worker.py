from typing import Final
from unittest.mock import Mock, patch

from litellm.proxy.agent_discovery.worker import Batch


def test_claim_finishing_outside_budget_does_not_start_provider_call() -> None:
    store: Final = Mock()
    outstanding: Final = [store.claim.return_value]
    store.defer.side_effect = outstanding.remove
    provider: Final = Mock(side_effect=AssertionError("provider started after the deadline"))

    with patch("litellm.proxy.agent_discovery.worker.time") as clock:
        clock.monotonic.side_effect = [0, 11.5, 13]
        Batch(store, provider).run()
    assert outstanding == []
    store.fail.assert_not_called()
