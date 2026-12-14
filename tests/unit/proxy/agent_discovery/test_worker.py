from typing import Final
from unittest.mock import Mock, patch

from litellm.proxy.agent_discovery.worker import Batch


def test_claim_finishing_outside_budget_does_not_start_provider_call() -> None:
    store: Final = Mock()
    pending: Final = {"claim": "held"}
    provider: Final = Mock(side_effect=AssertionError("provider started after the deadline"))

    def release(claim: object, reason: str, delay: int) -> None:
        assert claim is store.claim.return_value
        pending["claim"] = f"{reason} for {delay} seconds"

    store.fail.side_effect = release
    with patch("litellm.proxy.agent_discovery.worker.time") as clock:
        clock.monotonic.side_effect = [0, 11.5, 13]
        Batch(store, provider).run()
    assert pending["claim"] == "unavailable for 5 seconds"
