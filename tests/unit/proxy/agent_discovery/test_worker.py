from typing import Final
from unittest.mock import Mock, patch

import pytest

from litellm.proxy.agent_discovery.cloud import Retryable, Throttled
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


@pytest.mark.parametrize(
    ("error", "seconds", "alias_delay"),
    [
        (OSError(), 6, 0),
        (TimeoutError(), 6, 0),
        (Retryable("30"), 30, 30),
        (Throttled("90"), 90, 90),
    ],
)
def test_only_provider_responses_share_retry_deadlines(error: OSError, seconds: int, alias_delay: int) -> None:
    store: Final = Mock()
    deadlines: Final = {"primary": 0, "alias": 0}

    def defer_source(claim: Mock, kind: str, delay: int, *, shared: bool = True) -> None:
        deadlines[claim.name] = delay
        if shared:
            deadlines["alias"] = delay

    store.fail.side_effect = defer_source
    claim: Final = Mock(failures=0)
    claim.name = "primary"
    store.claim.side_effect = [claim, None]
    with patch("litellm.proxy.agent_discovery.worker.random.randint", return_value=6):
        Batch(store, Mock(side_effect=error)).run()
    assert deadlines == {"primary": seconds, "alias": alias_delay}
