from unittest.mock import patch

import pytest

from litellm.proxy.agent_discovery.cloud import Throttled


@pytest.mark.parametrize(
    "header, expected",
    [("00000000060", 60), ("7200", 7200), ("Thu, 01 Jan 1970 02:00:01 GMT", 7201), ("invalid", 60), ("0", 0)],
)
def test_retry_after_controls_the_earliest_attempt(header: str, expected: int) -> None:
    with patch("time.time", return_value=0.1):
        assert Throttled(header).retry_after == expected
