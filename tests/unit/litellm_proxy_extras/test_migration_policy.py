from typing import Final

import pytest
from litellm_proxy_extras.migration_policy import newer_than_build


@pytest.mark.parametrize(
    ("foreign", "should_warn"),
    (("20251101000000_retired", False), ("20260101000000_parallel", False), ("20260201000000_future", True)),
)
def test_only_history_newer_than_the_build_warns(foreign: str, should_warn: bool) -> None:
    current: Final = "20260101000000_current"
    earlier: Final = "20251201000000_backport"
    same_timestamp: Final = "20260101000000_backport"
    bundled: Final = (current, same_timestamp, earlier)
    history: Final = (foreign, "0_init", current)

    assert newer_than_build(bundled, history) == ((foreign,) if should_warn else ())
