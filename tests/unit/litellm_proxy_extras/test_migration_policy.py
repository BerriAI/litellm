from typing import Final

import pytest
from litellm_proxy_extras.migration_policy import newer_than_build, pending_names, unrecognized_history


@pytest.mark.parametrize(
    ("foreign", "should_warn"),
    (("20251101000000_retired", False), ("20260101000000_parallel", False), ("20260201000000_future", True)),
)
def test_backport_runs_without_allowing_legacy_reconciliation_over_foreign_history(
    foreign: str, should_warn: bool
) -> None:
    current: Final = "20260101000000_current"
    earlier: Final = "20251201000000_backport"
    same_timestamp: Final = "20260101000000_backport"
    bundled: Final = (current, same_timestamp, earlier)
    history: Final = (foreign, "0_init", current)

    assert pending_names(bundled, history) == (earlier, same_timestamp)
    assert unrecognized_history(bundled, history) == (foreign,)
    assert newer_than_build(bundled, history) == ((foreign,) if should_warn else ())
    assert pending_names(bundled, (*history, earlier, same_timestamp)) == ()
