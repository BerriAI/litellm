from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from litellm.proxy.agent_discovery.health import Stale, health, stale
from litellm.proxy.agent_discovery.records import DiscoverySwitch, Record, Transaction

NOW: Final = datetime(2026, 12, 1, tzinfo=timezone.utc)
FRESH: Final[Mapping[str, object]] = {
    **dict.fromkeys(Record.model_fields),
    "provider": "aws_agentcore",
    "name": "prod",
    "credential_name": "qa",
    "account": "123456789012",
    "project": None,
    "region": "us-east-1",
    "project_number": None,
    "interval_seconds": 300,
    "source_id": uuid4(),
    "revision": 1,
    "inventory_revision": 0,
    "state": "active",
    "due": NOW,
    "result": "succeeded",
    "successful_finish": NOW - timedelta(seconds=5),
    "crashes": 0,
    "failures": 0,
}


def transaction(record: Record, switch: Mapping[str, object]) -> Transaction:
    # Building the view reads no database.
    return Transaction(MagicMock(), DiscoverySwitch.model_validate(switch), NOW, (record,))


@pytest.mark.parametrize(
    ("row", "switch", "expected"),
    [
        ({}, {"stopped": False}, None),
        ({}, {"stopped": True}, "stopped"),
        ({"state": "paused"}, {"stopped": False}, "paused"),
        ({"state": "retired"}, {"stopped": False}, "retired"),
        ({"result": None, "successful_finish": None}, {"stopped": False}, "never_scanned"),
        ({"result": "failed", "error": "denied"}, {"stopped": False}, "failed"),
        ({"result": "cancelled"}, {"stopped": False}, "cancelled"),
        ({"successful_finish": NOW - timedelta(seconds=599)}, {"stopped": False}, None),
        ({"successful_finish": NOW - timedelta(seconds=600)}, {"stopped": False}, "overdue"),
        ({}, {"stopped": False, "resumed_at": NOW.isoformat()}, "awaiting_resume"),
    ],
)
def test_stale_values(row: Mapping[str, object], switch: Mapping[str, object], expected: Stale | None) -> None:
    record: Final = Record.from_row({**FRESH, **row})
    assert stale(transaction(record, switch), record) == expected


@pytest.mark.parametrize(("retry_after", "shown"), [(NOW + timedelta(seconds=60), True), (NOW, False), (None, False)])
def test_a_source_shows_only_a_future_wait_and_no_claim_internals(retry_after: datetime | None, shown: bool) -> None:
    record: Final = Record.from_row({**FRESH, "retry_after": retry_after})
    (source,) = health(transaction(record, {"stopped": False})).sources
    assert source.retry_after == (retry_after if shown else None)
    assert source.eligible == (retry_after if shown else NOW)
    assert (source.scope, source.scanning) == (record.source.scope, False)
    assert (
        not {"scan_id", "expires", "crashes", "failures", "installation_id", "sync_requested"}
        & source.model_dump().keys()
    )
