from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from litellm.proxy.agent_discovery.records import DiscoverySwitch, Quotas, Record, Transaction

NOW: Final = datetime(2026, 12, 1, tzinfo=timezone.utc)
SCAN: Final = uuid4()
ROW: Final[Mapping[str, object]] = {
    **dict.fromkeys(Record.model_fields),
    "provider": "aws_agentcore",
    "name": "prod",
    "identity_ref": "qa",
    "account": "123456789012",
    "project": None,
    "region": "us-east-1",
    "project_number": None,
    "interval_seconds": 300,
    "source_id": uuid4(),
    "installation_id": uuid4(),
    "revision": 1,
    "inventory_revision": 0,
    "state": "active",
    "due": NOW,
    "scan_id": SCAN,
    "expires": NOW + timedelta(seconds=30),
    "crashes": 0,
    "failures": 0,
}


def transaction(record: Record, stopped: bool = False) -> Transaction:
    return Transaction(MagicMock(), record.installation_id, DiscoverySwitch(stopped=stopped), NOW, (record,))


def test_stored_row_keeps_its_source_settings_and_scan_state() -> None:
    record: Final = Record.from_row(ROW)
    assert (record.source.account, record.source.region, record.scan_id) == ("123456789012", "us-east-1", SCAN)


@pytest.mark.parametrize(
    ("requested", "turn"),
    [(None, NOW), (NOW - timedelta(seconds=1), NOW - timedelta(seconds=1)), (NOW + timedelta(seconds=1), NOW)],
    ids=["schedule", "earlier_sync", "later_sync"],
)
def test_turn_is_the_earlier_of_the_schedule_and_a_sync_request(requested: datetime | None, turn: datetime) -> None:
    assert Record.from_row({**ROW, "sync_requested": requested}).turn == turn


@pytest.mark.parametrize(
    "patch",
    [
        {"state": "deleted"},
        {"result": "unknown"},
        {"error": "exploded"},
        {"account": "123"},
        {"revision": "1"},
        {"due": None},
        {"crashes": -1},
        {"failures": -1},
    ],
)
def test_corrupt_row_is_rejected(patch: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError):
        Record.from_row({**ROW, **patch})


@pytest.mark.parametrize(
    ("patch", "stopped", "owned"),
    [
        ({}, False, True),
        ({}, True, False),
        ({"state": "paused"}, False, False),
        ({"scan_id": uuid4()}, False, False),
        ({"expires": NOW}, False, False),
        ({"expires": None}, False, False),
    ],
    ids=["current", "stopped", "paused", "another_scan", "expired", "no_claim"],
)
def test_scan_owns_only_a_current_claim_on_an_active_source(
    patch: Mapping[str, object], stopped: bool, owned: bool
) -> None:
    record: Final = Record.from_row({**ROW, **patch})
    assert transaction(record, stopped).owns(record, SCAN) is owned


def test_record_from_an_earlier_transaction_owns_nothing() -> None:
    assert not transaction(Record.from_row(ROW)).owns(Record.from_row(ROW), SCAN)


@pytest.mark.parametrize(
    "switch",
    [
        {"stopped": True, "stopped_at": "not-a-time"},
        {"stopped": True, "stopped_at": "2026-12-01T12:34:56"},
        {"stopped": False, "stopped_at": "2026-12-01T12:34:56Z"},
        {"stopped": True, "resumed_at": "2026-12-01T12:34:56Z"},
        {"stopped": "false"},
    ],
)
def test_corrupt_switch_is_rejected(switch: Mapping[str, object]) -> None:
    with pytest.raises(ValidationError):
        DiscoverySwitch.model_validate(switch)


@pytest.mark.parametrize(("stopped", "eligible"), [(False, NOW + timedelta(hours=2)), (True, None)])
def test_readiness_needs_only_the_switch_and_the_records(stopped: bool, eligible: datetime | None) -> None:
    waiting: Final = Record.from_row({**ROW, "state": "retired", "retry_after": NOW + timedelta(hours=2)})
    due: Final = Record.from_row({**ROW, "source_id": uuid4(), "retry_after": NOW + timedelta(hours=1)})
    quotas: Final = Quotas.of(DiscoverySwitch(stopped=stopped), (waiting, due))
    assert (quotas.eligible(due), quotas.eligible(waiting)) == (eligible, None)
