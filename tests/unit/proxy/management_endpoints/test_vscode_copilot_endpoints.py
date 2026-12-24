from datetime import date
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.management_endpoints.vscode_copilot_endpoints import (
    DeveloperStatus,
    developer_status,
    reporting_period,
)

TODAY: Final = date(2026, 12, 23)


@pytest.mark.parametrize(
    ("successful", "failed", "seat_required", "seat_connected", "expected"),
    [
        (3, 0, False, False, DeveloperStatus.CONNECTED),
        (3, 2, False, False, DeveloperStatus.CONNECTED),
        (0, 2, False, False, DeveloperStatus.FAILING),
        (0, 2, True, False, DeveloperStatus.FAILING),
        (0.4, 1.6, False, False, DeveloperStatus.CONNECTED),
        (3, 0, True, False, DeveloperStatus.SEAT_NOT_CONNECTED),
        (3, 1, True, False, DeveloperStatus.SEAT_NOT_CONNECTED),
        (3, 0, True, True, DeveloperStatus.CONNECTED),
        (0, 0, True, True, DeveloperStatus.CONNECTED),
    ],
)
def test_a_developer_is_failing_only_when_their_whole_last_day_failed_and_otherwise_needs_a_seat_when_required(
    successful: float, failed: float, seat_required: bool, seat_connected: bool, expected: DeveloperStatus
) -> None:
    status: Final = developer_status(
        last_day_successful=successful,
        last_day_failed=failed,
        seat_required=seat_required,
        seat_connected=seat_connected,
    )

    assert status is expected


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (None, None, ("2026-11-24", "2026-12-23")),
        (None, date(2026, 12, 1), ("2026-11-02", "2026-12-01")),
        (date(2026, 12, 20), None, ("2026-12-20", "2026-12-23")),
        (date(2026, 12, 23), date(2026, 12, 23), ("2026-12-23", "2026-12-23")),
        (date(2025, 12, 23), date(2026, 12, 23), ("2025-12-23", "2026-12-23")),
    ],
)
def test_the_reporting_period_defaults_to_the_thirty_days_ending_on_its_last_day(
    start: date | None, end: date | None, expected: tuple[str, str]
) -> None:
    assert reporting_period(start, end, TODAY) == expected


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (date(2026, 12, 24), date(2026, 12, 23)),
        (date(2025, 12, 22), date(2026, 12, 23)),
    ],
)
def test_a_reversed_or_longer_than_a_year_period_is_rejected(start: date, end: date) -> None:
    with pytest.raises(HTTPException) as rejected:
        reporting_period(start, end, TODAY)

    assert rejected.value.status_code == 400
