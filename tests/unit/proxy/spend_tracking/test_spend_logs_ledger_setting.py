from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Final

import pytest

import litellm.proxy.proxy_server as ps
from litellm.proxy.spend_tracking.rust_spend_log_rows import drains_spend_logs_ledger, uses_spend_logs_ledger
from litellm.proxy.spend_tracking.spend_logs_ledger_setting import (
    BACKLOG_BEFORE_ENV,
    capture_spend_logs_ledger_setting,
    note_spend_logs_delivery_stored,
    spend_logs_backlog_before,
    spend_logs_ledger_drains,
    spend_logs_ledger_enabled,
)

_LEDGER_OFF: Final = {"use_spend_logs_ledger": False}
_LEDGER_ON: Final = {"use_spend_logs_ledger": True}


@pytest.fixture(autouse=True)
def no_delivery_stored_by_this_process() -> None:
    note_spend_logs_delivery_stored()()


@pytest.fixture
def captured_off() -> Iterator[None]:
    forget: Final = capture_spend_logs_ledger_setting(_LEDGER_OFF)
    try:
        yield
    finally:
        forget()


@pytest.mark.usefixtures("captured_off")
def test_the_setting_captured_at_startup_outlives_later_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ps, "general_settings", dict(_LEDGER_ON))

    assert spend_logs_ledger_enabled(_LEDGER_ON) is False
    assert uses_spend_logs_ledger() is False


@pytest.mark.parametrize(("settings", "enabled"), [({}, False), (_LEDGER_OFF, False), (_LEDGER_ON, True)])
def test_without_a_startup_capture_the_live_setting_decides(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, bool], enabled: bool
) -> None:
    capture_spend_logs_ledger_setting(_LEDGER_OFF)()
    monkeypatch.setattr(ps, "general_settings", dict(settings))

    assert spend_logs_ledger_enabled(settings) is enabled
    assert uses_spend_logs_ledger() is enabled


@pytest.mark.parametrize(
    ("settings", "behind_rust_gateway", "drains"),
    [
        ({}, False, False),
        (_LEDGER_OFF, False, False),
        ({}, True, True),
        (_LEDGER_OFF, True, True),
        (_LEDGER_ON, False, True),
    ],
)
def test_stored_deliveries_are_applied_only_with_the_setting_on_or_behind_the_rust_gateway(
    settings: dict[str, bool], behind_rust_gateway: bool, drains: bool
) -> None:
    capture_spend_logs_ledger_setting(_LEDGER_OFF)()

    assert spend_logs_ledger_drains(settings, behind_rust_gateway=behind_rust_gateway) is drains


@pytest.mark.parametrize("settings", [{}, _LEDGER_OFF])
def test_a_process_applies_deliveries_once_it_has_stored_one(settings: dict[str, bool]) -> None:
    capture_spend_logs_ledger_setting(_LEDGER_OFF)()
    forget: Final = note_spend_logs_delivery_stored()
    try:
        assert spend_logs_ledger_drains(settings, behind_rust_gateway=False) is True
    finally:
        forget()
    assert spend_logs_ledger_drains(settings, behind_rust_gateway=False) is False


def test_an_unset_setting_captured_at_startup_outlives_later_settings() -> None:
    forget: Final = capture_spend_logs_ledger_setting({})
    try:
        assert spend_logs_ledger_enabled(_LEDGER_ON) is False
    finally:
        forget()


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("2026-12-01T00:00:00Z", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        ("2026-12-01T02:00:00+02:00", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        ("2026-12-01", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        ("", None),
        ("true", None),
    ],
)
def test_the_backlog_time_is_read_as_utc_and_an_unreadable_one_drains_nothing(
    written: str, expected: datetime | None
) -> None:
    assert spend_logs_backlog_before({BACKLOG_BEFORE_ENV: written}) == expected
    assert spend_logs_backlog_before({}) is None


@pytest.mark.parametrize(("written", "drains"), [("2026-12-01T00:00:00Z", True), ("true", False)])
def test_a_process_with_the_ledger_off_applies_stored_deliveries_while_a_backlog_time_is_set(
    monkeypatch: pytest.MonkeyPatch, written: str, drains: bool
) -> None:
    capture_spend_logs_ledger_setting(_LEDGER_OFF)()
    monkeypatch.setattr(ps, "general_settings", dict(_LEDGER_OFF))
    assert drains_spend_logs_ledger() is False

    monkeypatch.setenv(BACKLOG_BEFORE_ENV, written)

    assert drains_spend_logs_ledger() is drains
