import logging
from collections.abc import Iterator
from typing import Final

import pytest

import litellm.proxy.proxy_server as ps
from litellm._logging import verbose_proxy_logger
from litellm.proxy.spend_tracking.rust_spend_log_rows import uses_spend_logs_ledger
from litellm.proxy.spend_tracking.spend_logs_ledger_setting import (
    capture_spend_logs_ledger_setting,
    note_spend_logs_delivery_stored,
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
    ("written", "warned"), [("false", True), (0, True), ("true", True), (False, False), (True, False), (None, False)]
)
def test_a_startup_setting_that_is_not_true_or_false_is_logged_with_how_it_is_read(
    caplog: pytest.LogCaptureFixture, written: object, warned: bool
) -> None:
    caplog.set_level(logging.WARNING, logger=verbose_proxy_logger.name)

    capture_spend_logs_ledger_setting({} if written is None else {"use_spend_logs_ledger": written})()

    messages: Final = tuple(record.getMessage() for record in caplog.records)
    assert messages == (
        (
            f"general_settings.use_spend_logs_ledger is {written!r} instead of true or false. It is read as false "
            "when it parses as false, and as unset otherwise",
        )
        if warned
        else ()
    )
