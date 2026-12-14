from collections.abc import Callable, Mapping
from typing import Final


class _StartupSetting:
    __slots__ = ("captured", "is_captured")

    def __init__(self) -> None:
        self.captured: bool | None = None
        self.is_captured: bool = False


_STARTUP: Final = _StartupSetting()


def _written_in(settings: Mapping[str, object]) -> bool | None:
    written: Final = settings.get("use_spend_logs_ledger")
    return written if isinstance(written, bool) else None


def capture_spend_logs_ledger_setting(settings: Mapping[str, object]) -> Callable[[], None]:
    _STARTUP.captured = _written_in(settings)
    _STARTUP.is_captured = True

    def forget() -> None:
        _STARTUP.captured = None
        _STARTUP.is_captured = False

    return forget


def _setting(live_settings: Mapping[str, object]) -> bool | None:
    return _STARTUP.captured if _STARTUP.is_captured else _written_in(live_settings)


def spend_logs_ledger_enabled(live_settings: Mapping[str, object]) -> bool:
    """Every request is accounted through the ledger: only when the setting is written as true."""
    return _setting(live_settings) is True


def spend_logs_ledger_drains(live_settings: Mapping[str, object]) -> bool:
    """Stored deliveries are applied: unless the setting is written as false. With it unset the Rust gateway and
    customer usage requests still store deliveries while every other request uses the spend queues."""
    return _setting(live_settings) is not False


__all__ = ["capture_spend_logs_ledger_setting", "spend_logs_ledger_drains", "spend_logs_ledger_enabled"]
