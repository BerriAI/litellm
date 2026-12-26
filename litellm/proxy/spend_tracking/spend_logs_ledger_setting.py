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
    """Every request is accounted through the ledger: only when the setting is written as true. Unset and false mean
    the same: only the Rust gateway stores deliveries, and every other request uses the spend queues."""
    return _setting(live_settings) is True


class _ProcessCustomers:
    __slots__ = ("charged",)

    def __init__(self) -> None:
        self.charged: bool = False


_PROCESS: Final = _ProcessCustomers()


def note_customer_organization_charged() -> Callable[[], None]:
    """Records that this process charged a customer organization, whose requests stored deliveries in earlier releases,
    so it applies the ones an upgrade left pending."""
    _PROCESS.charged = True

    def forget() -> None:
        _PROCESS.charged = False

    return forget


def spend_logs_ledger_drains(live_settings: Mapping[str, object], *, behind_rust_gateway: bool) -> bool:
    """Stored deliveries are applied only by a process with a reason to: the setting is true, the Rust gateway serves
    requests in front of it, or it charged a customer organization. Any other process never queries the delivery
    table."""
    return spend_logs_ledger_enabled(live_settings) or behind_rust_gateway or _PROCESS.charged


__all__ = [
    "capture_spend_logs_ledger_setting",
    "note_customer_organization_charged",
    "spend_logs_ledger_drains",
    "spend_logs_ledger_enabled",
]
