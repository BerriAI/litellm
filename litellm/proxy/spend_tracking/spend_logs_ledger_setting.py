from collections.abc import Callable, Mapping
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger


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
    written: Final = settings.get("use_spend_logs_ledger")
    if written is not None and not isinstance(written, bool):
        verbose_proxy_logger.warning(
            "general_settings.use_spend_logs_ledger is %r instead of true or false. It is read as false when it "
            "parses as false, and as unset otherwise",
            written,
        )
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
    the same: the Rust gateway and customer usage requests store deliveries, every other request uses the spend
    queues."""
    return _setting(live_settings) is True


class _ProcessLedgerUse:
    __slots__ = ("stored",)

    def __init__(self) -> None:
        self.stored: bool = False


_PROCESS: Final = _ProcessLedgerUse()


def note_spend_logs_delivery_stored() -> Callable[[], None]:
    """Records that this process stored a delivery, so it applies deliveries from now on."""
    _PROCESS.stored = True

    def forget() -> None:
        _PROCESS.stored = False

    return forget


def spend_logs_ledger_drains(live_settings: Mapping[str, object], *, behind_rust_gateway: bool) -> bool:
    """Every flush applies stored deliveries in a process with a reason to: the setting is true, the Rust gateway
    serves requests in front of it, or it stored a delivery itself."""
    return spend_logs_ledger_enabled(live_settings) or behind_rust_gateway or _PROCESS.stored


_LAX_BOOL: Final = TypeAdapter(bool)


def _reads_as_false(written: object) -> bool:
    try:
        return _LAX_BOOL.validate_python(written) is False
    except ValidationError:
        return False


def spend_logs_ledger_turned_off(live_settings: Mapping[str, object]) -> bool:
    """Written as false, in the config file or saved through the admin API, the setting leaves stored deliveries alone
    until it is true again. A process with any other value also applies deliveries once it finds one due, which a pod
    of an earlier release that stored a delivery for every request can leave behind."""
    return _STARTUP.captured is False or _reads_as_false(live_settings.get("use_spend_logs_ledger"))


__all__ = [
    "capture_spend_logs_ledger_setting",
    "note_spend_logs_delivery_stored",
    "spend_logs_ledger_drains",
    "spend_logs_ledger_enabled",
    "spend_logs_ledger_turned_off",
]
