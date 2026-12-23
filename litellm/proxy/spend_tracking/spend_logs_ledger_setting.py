from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from functools import lru_cache
from typing import Final

from litellm._logging import verbose_proxy_logger

BACKLOG_BEFORE_ENV: Final = "LITELLM_ACCOUNTING_DELIVERY_BACKLOG_BEFORE"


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
    """Stored deliveries are applied only by a process with a reason to: the setting is true, the Rust gateway serves
    requests in front of it, or it stored a delivery itself. Any other process never queries the delivery table."""
    return spend_logs_ledger_enabled(live_settings) or behind_rust_gateway or _PROCESS.stored


@lru_cache(maxsize=4)
def _instant(written: str) -> datetime | None:
    try:
        parsed: Final = datetime.fromisoformat(written.strip().replace("Z", "+00:00"))
    except ValueError:
        verbose_proxy_logger.error(
            "%s=%r is not an ISO 8601 time, so stored deliveries are left as they are", BACKLOG_BEFORE_ENV, written
        )
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def spend_logs_backlog_before(environ: Mapping[str, str]) -> datetime | None:
    """The time an operator set to drain a leftover backlog: a process with it applies stored deliveries whatever
    the setting says, and a request that started before it adds to spend totals and daily usage but to no budget
    window."""
    written: Final = environ.get(BACKLOG_BEFORE_ENV)
    return _instant(written) if written else None


__all__ = [
    "BACKLOG_BEFORE_ENV",
    "capture_spend_logs_ledger_setting",
    "note_spend_logs_delivery_stored",
    "spend_logs_backlog_before",
    "spend_logs_ledger_drains",
    "spend_logs_ledger_enabled",
]
