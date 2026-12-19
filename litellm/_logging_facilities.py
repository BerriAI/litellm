"""Named logging facilities, each with its own level, configured from the proxy's ``logging_settings`` block."""

import functools
import logging
from collections.abc import Callable, Iterator, Mapping
from enum import Enum
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


class LogFacility(str, Enum):
    ACCESS = "access"
    DATABASE = "database"
    PROXY = "proxy"
    ROUTER = "router"
    SDK = "sdk"
    SERVER = "server"


SDK_LOGGER_NAME: Final = "LiteLLM"
ROUTER_LOGGER_NAME: Final = "LiteLLM Router"
PROXY_LOGGER_NAME: Final = "LiteLLM Proxy"
ACCESS_LOGGER_NAME: Final = f"{PROXY_LOGGER_NAME}.access"
SERVER_ACCESS_LOGGER_NAME: Final = "uvicorn.access"
DATABASE_LOGGER_NAME: Final = f"{PROXY_LOGGER_NAME}.database"

FACILITY_LOGGERS: Final[Mapping[LogFacility, tuple[str, ...]]] = MappingProxyType(
    {
        LogFacility.ACCESS: (ACCESS_LOGGER_NAME, SERVER_ACCESS_LOGGER_NAME),
        LogFacility.DATABASE: (DATABASE_LOGGER_NAME,),
        LogFacility.PROXY: (PROXY_LOGGER_NAME,),
        LogFacility.ROUTER: (ROUTER_LOGGER_NAME,),
        LogFacility.SDK: (SDK_LOGGER_NAME,),
        LogFacility.SERVER: ("uvicorn", "uvicorn.error", "hypercorn.error", "_granian", "gunicorn.error"),
    }
)


def _facility_loggers() -> Iterator[tuple[str, LogFacility]]:
    for facility, names in FACILITY_LOGGERS.items():
        for name in names:
            yield name, facility


_FACILITY_BY_LOGGER: Final[Mapping[str, LogFacility]] = MappingProxyType(dict(_facility_loggers()))


def _dotted_ancestors(logger_name: str) -> Iterator[str]:
    parts: Final = logger_name.split(".")
    return (".".join(parts[:end]) for end in range(len(parts), 0, -1))


@functools.lru_cache(maxsize=1024)
def facility_of(logger_name: str) -> LogFacility | None:
    """The facility of the nearest configured logger at or above ``logger_name`` in the dotted hierarchy."""
    return next(
        (facility for name in _dotted_ancestors(logger_name) if (facility := _FACILITY_BY_LOGGER.get(name))), None
    )


LogLevelName: TypeAlias = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_LEVELS: Final[Mapping[LogLevelName, int]] = MappingProxyType(
    {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
)


def _upper(value: object) -> object:
    return value.upper() if isinstance(value, str) else value


ConfiguredLevel: TypeAlias = Annotated[LogLevelName, BeforeValidator(_upper)]


class LoggingSettings(BaseModel):
    """The ``logging_settings`` block of the proxy config. Every field unset keeps today's levels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    level: ConfiguredLevel | None = Field(
        None, description="Level for every facility without a level of its own. Unset keeps LITELLM_LOG and --debug."
    )
    facilities: Mapping[LogFacility, ConfiguredLevel] = Field(
        default_factory=lambda: MappingProxyType({}),
        description="Per-facility levels: access, database, proxy, router, sdk, server.",
    )


def _facility_level(facility: LogFacility, settings: LoggingSettings) -> int | None:
    explicit: Final = settings.facilities.get(facility)
    name: Final = explicit if explicit is not None else settings.level
    return None if name is None else _LEVELS[name]


def resolve_facility_levels(settings: LoggingSettings) -> Mapping[LogFacility, int]:
    """The level to set on each facility. A facility left out keeps whatever level its loggers already have."""
    resolved: Final = ((facility, _facility_level(facility, settings)) for facility in LogFacility)
    return MappingProxyType({facility: level for facility, level in resolved if level is not None})


def _handlers_reached(logger: logging.Logger) -> Iterator[logging.Handler]:
    yield from logger.handlers
    if logger.propagate and logger.parent is not None:
        yield from _handlers_reached(logger.parent)


def _configured_levels_at_or_above(logger_name: str, levels: Mapping[LogFacility, int]) -> Iterator[int]:
    facilities: Final = (_FACILITY_BY_LOGGER.get(name) for name in _dotted_ancestors(logger_name))
    return (levels[facility] for facility in facilities if facility is not None and facility in levels)


class _FacilityLevelFilter(logging.Filter):
    """Holds a lowered handler at its own level for records from loggers outside the configured facilities."""

    def __init__(self, handler_level: int, levels: Mapping[LogFacility, int]) -> None:
        super().__init__()
        self.handler_level: Final = handler_level
        self.levels: Final = levels

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= next(_configured_levels_at_or_above(record.name, self.levels), self.handler_level)


def _facility_filter_of(handler: logging.Handler) -> _FacilityLevelFilter | None:
    return next((f for f in handler.filters if isinstance(f, _FacilityLevelFilter)), None)


def _set_handler_floor(handler: logging.Handler, lowest: int | None, levels: Mapping[LogFacility, int]) -> None:
    installed: Final = _facility_filter_of(handler)
    own_level: Final = handler.level if installed is None else installed.handler_level
    if installed is not None:
        handler.removeFilter(installed)
    if lowest is None or lowest >= own_level:
        handler.setLevel(own_level)
        return
    handler.setLevel(lowest)
    handler.addFilter(_FacilityLevelFilter(own_level, levels))


def _handlers_with_level(
    loggers: tuple[tuple[logging.Logger, int | None], ...],
) -> Iterator[tuple[logging.Handler, int | None]]:
    for logger, level in loggers:
        for handler in _handlers_reached(logger):
            yield handler, level


def _lowest_configured_level(
    handler: logging.Handler, reached: tuple[tuple[logging.Handler, int | None], ...]
) -> int | None:
    return min((level for other, level in reached if other is handler and level is not None), default=None)


class _ServerLevelFloor(logging.Filter):
    def __init__(self, level: int) -> None:
        super().__init__()
        self.level: Final = level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self.level


def _hold_server_level(logger: logging.Logger, level: int | None) -> None:
    installed: Final = next((f for f in logger.filters if isinstance(f, _ServerLevelFloor)), None)
    if installed is not None:
        logger.removeFilter(installed)
    if level is not None:
        logger.addFilter(_ServerLevelFloor(level))


def apply_facility_levels(
    levels: Mapping[LogFacility, int], get_logger: Callable[[str], logging.Logger] = logging.getLogger
) -> None:
    """Set each configured facility's loggers to its level. A handler they reach that would drop those records is
    lowered, but keeps its own level for every logger outside the configured facilities, and gets it back once no
    configured facility needs it lower. Server loggers also drop records under the server level, since each server
    sets its own loggers' levels again when it starts."""
    loggers: Final = tuple((get_logger(name), levels.get(facility)) for name, facility in _facility_loggers())
    for logger, level in loggers:
        if level is not None:
            logger.setLevel(level)
    for name in FACILITY_LOGGERS[LogFacility.SERVER]:
        _hold_server_level(get_logger(name), levels.get(LogFacility.SERVER))
    reached: Final = tuple(_handlers_with_level(loggers))
    for handler in frozenset(handler for handler, _ in reached):
        _set_handler_floor(handler, _lowest_configured_level(handler, reached), levels)


class _ShownAs(logging.Filter):
    def __init__(self, logger: logging.Logger, shown_as: logging.Logger) -> None:
        super().__init__()
        self.logger: Final = logger
        self.shown_as: Final = shown_as

    def filter(self, record: logging.LogRecord) -> bool | logging.LogRecord:
        record.name = self.shown_as.name  # rebind-ok: the Filter interface mutates the record
        if self.shown_as.disabled:
            return False
        shown_as_only: Final = logging.Filterer()
        for record_filter in self.shown_as.filters:
            if record_filter not in self.logger.filters:
                shown_as_only.addFilter(record_filter)
        return shown_as_only.filter(record)


def show_database_records_as_proxy(database_logger: logging.Logger, *, shown: bool) -> None:
    """Database records keep the proxy logger's name, ``disabled`` flag, and filters, as before the database
    facility existed, until ``logging_settings`` gives that facility a level."""
    installed: Final = next((f for f in database_logger.filters if isinstance(f, _ShownAs)), None)
    if installed is not None:
        database_logger.removeFilter(installed)
    if shown:
        database_logger.addFilter(_ShownAs(database_logger, database_logger.manager.getLogger(PROXY_LOGGER_NAME)))


def database_facility_configured(get_logger: Callable[[str], logging.Logger] = logging.getLogger) -> bool:
    return not any(isinstance(f, _ShownAs) for f in get_logger(DATABASE_LOGGER_NAME).filters)


ACCESS_LOG_OFF: Final = logging.CRITICAL + 1


def configure_logging_facilities(
    raw_settings: object, get_logger: Callable[[str], logging.Logger] = logging.getLogger
) -> LoggingSettings:
    """Validate the ``logging_settings`` config block (None when absent) and apply its levels.

    The structured access log is opt-in. Only an access level from the block turns it on, and then the server's
    own access line goes off through ``disabled``, since a dictConfig applied in each worker, such as the JSON log
    config or ``--log_config``, hands ``uvicorn.access`` a handler again.
    """
    settings: Final = LoggingSettings.model_validate(raw_settings if raw_settings is not None else {})
    levels: Final = resolve_facility_levels(settings)
    apply_facility_levels(levels, get_logger)
    show_database_records_as_proxy(get_logger(DATABASE_LOGGER_NAME), shown=LogFacility.DATABASE not in levels)
    if LogFacility.ACCESS in levels:
        get_logger(SERVER_ACCESS_LOGGER_NAME).disabled = True
    else:
        get_logger(ACCESS_LOGGER_NAME).setLevel(ACCESS_LOG_OFF)
    return settings
