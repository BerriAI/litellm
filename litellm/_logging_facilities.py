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
        LogFacility.DATABASE: (DATABASE_LOGGER_NAME, "prisma"),
        LogFacility.PROXY: (PROXY_LOGGER_NAME,),
        LogFacility.ROUTER: (ROUTER_LOGGER_NAME,),
        LogFacility.SDK: (SDK_LOGGER_NAME,),
        LogFacility.SERVER: ("uvicorn", "uvicorn.error"),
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


def _loggers_with_level(
    levels: Mapping[LogFacility, int], get_logger: Callable[[str], logging.Logger]
) -> Iterator[tuple[logging.Logger, int]]:
    for facility, level in levels.items():
        for name in FACILITY_LOGGERS[facility]:
            yield get_logger(name), level


def apply_facility_levels(
    levels: Mapping[LogFacility, int], get_logger: Callable[[str], logging.Logger] = logging.getLogger
) -> None:
    """Set each facility's loggers to its level, and lower any handler they reach that would drop those records."""
    loggers: Final = tuple(_loggers_with_level(levels, get_logger))
    for logger, level in loggers:
        logger.setLevel(level)
    for logger, level in loggers:
        for handler in _handlers_reached(logger):
            if handler.level > level:
                handler.setLevel(level)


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
    if LogFacility.ACCESS in levels:
        get_logger(SERVER_ACCESS_LOGGER_NAME).disabled = True
    else:
        get_logger(ACCESS_LOGGER_NAME).setLevel(ACCESS_LOG_OFF)
    return settings
