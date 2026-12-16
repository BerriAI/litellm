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
    yield logger_name
    parent: Final = logger_name.rpartition(".")[0]
    if parent:
        yield from _dotted_ancestors(parent)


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


def _env_level(env_level: str | None) -> LogLevelName | None:
    upper: Final = (env_level or "").upper()
    return next((name for name in _LEVELS if name == upper), None)


def _facility_level(
    facility: LogFacility, settings: LoggingSettings, env_level: LogLevelName | None
) -> LogLevelName | None:
    explicit: Final = settings.facilities.get(facility)
    if explicit is not None:
        return explicit
    if settings.level is not None:
        return settings.level
    if facility is LogFacility.ACCESS:
        return env_level or "INFO"
    return None


def resolve_facility_levels(settings: LoggingSettings, env_level: str | None) -> Mapping[LogFacility, int]:
    """The level to set on each facility. A facility left out keeps whatever level its loggers already have.

    The access facility always gets one, so the proxy writes an access line per request at the level the
    uvicorn access line used before it: LITELLM_LOG, else INFO.
    """
    parsed_env_level: Final = _env_level(env_level)
    resolved: Final = ((facility, _facility_level(facility, settings, parsed_env_level)) for facility in LogFacility)
    return MappingProxyType({facility: _LEVELS[name] for facility, name in resolved if name is not None})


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


def configure_logging_facilities(
    raw_settings: object, env_level: str | None, get_logger: Callable[[str], logging.Logger] = logging.getLogger
) -> LoggingSettings:
    """Validate the ``logging_settings`` config block (None when absent) and apply its levels.

    The proxy's access facility writes the access log, so the server's own access logger is switched off.
    uvicorn's ``access_log=False`` alone does not hold: a dictConfig applied in each worker afterwards, such as
    the JSON log config or ``--log_config``, hands ``uvicorn.access`` a handler again.
    """
    settings: Final = LoggingSettings.model_validate(raw_settings if raw_settings is not None else {})
    apply_facility_levels(resolve_facility_levels(settings, env_level), get_logger)
    get_logger(SERVER_ACCESS_LOGGER_NAME).disabled = True
    return settings
