"""Named logging facilities, each with its own level, configured from the proxy's ``logging_settings`` block."""

import functools
import logging
import os
from collections.abc import Callable, Iterator, Mapping
from enum import Enum
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError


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


OPERATOR_DEBUG_FACILITIES: Final = frozenset(
    {LogFacility.DATABASE, LogFacility.PROXY, LogFacility.ROUTER, LogFacility.SDK}
)
WORKER_CONFIG_ENV: Final = "WORKER_CONFIG"
LITELLM_LOG_ENV: Final = "LITELLM_LOG"


class _WorkerDebugFlags(BaseModel):
    """The two debug flags ``save_worker_config`` writes into ``WORKER_CONFIG`` for every worker."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    detailed_debug: bool | None = None
    debug: bool | None = None


def _worker_debug_flags(environ: Mapping[str, str]) -> _WorkerDebugFlags:
    try:
        return _WorkerDebugFlags.model_validate_json(environ.get(WORKER_CONFIG_ENV, ""))
    except ValidationError:
        return _WorkerDebugFlags()


def operator_debug_level(environ: Mapping[str, str]) -> int | None:
    """The level an operator asked for outside config.yaml: ``--detailed_debug`` is DEBUG, ``--debug`` is INFO, and
    without either flag ``LITELLM_LOG`` names it. The flags reach every worker through ``WORKER_CONFIG``."""
    flags: Final = _worker_debug_flags(environ)
    if flags.detailed_debug is True:
        return logging.DEBUG
    if flags.debug is True:
        return logging.INFO
    wanted: Final = environ.get(LITELLM_LOG_ENV, "").strip().upper()
    return next((level for name, level in _LEVELS.items() if name == wanted), None)


def _with_operator_level(facility: LogFacility, level: int, operator_level: int | None) -> int:
    if operator_level is None or facility not in OPERATOR_DEBUG_FACILITIES:
        return level
    return min(level, operator_level)


def resolve_facility_levels(settings: LoggingSettings, operator_level: int | None = None) -> Mapping[LogFacility, int]:
    """The level to set on each facility. A facility left out keeps whatever level its loggers already have.

    ``operator_level`` (``--detailed_debug``, ``--debug`` or ``LITELLM_LOG``) only ever makes the database, proxy,
    router and sdk facilities more verbose than their configured level, so turning debugging on during an incident
    shows debug lines whatever config.yaml says, while a quiet ``LITELLM_LOG`` never hides a line the config asked
    for. The access and server facilities keep their configured level."""
    resolved: Final = ((facility, _facility_level(facility, settings)) for facility in LogFacility)
    return MappingProxyType(
        {
            facility: _with_operator_level(facility, level, operator_level)
            for facility, level in resolved
            if level is not None
        }
    )


class LiteLLMStreamHandler(logging.StreamHandler):
    """A handler LiteLLM attaches to its own loggers. A facility level lowers only these, since the level of an
    operator's own handler, from ``--log_config`` say, is the operator's to choose."""


def server_logs_debug(settings: LoggingSettings) -> bool:
    """Every server sets its own loggers to INFO when it starts unless its own log level option says otherwise, so a
    DEBUG server level has to reach that option too."""
    return _facility_level(LogFacility.SERVER, settings) == logging.DEBUG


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
) -> Iterator[tuple[LiteLLMStreamHandler, int | None]]:
    for logger, level in loggers:
        for handler in _handlers_reached(logger):
            if isinstance(handler, LiteLLMStreamHandler):
                yield handler, level


def _lowest_configured_level(
    handler: LiteLLMStreamHandler, reached: tuple[tuple[LiteLLMStreamHandler, int | None], ...]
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
    """Set each configured facility's loggers to its level. A LiteLLM handler they reach that would drop those
    records is lowered, but keeps its own level for every logger outside the configured facilities, and gets it back
    once no configured facility needs it lower. Server loggers also drop records under the server level, since each
    server sets its own loggers' levels again when it starts."""
    loggers: Final = tuple((get_logger(name), levels.get(facility)) for name, facility in _facility_loggers())
    for logger, level in loggers:
        if level is not None:
            logger.setLevel(level)
    for name in FACILITY_LOGGERS[LogFacility.SERVER]:
        _hold_server_level(get_logger(name), levels.get(LogFacility.SERVER))
    reached: Final = tuple(_handlers_with_level(loggers))
    for handler in frozenset(handler for handler, _ in reached):
        _set_handler_floor(handler, _lowest_configured_level(handler, reached), levels)


class _ProxyFilters(logging.Filter):
    def __init__(self, logger: logging.Logger, proxy: logging.Logger, *, shown_as_proxy: bool) -> None:
        super().__init__()
        self.logger: Final = logger
        self.proxy: Final = proxy
        self.shown_as_proxy: Final = shown_as_proxy

    def filter(self, record: logging.LogRecord) -> bool | logging.LogRecord:
        if self.shown_as_proxy:
            record.name = self.proxy.name  # rebind-ok: the Filter interface mutates the record
            if self.proxy.disabled:
                return False
        proxy_only: Final = logging.Filterer()
        for record_filter in self.proxy.filters:
            if record_filter not in self.logger.filters:
                proxy_only.addFilter(record_filter)
        return proxy_only.filter(record)


def hold_to_proxy_filters(logger: logging.Logger, *, shown_as_proxy: bool) -> None:
    """Run the proxy logger's filters on a child facility's records too, since Python runs a logger's filters only
    on records logged to that logger. Database records also keep the proxy logger's name and ``disabled`` flag, as
    before the database facility existed, until ``logging_settings`` gives that facility a level."""
    installed: Final = next((f for f in logger.filters if isinstance(f, _ProxyFilters)), None)
    if installed is not None:
        logger.removeFilter(installed)
    proxy: Final = logger.manager.getLogger(PROXY_LOGGER_NAME)
    logger.addFilter(_ProxyFilters(logger, proxy, shown_as_proxy=shown_as_proxy))


def database_facility_configured(get_logger: Callable[[str], logging.Logger] = logging.getLogger) -> bool:
    filters: Final = get_logger(DATABASE_LOGGER_NAME).filters
    return not any(isinstance(f, _ProxyFilters) and f.shown_as_proxy for f in filters)


ACCESS_LOG_OFF: Final = logging.CRITICAL + 1


def configure_logging_facilities(
    raw_settings: object,
    get_logger: Callable[[str], logging.Logger] = logging.getLogger,
    environ: Mapping[str, str] | None = None,
) -> LoggingSettings:
    """Validate the ``logging_settings`` config block (None when absent) and apply its levels.

    The structured access log is opt-in. Only an access level from the block turns it on, and then the server's
    own access line goes off through ``disabled``, since a dictConfig applied in each worker, such as the JSON log
    config or ``--log_config``, hands ``uvicorn.access`` a handler again. ``--detailed_debug``, ``--debug`` and
    ``LITELLM_LOG``, read from ``environ``, win over a quieter configured level, see ``resolve_facility_levels``.
    """
    settings: Final = LoggingSettings.model_validate(raw_settings if raw_settings is not None else {})
    levels: Final = resolve_facility_levels(settings, operator_debug_level(os.environ if environ is None else environ))
    apply_facility_levels(levels, get_logger)
    hold_to_proxy_filters(get_logger(DATABASE_LOGGER_NAME), shown_as_proxy=LogFacility.DATABASE not in levels)
    hold_to_proxy_filters(get_logger(ACCESS_LOGGER_NAME), shown_as_proxy=False)
    if LogFacility.ACCESS in levels:
        get_logger(SERVER_ACCESS_LOGGER_NAME).disabled = True
    else:
        get_logger(ACCESS_LOGGER_NAME).setLevel(ACCESS_LOG_OFF)
    return settings
