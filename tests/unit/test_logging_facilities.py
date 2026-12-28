import json
import logging
from collections.abc import Mapping
from typing import Final

import pytest
from pydantic import ValidationError

from litellm._logging_facilities import (
    LiteLLMStreamHandler,
    LogFacility,
    LoggingSettings,
    apply_facility_levels,
    configure_logging_facilities,
    hold_to_proxy_filters,
    operator_debug_level,
    resolve_facility_levels,
)


def _settings(raw: Mapping[str, object]) -> LoggingSettings:
    return LoggingSettings.model_validate(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param({}, {}, id="nothing configured: every level stays as it is"),
        pytest.param({"level": "warning"}, dict.fromkeys(LogFacility, logging.WARNING), id="global level"),
        pytest.param(
            {"facilities": {"database": "error", "router": "Debug"}},
            {LogFacility.DATABASE: logging.ERROR, LogFacility.ROUTER: logging.DEBUG},
            id="explicit facilities only, the rest untouched",
        ),
        pytest.param(
            {"level": "ERROR", "facilities": {"access": "INFO", "proxy": "DEBUG"}},
            {
                LogFacility.ACCESS: logging.INFO,
                LogFacility.DATABASE: logging.ERROR,
                LogFacility.PROXY: logging.DEBUG,
                LogFacility.ROUTER: logging.ERROR,
                LogFacility.SDK: logging.ERROR,
                LogFacility.SERVER: logging.ERROR,
            },
            id="explicit facility beats the global level",
        ),
    ],
)
def test_resolve_facility_levels_precedence(raw: Mapping[str, object], expected: Mapping[LogFacility, int]):
    assert dict(resolve_facility_levels(_settings(raw))) == expected


@pytest.mark.parametrize(
    "raw",
    [
        {"facilities": {"db": "INFO"}},
        {"facilities": {"access": "VERBOSE"}},
        {"level": "TRACE"},
        {"levels": "INFO"},
    ],
)
def test_logging_settings_rejects_unknown_facilities_levels_and_keys(raw: Mapping[str, object]):
    with pytest.raises(ValidationError):
        LoggingSettings.model_validate(raw)


def _line(record: logging.LogRecord) -> str:
    return f"{record.name}:{record.levelname}:{record.getMessage()}"


class _Collect(LiteLLMStreamHandler):
    def __init__(self, level: int) -> None:
        super().__init__()
        self.setLevel(level)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(_line(record))


class _OperatorHandler(logging.Handler):
    def __init__(self, level: int) -> None:
        super().__init__(level)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(_line(record))


def _isolated_loggers(handler_level: int = logging.WARNING) -> tuple[logging.Manager, _Collect]:
    root: Final = logging.RootLogger(logging.WARNING)
    manager: Final = logging.Manager(root)
    handler: Final = _Collect(handler_level)
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
        manager.getLogger(name).addHandler(handler)
        manager.getLogger(name).propagate = False
    return manager, handler


def test_child_facilities_get_their_own_level_under_the_proxy_logger_and_handler():
    manager, handler = _isolated_loggers()
    apply_facility_levels(
        {LogFacility.PROXY: logging.WARNING, LogFacility.DATABASE: logging.ERROR, LogFacility.ACCESS: logging.INFO},
        get_logger=manager.getLogger,
    )

    manager.getLogger("LiteLLM Proxy").info("proxy info")
    manager.getLogger("LiteLLM Proxy").warning("proxy warning")
    manager.getLogger("LiteLLM Proxy.database").warning("db warning")
    manager.getLogger("LiteLLM Proxy.database").error("db error")
    manager.getLogger("LiteLLM Proxy.access").info("access line")

    assert handler.messages == [
        "LiteLLM Proxy:WARNING:proxy warning",
        "LiteLLM Proxy.database:ERROR:db error",
        "LiteLLM Proxy.access:INFO:access line",
    ]


def test_an_unset_child_facility_keeps_inheriting_the_proxy_level():
    manager, handler = _isolated_loggers()
    apply_facility_levels({LogFacility.PROXY: logging.DEBUG}, get_logger=manager.getLogger)

    manager.getLogger("LiteLLM Proxy.database").debug("db debug")

    assert handler.messages == ["LiteLLM Proxy.database:DEBUG:db debug"]


def test_a_facility_left_out_keeps_the_level_its_logger_already_had():
    manager, _ = _isolated_loggers()
    manager.getLogger("LiteLLM Router").setLevel(logging.DEBUG)
    apply_facility_levels({LogFacility.ACCESS: logging.INFO}, get_logger=manager.getLogger)

    assert manager.getLogger("LiteLLM Router").level == logging.DEBUG
    assert manager.getLogger("LiteLLM Proxy").level == logging.NOTSET


def _server_access_lines(manager: logging.Manager) -> _Collect:
    lines: Final = _Collect(logging.NOTSET)
    manager.getLogger("uvicorn.access").setLevel(logging.INFO)
    manager.getLogger("uvicorn.access").addHandler(lines)
    return lines


@pytest.mark.parametrize("raw", [None, {}, {"facilities": {"database": "ERROR"}}])
def test_without_an_access_level_the_server_access_line_stays_and_the_proxy_writes_none(raw: object):
    manager, handler = _isolated_loggers()
    server_lines: Final = _server_access_lines(manager)
    manager.getLogger("LiteLLM Proxy").setLevel(logging.DEBUG)

    configure_logging_facilities(raw, get_logger=manager.getLogger)
    manager.getLogger("uvicorn.access").info('127.0.0.1:5000 - "GET /key/info HTTP/1.1" 200')
    manager.getLogger("LiteLLM Proxy.access").info("access line")

    assert server_lines.messages == ['uvicorn.access:INFO:127.0.0.1:5000 - "GET /key/info HTTP/1.1" 200']
    assert handler.messages == []


@pytest.mark.parametrize("raw", [{"facilities": {"access": "INFO"}}, {"level": "INFO"}])
def test_an_access_level_turns_on_the_proxy_access_line_and_silences_the_server_one(raw: Mapping[str, object]):
    manager, handler = _isolated_loggers()
    server_lines: Final = _server_access_lines(manager)

    configure_logging_facilities(raw, get_logger=manager.getLogger)
    manager.getLogger("uvicorn.access").info('127.0.0.1:5000 - "GET /key/info HTTP/1.1" 200')
    manager.getLogger("LiteLLM Proxy.access").info("access line")

    assert server_lines.messages == []
    assert handler.messages == ["LiteLLM Proxy.access:INFO:access line"]


def test_configuring_facilities_applies_the_config_block():
    manager, handler = _isolated_loggers()

    configure_logging_facilities({"level": "ERROR", "facilities": {"access": "INFO"}}, get_logger=manager.getLogger)
    manager.getLogger("LiteLLM Proxy").warning("proxy warning")
    manager.getLogger("LiteLLM Proxy.access").info("access line")

    assert handler.messages == ["LiteLLM Proxy.access:INFO:access line"]


def test_turning_on_the_access_log_keeps_every_other_logger_at_the_shared_handlers_own_level():
    manager, handler = _isolated_loggers(handler_level=logging.ERROR)

    configure_logging_facilities({"facilities": {"access": "INFO"}}, get_logger=manager.getLogger)
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "LiteLLM Proxy.database", "LiteLLM Proxy.stdout"):
        manager.getLogger(name).warning("warning")
    manager.getLogger("LiteLLM Proxy").error("proxy error")
    manager.getLogger("LiteLLM Proxy.access").info("access line")

    assert handler.messages == ["LiteLLM Proxy:ERROR:proxy error", "LiteLLM Proxy.access:INFO:access line"]


def test_a_facility_level_leaves_an_operators_own_handler_at_the_operators_level():
    manager, handler = _isolated_loggers()
    operator_handler: Final = _OperatorHandler(logging.ERROR)
    manager.getLogger("LiteLLM Proxy").addHandler(operator_handler)

    configure_logging_facilities({"facilities": {"database": "DEBUG"}}, get_logger=manager.getLogger)
    manager.getLogger("LiteLLM Proxy.database").debug("db debug")
    manager.getLogger("LiteLLM Proxy.database").error("db error")

    assert operator_handler.messages == ["LiteLLM Proxy.database:ERROR:db error"]
    assert handler.messages == ["LiteLLM Proxy.database:DEBUG:db debug", "LiteLLM Proxy.database:ERROR:db error"]


def test_a_reload_without_a_lowered_facility_gives_the_shared_handler_its_own_level_back():
    manager, handler = _isolated_loggers(handler_level=logging.ERROR)

    configure_logging_facilities({"facilities": {"proxy": "INFO"}}, get_logger=manager.getLogger)
    manager.getLogger("LiteLLM Proxy").info("while configured")
    configure_logging_facilities({"facilities": {"router": "INFO"}}, get_logger=manager.getLogger)
    manager.getLogger("LiteLLM Proxy").info("after the reload")
    manager.getLogger("LiteLLM Router").info("router info")

    assert handler.messages == ["LiteLLM Proxy:INFO:while configured", "LiteLLM Router:INFO:router info"]


@pytest.mark.parametrize("raw", [None, {}, {"facilities": {"access": "INFO", "proxy": "WARNING"}}])
def test_database_records_keep_the_proxy_name_until_the_database_facility_has_a_level(raw: object):
    manager, handler = _isolated_loggers()

    configure_logging_facilities(raw, get_logger=manager.getLogger)
    manager.getLogger("LiteLLM Proxy.database").warning("db warning")

    assert handler.messages == ["LiteLLM Proxy:WARNING:db warning"]


@pytest.mark.parametrize("raw", [{"facilities": {"database": "WARNING"}}, {"level": "WARNING"}])
def test_a_database_level_gives_database_records_their_own_name_until_a_reload_drops_it(raw: Mapping[str, object]):
    manager, handler = _isolated_loggers()

    configure_logging_facilities(raw, get_logger=manager.getLogger)
    manager.getLogger("LiteLLM Proxy.database").warning("configured")
    configure_logging_facilities({"facilities": {"router": "WARNING"}}, get_logger=manager.getLogger)
    manager.getLogger("LiteLLM Proxy.database").warning("after the reload")

    assert handler.messages == ["LiteLLM Proxy.database:WARNING:configured", "LiteLLM Proxy:WARNING:after the reload"]


class _DropsARecordSeenTwice(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        seen_before: Final = getattr(record, "seen_by_filter", False)
        record.seen_by_filter = True
        return not seen_before


def test_database_records_follow_the_proxy_loggers_filters_and_its_disabled_flag_until_the_database_has_a_level():
    manager, handler = _isolated_loggers()
    proxy: Final = manager.getLogger("LiteLLM Proxy")
    database: Final = manager.getLogger("LiteLLM Proxy.database")
    shared_filter: Final = _DropsARecordSeenTwice()
    proxy.addFilter(shared_filter)
    database.addFilter(shared_filter)
    proxy.addFilter(lambda record: "pool" not in record.getMessage())
    hold_to_proxy_filters(database, shown_as_proxy=True)

    database.warning("pool exhausted")
    database.warning("connection refused")
    proxy.disabled = True
    database.warning("while the proxy logger is disabled")
    hold_to_proxy_filters(database, shown_as_proxy=False)
    database.warning("pool exhausted once the database has a level")
    database.warning("while the proxy logger is disabled once the database has a level")
    proxy.disabled = False

    assert handler.messages == [
        "LiteLLM Proxy:WARNING:connection refused",
        "LiteLLM Proxy.database:WARNING:while the proxy logger is disabled once the database has a level",
    ]


def test_the_proxy_loggers_filters_hold_for_access_and_database_lines_once_both_have_a_level():
    manager, handler = _isolated_loggers()
    manager.getLogger("LiteLLM Proxy").addFilter(lambda record: "SECRET" not in record.getMessage())

    configure_logging_facilities({"facilities": {"access": "INFO", "database": "INFO"}}, get_logger=manager.getLogger)
    for name in ("LiteLLM Proxy.access", "LiteLLM Proxy.database"):
        manager.getLogger(name).info("SECRET line")
        manager.getLogger(name).info("line")

    assert handler.messages == ["LiteLLM Proxy.access:INFO:line", "LiteLLM Proxy.database:INFO:line"]


@pytest.mark.parametrize("server_logger", ["uvicorn.error", "hypercorn.error", "_granian", "gunicorn.error"])
def test_a_server_level_reaches_the_error_logger_of_every_supported_server(server_logger: str):
    manager, _ = _isolated_loggers()
    lines: Final = _Collect(logging.NOTSET)
    server: Final = manager.getLogger(server_logger)
    server.addHandler(lines)

    configure_logging_facilities({"facilities": {"server": "ERROR"}}, get_logger=manager.getLogger)
    server.warning("worker restarted")
    server.setLevel(logging.INFO)
    server.info("started server process")
    server.error("worker crashed")
    configure_logging_facilities(None, get_logger=manager.getLogger)
    server.info("started server process without a server level")

    assert lines.messages == [
        f"{server_logger}:ERROR:worker crashed",
        f"{server_logger}:INFO:started server process without a server level",
    ]


_DEBUG_FLAG: Final = {"WORKER_CONFIG": json.dumps({"detailed_debug": True, "debug": False})}
_INFO_FLAG: Final = {"WORKER_CONFIG": json.dumps({"detailed_debug": False, "debug": True})}
_NO_FLAGS: Final = {"WORKER_CONFIG": json.dumps({"detailed_debug": False, "debug": False})}


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        pytest.param({}, None, id="nothing asked for"),
        pytest.param(_DEBUG_FLAG, logging.DEBUG, id="--detailed_debug"),
        pytest.param(_INFO_FLAG, logging.INFO, id="--debug"),
        pytest.param({"LITELLM_LOG": "debug"}, logging.DEBUG, id="LITELLM_LOG, any case"),
        pytest.param(_NO_FLAGS | {"LITELLM_LOG": "ERROR"}, logging.ERROR, id="LITELLM_LOG when no flag is on"),
        pytest.param(_INFO_FLAG | {"LITELLM_LOG": "DEBUG"}, logging.INFO, id="a flag beats LITELLM_LOG"),
        pytest.param({"LITELLM_LOG": "verbose"}, None, id="an unknown LITELLM_LOG asks for nothing"),
        pytest.param({"WORKER_CONFIG": "/etc/litellm/worker.json"}, None, id="a WORKER_CONFIG file path has no flags"),
    ],
)
def test_operator_debug_level_reads_the_flags_then_litellm_log(environ: Mapping[str, str], expected: int | None):
    assert operator_debug_level(environ) == expected


def _lines_logged_with(environ: Mapping[str, str], raw: Mapping[str, object]) -> list[str]:
    manager, handler = _isolated_loggers()
    configure_logging_facilities(raw, get_logger=manager.getLogger, environ=environ)
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "LiteLLM Proxy.database", "LiteLLM Proxy.access"):
        manager.getLogger(name).debug("debug line")
        manager.getLogger(name).info("info line")
    return handler.messages


_QUIET_CONFIG: Final = {"level": "ERROR", "facilities": {"access": "WARNING"}}
_DEBUGGED: Final = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "LiteLLM Proxy.database")


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        pytest.param({}, [], id="config alone keeps every facility quiet"),
        pytest.param(
            _DEBUG_FLAG,
            [f"{name}:{level}:{level.lower()} line" for name in _DEBUGGED for level in ("DEBUG", "INFO")],
            id="--detailed_debug shows debug lines",
        ),
        pytest.param(_INFO_FLAG, [f"{name}:INFO:info line" for name in _DEBUGGED], id="--debug shows info lines"),
        pytest.param(
            {"LITELLM_LOG": "DEBUG"},
            [f"{name}:{level}:{level.lower()} line" for name in _DEBUGGED for level in ("DEBUG", "INFO")],
            id="LITELLM_LOG=DEBUG shows debug lines",
        ),
    ],
)
def test_debug_flags_and_litellm_log_beat_a_quieter_configured_level_but_never_turn_on_the_access_log(
    environ: Mapping[str, str], expected: list[str]
):
    assert _lines_logged_with(environ, _QUIET_CONFIG) == expected


@pytest.mark.parametrize("environ", [{"LITELLM_LOG": "ERROR"}, {"LITELLM_LOG": "CRITICAL"}, _INFO_FLAG])
def test_a_quieter_flag_or_litellm_log_never_hides_a_line_the_config_asked_for(environ: Mapping[str, str]):
    lines: Final = _lines_logged_with(environ, {"level": "DEBUG"})

    assert lines == [
        f"{name}:{level}:{level.lower()} line"
        for name in (*_DEBUGGED, "LiteLLM Proxy.access")
        for level in ("DEBUG", "INFO")
    ]


def test_debug_flags_leave_the_server_and_access_facilities_at_their_configured_level():
    levels: Final = resolve_facility_levels(
        _settings({"level": "ERROR", "facilities": {"access": "INFO"}}), logging.DEBUG
    )

    assert levels == {
        LogFacility.ACCESS: logging.INFO,
        LogFacility.DATABASE: logging.DEBUG,
        LogFacility.PROXY: logging.DEBUG,
        LogFacility.ROUTER: logging.DEBUG,
        LogFacility.SDK: logging.DEBUG,
        LogFacility.SERVER: logging.ERROR,
    }


def test_a_facility_the_config_leaves_out_is_left_alone_by_the_debug_flags():
    assert resolve_facility_levels(_settings({"facilities": {"router": "ERROR"}}), logging.DEBUG) == {
        LogFacility.ROUTER: logging.DEBUG
    }
