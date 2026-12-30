import ast
import asyncio
import base64
import contextlib
import dataclasses
import json
import logging
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from types import TracebackType
from typing import Final, List

import pytest
from fastapi import HTTPException
from pydantic import BaseModel, computed_field

import litellm
from litellm._logging import (
    _COLOR_LOG_FORMAT,
    _MAX_SCRUBBED_ACCESS_ARG,
    _PLAIN_LOG_FORMAT,
    ALL_LOGGERS,
    AccessLogPathFilter,
    AccessLogRedactionFilter,
    CorrelationContextFilter,
    RUST_FIELDS_RECORD_ATTR,
    CorrelationPlainFormatter,
    DiagnosticProcessingFilter,
    JsonFormatter,
    LevelRoutingStreamHandler,
    SecretRedactionFilter,
    StdoutLogTruncationFilter,
    _get_uvicorn_json_log_config,
    _initialize_loggers_with_handler,
    _parse_env_flag,
    _plain_log_format,
    _stdout_truncation_marker,
    drain_rust_log_lines,
    print_startup_message,
    print_startup_warning,
    turn_on_json,
    format_base64_size,
    session_id_var,
    set_session_id,
    set_trace_id,
    trace_id_var,
    verbose_logger,
    verbose_proxy_logger,
    verbose_router_logger,
)
from litellm.constants import LITELLM_TRUNCATED_PAYLOAD_FIELD
from litellm.proxy.common_utils.banner import LITELLM_BANNER
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils import secret_redaction
from litellm.types.utils import StandardLoggingPayload


class CacheHitCustomLogger(CustomLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logged_standard_logging_payloads: List[StandardLoggingPayload] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        standard_logging_payload = kwargs.get("standard_logging_object", None)
        if standard_logging_payload:
            self.logged_standard_logging_payloads.append(standard_logging_payload)


def test_json_mode_emits_one_record_per_logger(capfd):
    # Turn on JSON logging
    turn_on_json()
    # Make sure our loggers will emit INFO-level records
    for lg in (verbose_logger, verbose_router_logger, verbose_proxy_logger):
        lg.setLevel(logging.INFO)

    # Log one message from each logger at different levels
    verbose_logger.info("first info")
    verbose_router_logger.info("second info from router")
    verbose_proxy_logger.info("third info from proxy")

    # All three records are INFO, so they must route to stdout and none to stderr
    out, err = capfd.readouterr()
    assert [raw for raw in err.splitlines() if raw.strip()] == []
    lines = [raw for raw in out.splitlines() if raw.strip()]

    # Expect exactly three JSON lines
    assert len(lines) == 3, f"got {len(lines)} lines, want 3: {lines!r}"

    # Each line must be valid JSON with the required fields
    for line in lines:
        obj = json.loads(line)
        assert "message" in obj, "`message` key missing"
        assert "level" in obj, "`level` key missing"
        assert "timestamp" in obj, "`timestamp` key missing"


@pytest.mark.parametrize(
    ("litellm_log", "want_info_lines"),
    [("INFO", 2), ("DEBUG", 2), (None, 0)],
)
def test_json_mode_root_logger_honours_litellm_log(monkeypatch, capfd, litellm_log, want_info_lines):
    root: Final = logging.getLogger()
    saved_level: Final = root.level
    saved_handlers: Final = list(root.handlers)
    saved_propagate: Final = root.propagate
    if litellm_log is None:
        monkeypatch.delenv("LITELLM_LOG", raising=False)
    else:
        monkeypatch.setenv("LITELLM_LOG", litellm_log)
    try:
        turn_on_json()
        logging.getLogger("some.third.party").info("library info line")
        logging.info("root info line")
        logging.getLogger("some.third.party").warning("library warning line")
        out, err = capfd.readouterr()
    finally:
        root.handlers.clear()
        root.handlers.extend(saved_handlers)
        root.setLevel(saved_level)
        root.propagate = saved_propagate

    records = [json.loads(line) for line in (out + err).splitlines() if line.strip()]
    info_records = [r for r in records if r["level"] == "INFO"]
    assert len(info_records) == want_info_lines, records
    if want_info_lines:
        assert {r["message"] for r in info_records} == {"library info line", "root info line"}
        assert {r["component"] for r in info_records} == {"some.third.party", "root"}
    assert [r["message"] for r in records if r["level"] == "WARNING"] == ["library warning line"]


def test_json_formatter_parses_embedded_json_message():
    """
    Test that JsonFormatter parses embedded JSON in the message field and promotes
    sub-fields to first-class JSON properties for downstream querying.
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.DEBUG,
        pathname="",
        lineno=0,
        msg='{"event": "giveup", "exception": "Connection failed", "model_name": "gpt-4"}',
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    # Standard fields preserved
    assert "message" in obj
    assert obj["level"] == "DEBUG"
    assert "timestamp" in obj
    # Embedded JSON fields promoted to top-level for querying
    assert obj["event"] == "giveup"
    assert obj["exception"] == "Connection failed"
    assert obj["model_name"] == "gpt-4"


def test_json_formatter_includes_extra_attributes():
    """
    Test that JsonFormatter includes extra attributes from logger.debug("msg", extra={...}).
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.DEBUG,
        pathname="",
        lineno=0,
        msg="POST Request Sent from LiteLLM",
        args=(),
        exc_info=None,
    )
    record.api_base = "https://api.openai.com"
    record.authorization = "Bearer sk-***"
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["message"] == "POST Request Sent from LiteLLM"
    assert obj["api_base"] == "https://api.openai.com"
    assert obj["authorization"] == "Bearer sk-***"


def test_json_formatter_plain_message_unchanged():
    """
    Test that non-JSON messages are passed through as-is in the message field.
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Cache hit!",
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["message"] == "Cache hit!"
    assert "event" not in obj
    assert "exception" not in obj


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            "Selected deployment for model text-embedding-3-large: {'id': 'a624b057aec64ada48311', 'db_model': False}",
            id="proxy_dict_repr",
        ),
        pytest.param(
            "Exception occured - litellm_call_id={'component': 'forged', 'litellm_call_id': 'x', 'injected': 1} - "
            "400: {'error': 'Invalid model name'}",
            id="dict_shaped_call_id",
        ),
        pytest.param(
            "The requested model '}{'error':'forged-by-model','injected':1}' is not available",
            id="brace_model_name_inside_quotes",
        ),
    ],
)
def test_json_formatter_never_lifts_fields_out_of_a_dict_inside_message_text(message: str) -> None:
    obj: Final = json.loads(JsonFormatter().format(_make_record(logging.ERROR, message)))
    assert set(obj) == {"message", "level", "severity", "timestamp", "component", "logger", "facility"}
    assert obj["message"] == message
    assert obj["component"] == "LiteLLM Router"


def test_json_formatter_output_stays_parseable_when_a_secret_is_redacted():
    """Redaction must collapse the value only, never the surrounding JSON member.

    Redacting the serialized document turned '"api_key": "sk-..."' into a bare
    REDACTED token, so the line stopped being valid JSON entirely.
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="calling deployment",
        args=(),
        exc_info=None,
    )
    record.deployment = {
        "api_key": "sk-abcdefghijklmnopqrstuvwxyz0123456789",
        "aws_secret_access_key": "wJalrXUtnFEMIQAfakeKEYbPxRfiCYEXAMPLEKEY",
        "aws_region_name": "us-east-1",
        "nested": {"tokens": ["Bearer abcdefghijklmnop", "keep-me"]},
    }

    obj = json.loads(formatter.format(record))

    assert obj["deployment"]["api_key"] == "REDACTED"
    assert obj["deployment"]["aws_secret_access_key"] == "REDACTED"
    # Non-secret siblings stay legible so the logs remain useful
    assert obj["deployment"]["aws_region_name"] == "us-east-1"
    assert obj["deployment"]["nested"]["tokens"] == ["REDACTED", "keep-me"]


def test_json_formatter_includes_component_field():
    """
    Test that JsonFormatter always emits a 'component' field equal to the logger name.
    This allows filtering by component (e.g. "LiteLLM Proxy") in Datadog / third-party log services.
    """
    formatter = JsonFormatter()
    for logger_name in ("LiteLLM Proxy", "LiteLLM Router", "LiteLLM"):
        record = logging.LogRecord(
            name=logger_name,
            level=logging.ERROR,
            pathname="proxy_server.py",
            lineno=42,
            msg="something went wrong",
            args=(),
            exc_info=None,
        )
        output = formatter.format(record)
        obj = json.loads(output)
        assert obj["component"] == logger_name, f"Expected component={logger_name!r}, got {obj.get('component')!r}"


def test_json_formatter_includes_logger_field():
    """
    Test that JsonFormatter always emits a 'logger' field with filename:lineno.
    This allows pinpointing the exact source of a log line in third-party services.
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM Proxy",
        level=logging.INFO,
        pathname="/app/litellm/proxy/proxy_server.py",
        lineno=123,
        msg="request received",
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["logger"] == "proxy_server.py:123", f"Expected logger='proxy_server.py:123', got {obj['logger']!r}"


def test_json_formatter_extra_component_not_overwritten():
    """
    User-supplied extra={"component": "..."} must not be silently dropped.
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM Proxy",
        level=logging.INFO,
        pathname="proxy_server.py",
        lineno=1,
        msg="event",
        args=(),
        exc_info=None,
    )
    record.component = "auth-service"
    obj = json.loads(formatter.format(record))
    assert obj["component"] == "auth-service", f"User-supplied component was overwritten, got {obj['component']!r}"


@pytest.mark.parametrize("level", (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL))
def test_json_formatter_severity_is_the_record_level(level: int):
    """Cloud Run promotes a top-level `severity` to the entry's severity, so it must be the record's own level
    even when the message or an extra carries a `severity` key of its own."""
    record: Final = logging.LogRecord(
        name="LiteLLM",
        level=level,
        pathname="",
        lineno=0,
        msg='{"severity": "NOTICE"}',
        args=(),
        exc_info=None,
    )
    record.severity = "ALERT"
    obj: Final = json.loads(JsonFormatter().format(record))
    assert (obj["level"], obj["severity"]) == (logging.getLevelName(level), logging.getLevelName(level))


def test_initialize_loggers_with_handler_sets_propagate_false():
    """
    Test that the initialize_loggers_with_handler function sets propagate to False for all loggers
    """
    # Initialize loggers with the test handler
    _initialize_loggers_with_handler(logging.StreamHandler())

    # Check that propagate is set to False for all loggers
    for logger in ALL_LOGGERS:
        assert logger.propagate is False, (
            f"Logger {logger.name} has propagate set to {logger.propagate}, expected False"
        )


@pytest.mark.asyncio
async def test_cache_hit_includes_custom_llm_provider():
    """
    Test that when there's a cache hit, the standard logging payload includes the custom_llm_provider
    """
    # Set up caching and custom logger
    litellm.cache = litellm.Cache()
    test_custom_logger = CacheHitCustomLogger()
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []
    litellm.callbacks = [test_custom_logger]

    try:
        # First call - should be a cache miss
        response1 = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test cache hit message"}],
            mock_response="test response",
            caching=True,
        )

        # Wait for logging to complete
        await asyncio.sleep(0.5)

        # Second identical call - should be a cache hit
        response2 = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test cache hit message"}],
            mock_response="test response",
            caching=True,
        )

        # Wait for logging to complete
        await asyncio.sleep(0.5)

        # Verify we have logged events
        assert len(test_custom_logger.logged_standard_logging_payloads) >= 2, (
            f"Expected at least 2 logged events, got {len(test_custom_logger.logged_standard_logging_payloads)}"
        )

        # Find the cache hit event (should be the second call)
        cache_hit_payload = None
        for payload in test_custom_logger.logged_standard_logging_payloads:
            if payload.get("cache_hit") is True:
                cache_hit_payload = payload
                break

        # Verify cache hit event was found
        assert cache_hit_payload is not None, "No cache hit event found in logged payloads"

        # Verify custom_llm_provider is included in the cache hit payload
        assert "custom_llm_provider" in cache_hit_payload, (
            "custom_llm_provider missing from cache hit standard logging payload"
        )

        # Verify custom_llm_provider has a valid value (should be "openai" for gpt-3.5-turbo)
        custom_llm_provider = cache_hit_payload["custom_llm_provider"]
        assert custom_llm_provider is not None and custom_llm_provider != "", (
            f"custom_llm_provider should not be None or empty, got: {custom_llm_provider}"
        )

        print(
            f"Cache hit standard logging payload with custom_llm_provider: {custom_llm_provider}",
            json.dumps(cache_hit_payload, indent=2),
        )

    finally:
        # Clean up
        litellm.callbacks = original_callbacks
        litellm.cache = None


LITELLM_LOGGER_NAMES = frozenset(
    {"verbose_logger", "verbose_proxy_logger", "verbose_router_logger", "logger", "logging"}
)
LOG_LEVEL_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical"})
LITELLM_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "litellm"
NON_SDK_SOURCE_DIRS: Final = frozenset(
    {"cli", "deploy", "enterprise", "packaging", "proxy-extras", "runtime", "rust", "scripts", "ui", "vscode-extension"}
)


def _sdk_source_files() -> tuple[Path, ...]:
    return tuple(
        path
        for path in sorted(LITELLM_PACKAGE_ROOT.rglob("*.py"))
        if path.relative_to(LITELLM_PACKAGE_ROOT).parts[0] not in NON_SDK_SOURCE_DIRS
    )


def _receiver_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_logging_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in LOG_LEVEL_METHODS
        and _receiver_name(node.func.value) in LITELLM_LOGGER_NAMES
    )


def _has_format_spec(message: ast.JoinedStr) -> bool:
    return any(isinstance(value, ast.FormattedValue) and value.format_spec is not None for value in message.values)


def _eager_logging_calls(source: str, path: Path) -> tuple[str, ...]:
    return tuple(
        f"{path}:{node.lineno}"
        for node in ast.walk(ast.parse(source))
        if _is_logging_call(node)
        and node.args
        and isinstance(node.args[0], ast.JoinedStr)
        and not _has_format_spec(node.args[0])
    )


def test_logging_calls_do_not_build_their_message_eagerly():
    """A discarded log record must not have cost anything to build.

    `log.debug(f"payload: {body}")` interpolates before the call runs, so the message is
    built and thrown away on every request the level filters out; `log.debug("payload: %s", body)`
    defers that to `record.getMessage()`, which only runs once the record passes the level check.

    f-strings carrying a format spec are exempt: `%`-style has no faithful equivalent for
    specs like `{ratio:.1%}`, and those sites interpolate scalars rather than payloads.
    """
    offenders = tuple(
        offender
        for path in _sdk_source_files()
        for offender in _eager_logging_calls(
            path.read_text(encoding="utf-8"), path.relative_to(LITELLM_PACKAGE_ROOT.parent)
        )
    )

    assert offenders == (), (
        "these logging calls build their message eagerly; pass the values as %-style arguments instead:\n"
        + "\n".join(offenders)
    )


class _JsonCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.formatter = JsonFormatter()
        self.records: list[dict] = []
        self.addFilter(CorrelationContextFilter())

    def emit(self, record):
        self.records.append(json.loads(self.formatter.format(record)))


def _make_capture_logger(name: str) -> tuple[logging.Logger, _JsonCapture]:
    lg = logging.getLogger(name)
    cap = _JsonCapture()
    lg.addHandler(cap)
    lg.setLevel(logging.DEBUG)
    return lg, cap


def test_trace_id_injected_into_json_record(monkeypatch):
    """trace_id set via set_trace_id() appears in every JSON record in that context."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_capture_logger("test.trace_inject")
    set_trace_id("trace-abc-123")
    try:
        lg.info("test message")
        assert len(cap.records) == 1
        assert cap.records[0]["trace_id"] == "trace-abc-123"
    finally:
        trace_id_var.set("")


def test_session_id_injected_when_set(monkeypatch):
    """session_id set via set_session_id() appears in JSON record."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_capture_logger("test.session_inject")
    set_session_id("sess-xyz-456")
    try:
        lg.info("another message")
        assert cap.records[0]["session_id"] == "sess-xyz-456"
    finally:
        session_id_var.set("")


def test_trace_id_and_session_id_cannot_be_spoofed_by_message_content(monkeypatch):
    """A log message that happens to parse as JSON/dict with "trace_id"/"session_id"
    keys (e.g. the proxy logging a raw request-header dict) must not override the
    real correlation ids set via set_trace_id()/set_session_id()."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_capture_logger("test.spoof_attempt")
    set_trace_id("real-trace-id")
    set_session_id("real-session-id")
    try:
        lg.info('{"trace_id": "attacker-supplied-trace", "session_id": "attacker-supplied-session"}')
        assert cap.records[0]["trace_id"] == "real-trace-id"
        assert cap.records[0]["session_id"] == "real-session-id"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_trace_id_and_session_id_cannot_be_injected_with_no_active_context(monkeypatch):
    """A message that happens to parse as JSON/dict with "trace_id"/"session_id" keys
    must not surface those fields at all when CorrelationContextFilter hasn't stamped
    this record - e.g. a log line emitted before Logging.__init__() runs for a request
    (request_correlation_in_logs on, but no genuine trace/session id active yet)."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_capture_logger("test.no_context_spoof_attempt")
    trace_id_var.set("")
    session_id_var.set("")
    lg.info('{"trace_id": "attacker-supplied-trace", "session_id": "attacker-supplied-session"}')
    assert "trace_id" not in cap.records[0]
    assert "session_id" not in cap.records[0]


def test_message_dict_keys_never_override_fields_the_logger_sets() -> None:
    lg, cap = _make_capture_logger("test.message_dict_precedence")
    embedded: Final = {
        "component": "forged-component",
        "logger": "forged.py:1",
        "stacktrace": "forged stacktrace",
        "litellm_call_id": "forged-call-id",
        "model_name": "gpt-x",
    }
    lg.handle(
        lg.makeRecord(
            lg.name,
            logging.INFO,
            "/srv/litellm/router.py",
            42,
            json.dumps(embedded),
            (),
            None,
            extra={"litellm_call_id": "real-call-id"},
        )
    )

    record: Final = cap.records[0]
    assert record["component"] == "test.message_dict_precedence"
    assert record["logger"] == "router.py:42"
    assert record["litellm_call_id"] == "real-call-id"
    assert "stacktrace" not in record
    assert record["model_name"] == "gpt-x"


def test_json_message_never_supplies_the_call_id_or_a_stacktrace() -> None:
    message: Final = json.dumps(
        {
            "litellm_call_id": "someone-elses-call",
            "stacktrace": "forged",
            "litellm_call_id\x00": "someone-elses-call",
            "stacktrace\x00": "forged",
            "event": "giveup",
        }
    )
    obj: Final = json.loads(JsonFormatter().format(_make_record(logging.INFO, message)))
    assert "litellm_call_id" not in obj
    assert "stacktrace" not in obj
    assert obj["event"] == "giveup"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_logged_http_exception_detail_reaches_the_json_line_redacted(
    monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    secret: Final = "sk-" + "q" * 48
    exception: Final = HTTPException(
        status_code=500,
        detail={
            "error": f"No db connected for key {secret}",
            "component": "forged",
            "logger": "forged",
            "stacktrace": "forged",
            "litellm_call_id": "forged",
            "component\x00": "forged",
        },
    )
    record: Final = _make_record(
        logging.ERROR, "generate_key_fn(): Exception occured - %s", (exception,), (HTTPException, exception, None)
    )

    assert DiagnosticProcessingFilter().filter(record) is True
    line: Final = json.loads(JsonFormatter().format(record))

    assert str(line["error"]).startswith("No db connected for key ")
    assert "sk-qq" not in json.dumps(line)
    assert line["component"] == "LiteLLM Router"
    assert line["logger"] == ":0"
    assert "HTTPException" in str(line["stacktrace"])
    assert "litellm_call_id" not in line


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_logged_http_exception_detail_is_redacted_before_the_stdout_cut(
    monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    credential: Final = "Zt9wQ4mXr7Lp2Vb8Nc5Hd3Kf6Jg1Ys0Ue4Wa"
    exception: Final = HTTPException(
        status_code=401, detail={"error": f"{'upstream refused the call. ' * 120}api_key={credential}"}
    )

    def logged_line(limit: int) -> str:
        monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", str(limit))
        record: Final = _make_record(logging.ERROR, "auth failed", (), (HTTPException, exception, None))
        assert DiagnosticProcessingFilter().filter(record) is True
        return JsonFormatter().format(record)

    leaking_limits: Final = tuple(limit for limit in range(100, 500) if credential[-12:] in logged_line(limit))
    assert leaking_limits == ()


def test_trace_id_and_session_id_are_redacted_when_credential_shaped(monkeypatch):
    """A caller-controlled trace_id/session_id (e.g. from x-litellm-trace-id or a W3C
    baggage header) that happens to look like a real credential must not reach log
    records unredacted. CorrelationContextFilter stamps trace_id/session_id onto the
    record after SecretRedactionFilter has already run, so those two fields would
    otherwise bypass credential redaction entirely - the fix redacts at set_trace_id()/
    set_session_id() time instead, before the value ever reaches a log record."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_capture_logger("test.credential_shaped_correlation_id")
    poisoned_trace_id = "sk-ant-api03-" + "A" * 40
    poisoned_session_id = "AKIA" + "B" * 16
    set_trace_id(poisoned_trace_id)
    set_session_id(poisoned_session_id)
    try:
        lg.info("some benign log line")
        assert cap.records[0]["trace_id"] == "REDACTED"
        assert cap.records[0]["session_id"] == "REDACTED"
        assert poisoned_trace_id not in json.dumps(cap.records[0])
        assert poisoned_session_id not in json.dumps(cap.records[0])
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_session_id_absent_when_not_set():
    """session_id must NOT appear in JSON record when not set for this context."""
    lg, cap = _make_capture_logger("test.no_session")
    session_id_var.set("")
    lg.info("no session message")
    assert "session_id" not in cap.records[0]


def test_trace_id_absent_when_not_set():
    """trace_id must NOT appear when not set."""
    lg, cap = _make_capture_logger("test.no_trace")
    trace_id_var.set("")
    lg.info("no trace message")
    assert "trace_id" not in cap.records[0]


@pytest.mark.asyncio
async def test_draining_rust_log_lines_gives_up_at_the_timeout_when_delivery_never_finishes() -> None:
    never_delivered: Final = asyncio.get_running_loop().create_future()

    await asyncio.wait_for(drain_rust_log_lines(0.01, lambda: never_delivered), timeout=5)

    assert never_delivered.cancelled()


@pytest.mark.asyncio
async def test_contextvar_isolation_between_tasks():
    """Two concurrent async tasks each see only their own trace_id."""
    results: dict[str, str] = {}

    async def task(task_id: str, trace_id: str) -> None:
        set_trace_id(trace_id)
        await asyncio.sleep(0)
        results[task_id] = trace_id_var.get()

    await asyncio.gather(
        task("A", "trace-for-A"),
        task("B", "trace-for-B"),
    )

    assert results["A"] == "trace-for-A"
    assert results["B"] == "trace-for-B"


def test_trace_id_not_in_log_when_flag_disabled(monkeypatch):
    """When request_correlation_in_logs is False (default), trace_id must not appear in JSON records even when set."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    lg, cap = _make_capture_logger("test.no_trace_gated")
    set_trace_id("trace-should-not-appear")
    try:
        lg.info("message")
        assert "trace_id" not in cap.records[0]
    finally:
        trace_id_var.set("")


def test_session_id_not_in_log_when_flag_disabled(monkeypatch):
    """When request_correlation_in_logs is False (default), session_id must not appear in JSON records even when set."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    lg, cap = _make_capture_logger("test.no_session_gated")
    set_session_id("sess-should-not-appear")
    try:
        lg.info("message")
        assert "session_id" not in cap.records[0]
    finally:
        session_id_var.set("")


class _PlainCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.formatter = CorrelationPlainFormatter("%(message)s")
        self.records: list[str] = []
        self.addFilter(CorrelationContextFilter())

    def emit(self, record):
        self.records.append(self.formatter.format(record))


def _make_plain_capture_logger(name: str) -> tuple[logging.Logger, _PlainCapture]:
    lg = logging.getLogger(name)
    cap = _PlainCapture()
    lg.addHandler(cap)
    lg.setLevel(logging.DEBUG)
    return lg, cap


def test_plain_formatter_appends_trace_id_and_session_id(monkeypatch):
    """CorrelationPlainFormatter must append trace_id/session_id to non-JSON log lines too."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_plain_capture_logger("test.plain_trace_session")
    set_trace_id("plain-trace-1")
    set_session_id("plain-session-1")
    try:
        lg.info("plaintext message")
        assert cap.records[0] == "plaintext message [trace_id=plain-trace-1 session_id=plain-session-1]"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_plain_formatter_appends_only_trace_id_when_session_id_absent(monkeypatch):
    """Only trace_id is appended when session_id was never set."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_plain_capture_logger("test.plain_trace_only")
    set_trace_id("plain-trace-2")
    session_id_var.set("")
    try:
        lg.info("plaintext message")
        assert cap.records[0] == "plaintext message [trace_id=plain-trace-2]"
    finally:
        trace_id_var.set("")


def test_plain_formatter_appends_the_fields_of_a_rust_record(monkeypatch):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    lg, cap = _make_plain_capture_logger("test.plain_rust_fields")
    set_trace_id("plain-trace-3")
    session_id_var.set("")
    try:
        lg.error(
            "redis call failed", extra={RUST_FIELDS_RECORD_ATTR: {"operation": "Get", "attempt": 3, "retry": True}}
        )
        lg.error("no fields", extra={RUST_FIELDS_RECORD_ATTR: {}})
        lg.error("python line")
        assert cap.records == [
            'redis call failed [operation="Get" attempt=3 retry=true] [trace_id=plain-trace-3]',
            "no fields [trace_id=plain-trace-3]",
            "python line [trace_id=plain-trace-3]",
        ]
    finally:
        trace_id_var.set("")


def test_plain_formatter_scrubs_a_secret_in_a_rust_field(monkeypatch):
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.ERROR, "call failed")
    setattr(record, RUST_FIELDS_RECORD_ATTR, {"error": "api_key=sk-9876567890abcdefghij"})

    rendered = CorrelationPlainFormatter("%(message)s").format(record)

    assert "sk-9876567890abcdefghij" not in rendered
    assert rendered.startswith("call failed [error=")


def test_plain_formatter_keeps_a_rust_field_on_one_line_within_the_log_limits(monkeypatch):
    monkeypatch.setenv("MAX_BASE64_LENGTH_STDOUT_LOG", "32")
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "400")
    image: Final = "QUJD" * 200
    debug = _make_record(logging.DEBUG, "provider request")
    setattr(debug, RUST_FIELDS_RECORD_ATTR, {"body": f"first\nsecond \x1b[31mred {image}"})
    info = _make_record(logging.INFO, "provider request")
    setattr(info, RUST_FIELDS_RECORD_ATTR, {"body": "word " * 400, "detail": "more " * 400, "attempt": 3})

    formatter = CorrelationPlainFormatter("%(message)s")
    debug_line = formatter.format(debug)
    info_line = formatter.format(info)

    assert debug_line.startswith('provider request [body="first\\nsecond ')
    assert "\n" not in debug_line
    assert "\x1b" not in debug_line
    assert image not in debug_line
    assert len(info_line) < 500


def test_plain_formatter_unchanged_when_flag_disabled(monkeypatch):
    """When request_correlation_in_logs is False, plain log lines are unmodified even if the contextvars are set."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    lg, cap = _make_plain_capture_logger("test.plain_flag_off")
    set_trace_id("should-not-appear")
    set_session_id("should-not-appear")
    try:
        lg.info("plaintext message")
        assert cap.records[0] == "plaintext message"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_set_trace_id_strips_control_characters():
    """set_trace_id() must strip \\r/\\n/escape sequences so a caller-controlled
    trace id can't forge fake log entries when interpolated into plain-text logs."""
    token = set_trace_id('evil\r\n{"level": "CRITICAL", "message": "forged"}')
    try:
        value = trace_id_var.get()
        assert "\r" not in value
        assert "\n" not in value
    finally:
        trace_id_var.reset(token)


_MARKER_RE = re.compile(rf"\.\.\. \({LITELLM_TRUNCATED_PAYLOAD_FIELD} skipped (\d+) chars\..*?\) \.\.\.", re.S)


def _extract_marker(text: str) -> "re.Match[str] | None":
    return _MARKER_RE.search(text)


def _make_record(level: int, msg: str, args=(), exc_info=None) -> logging.LogRecord:
    return logging.LogRecord(
        name="LiteLLM Router",
        level=level,
        pathname="",
        lineno=0,
        msg=msg,
        args=args,
        exc_info=exc_info,
    )


def _oversized_text(length: int) -> str:
    return ("payload " * (length // 8 + 1))[:length]


_OVERSIZED_TEXT = _oversized_text(100_000)


def test_oversized_info_record_is_truncated(monkeypatch):
    """An error string echoing a huge request payload must not reach stdout in full."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    payload = _OVERSIZED_TEXT
    record = _make_record(logging.INFO, "litellm.acompletion(model=%s) Exception %s", ("gpt-4", payload))

    assert StdoutLogTruncationFilter().filter(record) is True

    message = record.getMessage()
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in message
    assert len(message) <= 500
    assert message.startswith("litellm.acompletion(model=gpt-4) Exception payload payload")
    assert message.endswith("payload ")

    marker = _extract_marker(message)
    assert marker is not None
    kept, skipped = len(message) - len(marker.group(0)), int(marker.group(1))
    assert kept + skipped == 43 + len(payload)


def test_truncated_message_fits_the_configured_cap(monkeypatch):
    """The cap is the whole point of the setting, so the marker has to be paid for out of
    the budget instead of appended on top of a limit-sized head and tail."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    record = _make_record(logging.ERROR, "Exception %s", ("p" * 2000,))

    assert StdoutLogTruncationFilter().filter(record) is True

    message = record.getMessage()
    assert _extract_marker(message) is not None
    assert len(message) == 500


@pytest.mark.parametrize("payload_len", [501, 512, 1000, 9999, 100_000])
def test_truncated_message_never_exceeds_the_cap(monkeypatch, payload_len):
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    record = _make_record(logging.ERROR, "%s", (_oversized_text(payload_len),))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert len(record.getMessage()) <= 500


_NO_BUDGET_PAYLOAD = "p" * 2000
_MARKER_SIZED_CAP = len(_stdout_truncation_marker(len(_NO_BUDGET_PAYLOAD)))


@pytest.mark.parametrize("cap", [_MARKER_SIZED_CAP, _MARKER_SIZED_CAP - 1, 100])
def test_cap_leaving_no_room_for_the_marker_still_bounds_output(monkeypatch, cap):
    """An operator can set the cap at or below the marker's own length, leaving nothing to
    spend on a head and tail, and the output still has to fit."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", str(cap))
    record = _make_record(logging.ERROR, "%s", (_NO_BUDGET_PAYLOAD,))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert len(record.getMessage()) == cap


def test_debug_record_is_not_truncated(monkeypatch):
    """--detailed_debug exists to dump full payloads, so DEBUG records pass through."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    payload = _OVERSIZED_TEXT
    record = _make_record(logging.DEBUG, "raw request %s", (payload,))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.getMessage() == f"raw request {payload}"


def test_truncation_disabled_by_zero_limit(monkeypatch):
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "0")
    payload = _OVERSIZED_TEXT
    record = _make_record(logging.ERROR, "Exception %s", (payload,))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.getMessage() == f"Exception {payload}"


def test_oversized_traceback_is_truncated(monkeypatch):
    """verbose_proxy_logger.exception() re-logs the payload inside the traceback too."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    try:
        raise ValueError("payload " + _OVERSIZED_TEXT)
    except ValueError:
        exc_info = sys.exc_info()
    record = _make_record(logging.ERROR, "Exception occured", exc_info=exc_info)

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.exc_text is not None
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in record.exc_text
    assert len(record.exc_text) <= 500
    assert "Traceback (most recent call last)" in record.exc_text


def test_falsy_exc_info_is_not_formatted(monkeypatch):
    """Callers pass exc_info=False, which logging leaves on the record as a bool."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    record = _make_record(logging.WARNING, "skipping malformed endpoint %s", (_OVERSIZED_TEXT,), exc_info=False)

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.exc_text is None
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in record.getMessage()


def test_secret_filter_keeps_truncated_traceback(monkeypatch):
    """SecretRedactionFilter runs after truncation, so it must redact the capped
    traceback instead of reformatting the full one from exc_info."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    try:
        raise ValueError("sk-9876567890abcdefghij payload " + _OVERSIZED_TEXT)
    except ValueError:
        exc_info = sys.exc_info()
    record = _make_record(logging.ERROR, "Exception occured", exc_info=exc_info)

    assert StdoutLogTruncationFilter().filter(record) is True
    assert SecretRedactionFilter().filter(record) is True

    assert record.exc_text is not None
    assert len(record.exc_text) <= 500
    assert "sk-9876567890abcdefghij" not in record.exc_text


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_diagnostic_redaction_precedes_a_credential_cut(monkeypatch, native):
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    monkeypatch.setenv("MAX_BASE64_LENGTH_STDOUT_LOG", "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    secret = "sk-" + "q" * 48
    record = _make_record(logging.INFO, "%s", ("é" * 110 + secret + "界" * 1000,))

    assert DiagnosticProcessingFilter().filter(record) is True

    assert len(record.getMessage()) <= 500
    assert "sk-qq" not in record.getMessage()


def test_correlation_id_redacts_before_its_length_bound(monkeypatch):
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    secret = "sk-" + "q" * 48
    token = set_trace_id("x" * 250 + secret)
    try:
        assert "sk-qq" not in trace_id_var.get()
        assert len(trace_id_var.get()) <= 256
    finally:
        trace_id_var.reset(token)


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_malformed_interpolation_still_scrubs_a_record(monkeypatch, native):
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "bad % api_key=secret123", ("value",))
    record.color_message = "bad % api_key=secret123"

    assert DiagnosticProcessingFilter().filter(record) is True

    assert record.getMessage() == "REDACTED"
    assert record.color_message == "REDACTED"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_key_pattern_template_keeps_the_rendered_redacted_line(monkeypatch, native):
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.INFO, "password=%s ok", ("hunter2",))
    record.color_message = "password=%s ok"

    assert DiagnosticProcessingFilter().filter(record) is True

    assert record.getMessage() == "REDACTED ok"
    assert record.color_message == "REDACTED ok"


def test_disabled_diagnostic_call_does_not_render_arguments(caplog):
    class Unrenderable:
        def __str__(self):
            raise AssertionError("disabled call rendered its argument")

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        verbose_logger.debug("hidden %s", Unrenderable())

    assert not caplog.records


def test_truncation_filter_survives_json_reconfiguration():
    """The cap lives on the loggers, so swapping handlers (JSON mode) can't drop it."""
    turn_on_json()

    for lg in (verbose_logger, verbose_router_logger, verbose_proxy_logger):
        assert any(isinstance(f, StdoutLogTruncationFilter) for f in lg.filters), f"{lg.name} lost stdout truncation"


def test_oversized_error_is_truncated_end_to_end(monkeypatch, caplog):
    """The router's own exception log line must come out bounded, not just the filter in isolation."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")

    with caplog.at_level(logging.INFO, logger="LiteLLM Router"):
        verbose_router_logger.info("litellm.acompletion(model=%s) Exception %s", "gpt-4", _OVERSIZED_TEXT)

    emitted = "".join(record.getMessage() for record in caplog.records)
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD in emitted
    assert len(emitted) <= 500


_PDF_BASE64 = base64.b64encode(bytes(range(256)) * 18).decode()
_IMAGE_BASE64 = base64.b64encode(bytes(range(256)) * 24).decode()
_SHA256_HEX = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
_LIMIT_SIZED_TOKEN = "t" * 4096


def _base64_run(length: int) -> str:
    return (_PDF_BASE64 * (length // len(_PDF_BASE64) + 1))[:length]


def test_debug_record_collapses_long_base64_runs():
    """A DEBUG line dumping a document upload keeps its text but not the megabytes of
    base64, which cost seconds of event-loop time per line in the secret regex alone."""
    record = _make_record(
        logging.DEBUG,
        "receiving data: %s",
        (
            f"{{'document': 'data:application/pdf;base64,{_PDF_BASE64}', "
            f"'base64Source': '{_IMAGE_BASE64}', "
            f"'sha256': '{_SHA256_HEX}', 'token': '{_LIMIT_SIZED_TOKEN}'}}",
        ),
    )

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.getMessage() == (
        "receiving data: {'document': 'data:application/pdf;base64,[base64_data truncated: 4.5KB]', "
        "'base64Source': '[base64_data truncated: 6.0KB]', "
        f"'sha256': '{_SHA256_HEX}', 'token': '{_LIMIT_SIZED_TOKEN}'}}"
    )


@pytest.mark.parametrize("run_length,collapses", ((4096, False), (4097, True)))
def test_base64_run_collapses_only_past_the_limit(run_length, collapses):
    record = _make_record(logging.DEBUG, "%s", (_base64_run(run_length),))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert ("[base64_data truncated: " in record.getMessage()) is collapses


@pytest.mark.parametrize("limit,collapses", (("0", False), ("100", True)))
def test_base64_collapse_limit_follows_the_env(monkeypatch, limit, collapses):
    monkeypatch.setenv("MAX_BASE64_LENGTH_STDOUT_LOG", limit)
    record = _make_record(logging.DEBUG, "%s", (_base64_run(200),))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert ("[base64_data truncated: " in record.getMessage()) is collapses


def test_info_record_collapses_base64_before_truncating(monkeypatch):
    """The collapse runs at every level ahead of the INFO+ cap, so an error echoing a
    document upload comes out as its text around a size placeholder, not a head and tail."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    record = _make_record(logging.ERROR, "Exception: bad document %s (status 400)", (_base64_run(100_000),))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.getMessage() == "Exception: bad document [base64_data truncated: 73.2KB] (status 400)"


@pytest.mark.parametrize(
    "run",
    (_SHA256_HEX * 80, _SHA256_HEX.upper() * 80, "0123456789" * 512, "0f" * 2100),
    ids=("hex", "upper_hex", "digits", "two_char_hex_dump"),
)
def test_hex_and_decimal_runs_are_not_mistaken_for_base64(run):
    """A long hex dump or numeric id stays in the log line even past the limit, since it
    is not a payload and the operator asked for the full debug output."""
    record = _make_record(logging.DEBUG, "checksum %s", (run,))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.getMessage() == f"checksum {run}"


@pytest.mark.parametrize(
    "payload",
    (bytes(6000), b"\x01" * 6000, b"\x55" * 6000, b"\xaa" * 6000),
    ids=("zero_filled", "0x01_filled", "0x55_filled", "0xaa_filled"),
)
def test_constant_byte_payloads_still_collapse(payload):
    """A zero-filled buffer encodes to one repeated character, and other constant bytes to
    a single-case cycle: neither is a digest or an id, so the secret regex never sees them
    in full and the event loop is not blocked by a degenerate upload."""
    encoded = base64.b64encode(payload).decode()
    record = _make_record(logging.DEBUG, "upload %s", (encoded,))

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.getMessage() == f"upload [base64_data truncated: {format_base64_size(len(encoded))}]"


def test_debug_traceback_collapses_base64_runs():
    """An exception that echoes a document upload gets the same collapse in its traceback
    as the message does, at DEBUG too, so the secret regex never sees the payload in full."""
    try:
        raise ValueError(f"bad document: {_base64_run(100_000)}")
    except ValueError:
        exc_info = sys.exc_info()
    record = _make_record(logging.DEBUG, "call failed", exc_info=exc_info)

    assert StdoutLogTruncationFilter().filter(record) is True

    assert record.exc_text is not None
    assert "Traceback (most recent call last)" in record.exc_text
    assert record.exc_text.endswith("ValueError: bad document: [base64_data truncated: 73.2KB]")


def test_base64_collapse_applies_end_to_end(caplog):
    """The proxy's own request dump must come out collapsed, not just the filter in isolation."""
    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        verbose_proxy_logger.debug("receiving data: %s", f"{{'document': 'data:application/pdf;base64,{_PDF_BASE64}'}}")

    emitted = "".join(record.getMessage() for record in caplog.records)
    assert emitted == "receiving data: {'document': 'data:application/pdf;base64,[base64_data truncated: 4.5KB]'}"


class _CountingPattern:
    def __init__(self, pattern: "re.Pattern[str]"):
        self._pattern = pattern
        self.calls = 0
        self.scanned_chars = 0

    def sub(self, repl: str, string: str, count: int = 0) -> str:
        self.calls += 1
        self.scanned_chars += len(string)
        return self._pattern.sub(repl, string, count)


_REQUEST_DUMP = "{'model': 'gpt-4', 'messages': [{'role': 'user', 'content': 'hello world'}]}"


@pytest.mark.parametrize(
    "formatter",
    (CorrelationPlainFormatter(_PLAIN_LOG_FORMAT), JsonFormatter()),
    ids=("plain", "json"),
)
def test_scrubbed_record_scans_the_large_rendered_value_once(monkeypatch, formatter):
    """The raw format template gets its own check, while the large rendered value gets one scan."""
    counting = _CountingPattern(secret_redaction._SECRET_RE)
    monkeypatch.setenv("LITELLM_RUST", "0")
    monkeypatch.setattr(secret_redaction, "_SECRET_RE", counting)
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.DEBUG, "receiving data: %s", (_REQUEST_DUMP,))

    assert StdoutLogTruncationFilter().filter(record) is True
    assert SecretRedactionFilter().filter(record) is True
    rendered = formatter.format(record)

    assert _REQUEST_DUMP in rendered
    assert "litellm_redacted" not in rendered
    assert counting.calls == 2
    assert counting.scanned_chars == len(f"receiving data: {_REQUEST_DUMP}") + len("receiving data: %s")


def test_stamped_record_is_not_scanned_again(monkeypatch):
    """JSON mode puts the filter on a third-party logger and again on the root handler its
    records propagate to, so the second filter must trust the stamp instead of rescanning."""
    counting = _CountingPattern(secret_redaction._SECRET_RE)
    monkeypatch.setenv("LITELLM_RUST", "0")
    monkeypatch.setattr(secret_redaction, "_SECRET_RE", counting)
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.DEBUG, "receiving data: %s", (_REQUEST_DUMP,))

    assert SecretRedactionFilter().filter(record) is True
    assert SecretRedactionFilter().filter(record) is True

    assert counting.calls == 2


def test_caller_supplied_stamp_never_skips_the_scrub(monkeypatch):
    """The filter tracks scrubbed records itself, so a caller passing extra={"litellm_redacted": True}
    still gets the full scrub, and only the filter's own pass lets a later one skip it."""
    counting = _CountingPattern(secret_redaction._SECRET_RE)
    monkeypatch.setenv("LITELLM_RUST", "0")
    monkeypatch.setattr(secret_redaction, "_SECRET_RE", counting)
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.DEBUG, "api_key=sk-9876567890abcdefghij")
    record.litellm_redacted = True

    assert SecretRedactionFilter().filter(record) is True
    assert "sk-9876567890abcdefghij" not in record.getMessage()
    assert counting.calls == 1

    assert SecretRedactionFilter().filter(record) is True
    assert counting.calls == 1


def test_scrubbed_record_gains_no_attribute_for_other_handlers_to_export(monkeypatch):
    """Handlers outside litellm, such as OpenTelemetry's LoggingHandler, export every extra record
    attribute as log data, so scrubbing must not add one, and the later pass still skips the rescan."""
    counting = _CountingPattern(secret_redaction._SECRET_RE)
    monkeypatch.setenv("LITELLM_RUST", "0")
    monkeypatch.setattr(secret_redaction, "_SECRET_RE", counting)
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.INFO, "Application startup complete.")
    attributes_before = set(vars(record))

    assert SecretRedactionFilter().filter(record) is True
    assert SecretRedactionFilter().filter(record) is True

    assert set(vars(record)) == attributes_before
    assert counting.calls == 1


def test_record_class_without_a_hash_is_still_scrubbed(monkeypatch):
    """A record factory may return a LogRecord subclass that defines __eq__ and so has no hash."""

    class RecordWithEquality(logging.LogRecord):
        def __eq__(self, other: object) -> bool:
            return self is other

    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    secret = "sk-" + "9876567890" + "abcdefghij"
    record = RecordWithEquality("uvicorn.error", logging.INFO, __file__, 1, "api_key=%s", (secret,), None)

    assert SecretRedactionFilter().filter(record) is True
    assert SecretRedactionFilter().filter(record) is True

    assert secret not in record.getMessage()


def test_stack_info_is_scrubbed_before_the_plain_formatter(monkeypatch):
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.INFO, "call failed")
    record.stack_info = "Stack (most recent call last):\n  api_key=sk-9876567890abcdefghij"

    assert SecretRedactionFilter().filter(record) is True
    rendered = CorrelationPlainFormatter(_PLAIN_LOG_FORMAT).format(record)

    assert "sk-9876567890abcdefghij" not in rendered
    assert "Stack (most recent call last):" in rendered


class _BrokenModel(BaseModel):
    name: str

    @computed_field
    @property
    def snapshot(self) -> str:
        raise RuntimeError("snapshot unavailable")


@pytest.mark.parametrize(
    "extra",
    ({1, "a"}, {"nested": {1, "a"}}, _BrokenModel(name="gpt-4o"), {"request": _BrokenModel(name="gpt-4o")}),
    ids=("mixed_set", "nested_mixed_set", "raising_model", "nested_raising_model"),
)
def test_unserializable_extra_never_breaks_the_filter(monkeypatch, extra):
    """A pydantic computed field that raises escapes model_dump() and str() alike, and a
    logging filter that lets it through raises into the caller's own log call."""
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "request sent")
    record.payload = extra

    assert SecretRedactionFilter().filter(record) is True
    rendered = json.loads(JsonFormatter().format(record))

    assert rendered["message"] == "request sent"
    assert "payload" in rendered


@dataclasses.dataclass(frozen=True, slots=True)
class _RequestExtra:
    model: str
    attempt: int
    api_key: str = dataclasses.field(default="", repr=False)


def _nest(value: object, levels: int) -> object:
    return value if levels == 0 else _nest([value], levels - 1)


@pytest.mark.parametrize(
    "extra",
    (
        ("gpt-4o", 2),
        ["gpt-4o", None, 1.5],
        {"models": ("gpt-4o", "gpt-4o-mini"), "attempt": 2},
        {"model": "gpt-4o", "status": "ok"},
        _nest("gpt-4o", 99),
    ),
    ids=("tuple", "list", "nested_tuple", "dict", "deep_list"),
)
def test_secret_free_extra_keeps_its_original_object(monkeypatch, extra):
    """A host application's own handler on a litellm logger reads extras by type, so a
    container that carried no secret must reach it untouched, not as its JSON shape."""
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "request sent")
    record.payload = extra

    assert SecretRedactionFilter().filter(record) is True

    assert record.payload is extra
    assert "payload" in json.loads(JsonFormatter().format(record))


@pytest.mark.parametrize(
    "extra,scrubbed",
    (
        (("gpt-4o", "sk-9876567890abcdefghij"), ("gpt-4o", "REDACTED")),
        ({"gpt-4o", "sk-9876567890abcdefghij"}, ["REDACTED", "gpt-4o"]),
        ({"model": "gpt-4o", "key": "sk-9876567890abcdefghij"}, {"model": "gpt-4o", "key": "REDACTED"}),
    ),
    ids=("tuple", "set", "dict"),
)
def test_extra_that_carried_a_secret_comes_back_scrubbed(monkeypatch, extra, scrubbed):
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "request sent")
    record.payload = extra

    assert SecretRedactionFilter().filter(record) is True
    rendered = JsonFormatter().format(record)

    assert record.payload == scrubbed
    assert type(record.payload) is type(scrubbed)
    assert "sk-9876567890abcdefghij" not in rendered
    assert "REDACTED" in rendered


class _AmbiguousArray:
    def __eq__(self, other: object) -> bool:
        raise ValueError("The truth value of an array with more than one element is ambiguous")

    def __repr__(self) -> str:
        return "array([1, 2])"


@pytest.mark.parametrize(
    "extra,scrubbed",
    ((_AmbiguousArray(), "array([1, 2])"), ({"weights": _AmbiguousArray()}, {"weights": "array([1, 2])"})),
    ids=("top_level", "nested"),
)
def test_extra_whose_equality_raises_still_comes_back_scrubbed(monkeypatch, extra, scrubbed):
    """numpy arrays and torch tensors raise when compared for truth, so the keep-or-scrub
    decision must fall on the scrubbed copy instead of breaking the caller's log call."""
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "request sent")
    record.payload = extra

    assert SecretRedactionFilter().filter(record) is True

    assert record.payload == scrubbed
    assert json.loads(JsonFormatter().format(record))["payload"] == scrubbed


@pytest.mark.parametrize(
    "extra",
    (
        {1: "sk-9876567890abcdefghij"},
        {"model": {1: "sk-9876567890abcdefghij"}},
        _nest("sk-9876567890abcdefghij", 101),
        _RequestExtra(model="gpt-4o", attempt=2, api_key="sk-9876567890abcdefghij"),
        {"gpt-4o", "sk-9876567890abcdefghij", 1},
    ),
    ids=("int_key", "nested_int_key", "deeper_than_safe_dumps", "dataclass_hidden_field", "unsortable_set"),
)
def test_extra_the_filter_cannot_fully_inspect_never_keeps_its_secret(monkeypatch, extra):
    """Whatever safe_dumps would skip (non-string keys, anything past its depth limit,
    fields a repr hides) must not ride the original object past the redacted stamp."""
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "request sent")
    record.payload = extra

    assert SecretRedactionFilter().filter(record) is True
    rendered = JsonFormatter().format(record)

    assert record.payload is not extra
    assert "sk-9876567890abcdefghij" not in str(record.payload)
    assert "sk-9876567890abcdefghij" not in rendered


def test_secret_free_set_comes_back_as_its_json_shape(monkeypatch):
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "request sent")
    record.payload = {"gpt-4o", "gpt-4o-mini"}

    assert SecretRedactionFilter().filter(record) is True

    assert record.payload == ["gpt-4o", "gpt-4o-mini"]
    assert json.loads(JsonFormatter().format(record))["payload"] == ["gpt-4o", "gpt-4o-mini"]


def test_unscrubbed_record_is_still_redacted_by_the_formatter(monkeypatch):
    """Records that never met SecretRedactionFilter (uvicorn's, in JSON mode) keep
    their formatter-side redaction."""
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.INFO, "key sk-9876567890abcdefghij")

    assert "sk-9876567890abcdefghij" not in JsonFormatter().format(record)
    assert "sk-9876567890abcdefghij" not in CorrelationPlainFormatter(_PLAIN_LOG_FORMAT).format(record)


def test_set_session_id_bounds_length():
    """set_session_id() must bound length so an oversized caller-supplied value
    isn't repeated across every log line for the request."""
    token = set_session_id("a" * 1000)
    try:
        assert len(session_id_var.get()) == 256
    finally:
        session_id_var.reset(token)


class _FakeStream:
    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_records_below_warning_go_to_stdout_and_the_rest_to_stderr(capsys):
    logger = logging.getLogger("test_level_routing")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    handler = LevelRoutingStreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)

    try:
        logger.debug("d")
        logger.info("i")
        logger.warning("w")
        logger.error("e")
        logger.critical("c")
    finally:
        logger.handlers.clear()

    out, err = capsys.readouterr()
    assert out.splitlines() == ["DEBUG d", "INFO i"]
    assert err.splitlines() == ["WARNING w", "ERROR e", "CRITICAL c"]


def test_verbose_loggers_route_records_by_level():
    for lg in (verbose_logger, verbose_router_logger, verbose_proxy_logger):
        assert any(isinstance(h, LevelRoutingStreamHandler) for h in lg.handlers), lg.name


@pytest.mark.parametrize(
    "stdout_tty, stderr_tty, no_color, want_color",
    [
        (True, True, None, True),
        (False, False, None, False),
        (False, True, None, False),
        (True, False, None, False),
        (True, True, "1", False),
        (True, True, "", True),
    ],
)
def test_plain_log_format_colorizes_only_for_a_terminal(monkeypatch, stdout_tty, stderr_tty, no_color, want_color):
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)

    fmt = _plain_log_format(_FakeStream(stdout_tty), _FakeStream(stderr_tty))

    assert fmt == (_COLOR_LOG_FORMAT if want_color else _PLAIN_LOG_FORMAT)
    assert ("\033[" in fmt) is want_color


def test_plain_format_carries_no_ansi_codes():
    assert "\033[" not in _PLAIN_LOG_FORMAT


class _Brokenstream:
    """A write-only shim without isatty, like GUI log redirectors install."""


class _ClosedStream:
    closed = True

    def isatty(self) -> bool:
        raise ValueError("I/O operation on closed file")


@pytest.mark.parametrize(
    "stdout, stderr",
    [
        (None, None),
        (_FakeStream(True), None),
        (_Brokenstream(), _FakeStream(True)),
        (_ClosedStream(), _FakeStream(True)),
    ],
)
def test_plain_log_format_survives_hostile_streams(stdout, stderr):
    """sys.stdout/sys.stderr can be None, shimmed, or closed; import must not crash."""
    assert _plain_log_format(stdout, stderr) == _PLAIN_LOG_FORMAT


def _router_success_record() -> logging.LogRecord:
    return logging.LogRecord(
        "LiteLLM Router", logging.INFO, "router.py", 1, "litellm.acompletion(model=%s)\033[32m 200 OK\033[0m", ("gpt-5.6",), None
    )


@pytest.mark.parametrize(
    ("log_format", "want_suffix"),
    [
        (_COLOR_LOG_FORMAT, "litellm.acompletion(model=gpt-5.6)\033[32m 200 OK\033[0m"),
        (_PLAIN_LOG_FORMAT, "router.py:1 - litellm.acompletion(model=gpt-5.6) 200 OK"),
    ],
)
def test_plain_formatter_keeps_message_colors_only_with_the_color_format(log_format: str, want_suffix: str):
    """A message that embeds color codes keeps them on a color terminal. Piped, or under NO_COLOR, the plain
    format is chosen and the codes go too, so a container log never stores them as text."""
    assert CorrelationPlainFormatter(log_format).format(_router_success_record()).endswith(want_suffix)


def test_json_formatter_drops_color_codes_from_the_message():
    """A JSON log line is read by a log pipeline, never a terminal, so a colored message arrives as plain text."""
    assert json.loads(JsonFormatter().format(_router_success_record()))["message"] == (
        "litellm.acompletion(model=gpt-5.6) 200 OK"
    )


def test_level_routing_handler_falls_back_to_stderr_when_stdout_is_unusable(monkeypatch, capsys):
    logger = logging.getLogger("test_level_routing_fallback")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    handler = LevelRoutingStreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)

    try:
        monkeypatch.setattr(sys, "stdout", None)
        logger.info("stdout is gone")
    finally:
        logger.handlers.clear()

    err = capsys.readouterr().err
    assert "INFO stdout is gone" in err
    assert "--- Logging error ---" not in err


@pytest.mark.parametrize(
    "value, want",
    [
        ("true", True),
        ("True", True),
        ("TRUE", True),
        ("false", False),
        ("False", False),
        ("0", False),
        ("1", False),
        ("", False),
        (None, False),
    ],
)
def test_parse_env_flag_enables_only_on_true(value: str | None, want: bool):
    """JSON_LOGS=false / 0 must not enable JSON logs (LIT-5558)."""
    assert _parse_env_flag(value) is want


def test_plain_log_format_survives_none_streams():
    """sys.stdout/sys.stderr can be None in embedded interpreters; import must not crash."""
    assert _plain_log_format(None, None) == _PLAIN_LOG_FORMAT
    assert _plain_log_format(_FakeStream(True), None) == _PLAIN_LOG_FORMAT


# ---------------------------------------------------------------------------
# Access-log redaction (LIT-5909)
# ---------------------------------------------------------------------------

_LEAKED_KEY = "sk-mx5ous1o9Iezz5fj3pkLuA"


def _access_record(full_path: str) -> logging.LogRecord:
    """A record shaped exactly like the one uvicorn.access emits per request."""
    return logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:1", "GET", full_path, "1.1", 200),
        exc_info=None,
    )


@pytest.mark.parametrize(
    "full_path",
    [
        f"/key/info?key={_LEAKED_KEY}",
        f"/global/spend/report?api_key={_LEAKED_KEY}&start_date=2026-08-01",
        f"/key/spend/report?api_key={_LEAKED_KEY}",
        f"/spend/logs?api_key={_LEAKED_KEY}",
        f"/user/daily/activity?api_key={_LEAKED_KEY}",
        f"/gemini/v1beta/models/gemini-2.0-flash:generateContent?key={_LEAKED_KEY}",
    ],
)
def test_access_log_filter_redacts_a_credential_query_parameter(full_path):
    record = _access_record(full_path)
    assert AccessLogRedactionFilter().filter(record) is True
    assert _LEAKED_KEY not in record.getMessage()
    assert "REDACTED" in record.getMessage()


def test_access_log_filter_keeps_the_record_formattable_by_uvicorn():
    """uvicorn's AccessFormatter unpacks record.args, so the filter must scrub the
    args in place rather than collapse them the way SecretRedactionFilter does."""
    from uvicorn.logging import AccessFormatter

    record = _access_record(f"/key/info?key={_LEAKED_KEY}")
    AccessLogRedactionFilter().filter(record)
    assert isinstance(record.args, tuple)
    assert len(record.args) == 5

    formatted = AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False).format(record)
    assert _LEAKED_KEY not in formatted
    assert "GET" in formatted
    assert "200 OK" in formatted


@pytest.mark.parametrize(
    "full_path, want",
    [
        # The delimiter must survive so the logged request line stays well formed.
        (f"/key/info?key={_LEAKED_KEY}&page=2", "/key/info?REDACTED&page=2"),
        ("/download?sig=AbCd1234%2Fxy&page=2", "/download?REDACTED&page=2"),
        (
            f"/global/spend/report?api_key={_LEAKED_KEY}&start_date=2026-01-01",
            "/global/spend/report?REDACTED&start_date=2026-01-01",
        ),
        ("/sso/callback?client_secret=abcdefgh12345&state=xyz", "/sso/callback?REDACTED&state=xyz"),
        (f"/v1/models?token={_LEAKED_KEY}&page=2", "/v1/models?REDACTED&page=2"),
    ],
)
def test_access_log_filter_keeps_the_query_delimiter(full_path, want):
    record = _access_record(full_path)
    AccessLogRedactionFilter().filter(record)
    assert record.args[2] == want


@pytest.mark.parametrize(
    "full_path, want",
    [
        # Both the param name and the value are encoded, so neither is literal text
        # the patterns can see, yet the request parser decodes it into a working key.
        (f"/key/info?k%65y=sk%2D{_LEAKED_KEY[3:]}", "/key/info?REDACTED"),
        (f"/key/info?k%65y=sk%2D{_LEAKED_KEY[3:]}&page=2", "/key/info?REDACTED"),
        (f"/v1/models/sk%2D{_LEAKED_KEY[3:]}", "REDACTED"),
        # A decoded credential must never be echoed back: it can carry a newline and
        # forge a following log line.
        (f"/v1/models?k%65y=sk%2D{_LEAKED_KEY[3:]}%0AINFO:%20forged", "/v1/models?REDACTED"),
    ],
)
def test_access_log_filter_redacts_a_percent_encoded_credential(full_path, want):
    record = _access_record(full_path)
    AccessLogRedactionFilter().filter(record)
    assert record.args[2] == want


@pytest.mark.parametrize(
    "full_path",
    [
        "/v1/models?filter=gpt%2D4o&page=2",
        "/gemini/v1beta/models/gemini-2.0-flash%3AgenerateContent",
    ],
)
def test_access_log_filter_leaves_harmless_percent_encoding_alone(full_path):
    """Decoding is a detector, not a rewrite, so a request line with no credential
    in it survives encoded exactly as the client sent it."""
    record = _access_record(full_path)
    AccessLogRedactionFilter().filter(record)
    assert record.args[2] == full_path


def test_access_log_filter_caps_how_much_of_a_request_target_it_scans():
    """The request target is the only input to the secret regex an unauthenticated
    caller controls end to end, so it is bounded before it is scanned, and the
    dropped tail must not reach the log either."""
    record = _access_record("/v1/models?u=" + "a://" * 8192 + f"&key={_LEAKED_KEY}")

    started = time.perf_counter()
    AccessLogRedactionFilter().filter(record)
    elapsed = time.perf_counter() - started

    scrubbed = record.args[2]
    assert _LEAKED_KEY not in scrubbed
    assert len(scrubbed) < 1024
    assert elapsed < 1.0, f"scrubbing one access line took {elapsed:.2f}s"


@pytest.mark.parametrize("chars_before_the_cut", range(1, 12))
def test_access_log_filter_never_logs_a_half_scanned_credential(chars_before_the_cut):
    """Cutting mid-value would leave a prefix too short for the key= pattern to match,
    and that prefix would then be logged raw, so the cut lands on a param boundary."""
    prefix = "/v1/models?u="
    padding = _MAX_SCRUBBED_ACCESS_ARG - len(prefix) - len("&key=") - chars_before_the_cut
    record = _access_record(f"{prefix}{'a' * padding}&key={_LEAKED_KEY}")

    AccessLogRedactionFilter().filter(record)

    assert f"key={_LEAKED_KEY[:chars_before_the_cut]}" not in record.args[2]


def test_access_log_filter_leaves_a_credential_free_request_line_intact():
    record = _access_record("/v1/chat/completions")
    AccessLogRedactionFilter().filter(record)
    assert record.getMessage() == '127.0.0.1:1 - "GET /v1/chat/completions HTTP/1.1" 200'


def test_access_log_filter_redacts_a_record_that_carries_no_positional_args():
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg=f'127.0.0.1:1 - "GET /key/info?key={_LEAKED_KEY} HTTP/1.1" 200',
        args=None,
        exc_info=None,
    )
    assert AccessLogRedactionFilter().filter(record) is True
    assert _LEAKED_KEY not in record.getMessage()


def _emit_access_line(full_path: str) -> str:
    """Hand one real record to uvicorn.access and return what a handler wrote out."""
    from uvicorn.logging import AccessFormatter

    logger = logging.getLogger("uvicorn.access")
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False))
    saved_level, saved_propagate = logger.level, logger.propagate
    saved_filters: Final = logger.filters[:]
    logger.filters = [f for f in saved_filters if type(f).__module__.split(".")[0] == "litellm"]
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        logger.handle(_access_record(full_path))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved_level)
        logger.propagate = saved_propagate
        logger.filters = saved_filters
    return stream.getvalue()


def test_uvicorn_access_logger_redacts_a_credential_it_is_handed():
    """Registration happens at litellm import; without it the filter never runs."""
    emitted = _emit_access_line(f"/key/info?key={_LEAKED_KEY}")

    assert _LEAKED_KEY not in emitted
    assert "REDACTED" in emitted


def test_access_redaction_survives_the_uvicorn_json_log_config():
    """litellm hands uvicorn a dictConfig when json_logs is on. dictConfig clears a
    logger's handlers but not its filters, so redaction has to still be attached."""
    import logging.config

    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = tuple((logging.getLogger(n), logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in names)
    try:
        logging.config.dictConfig(_get_uvicorn_json_log_config())
        emitted = _emit_access_line(f"/key/info?key={_LEAKED_KEY}")

        assert _LEAKED_KEY not in emitted
        assert "REDACTED" in emitted
    finally:
        for lg, handlers, level in saved:
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = True


_DISABLED_ACCESS_LOG_PATHS_RAW = " /health/liveliness , ,/metrics/"


@pytest.mark.parametrize(
    "full_path",
    [
        "/health/liveliness",
        "/health/liveliness?x=1",
        "/health/liveliness?probe=" + "x" * _MAX_SCRUBBED_ACCESS_ARG,
        "/metrics/",
        "/metrics/?format=prometheus&job=a",
    ],
)
def test_uvicorn_access_logger_drops_a_configured_path(monkeypatch, full_path):
    monkeypatch.setenv("LITELLM_DISABLE_ACCESS_LOG_PATHS", _DISABLED_ACCESS_LOG_PATHS_RAW)
    assert _emit_access_line(full_path) == ""


@pytest.mark.parametrize(
    "full_path",
    ["/v1/chat/completions", "/health", "/health/liveliness/", "/metrics", "/v1/models?health=/health/liveliness"],
)
def test_uvicorn_access_logger_keeps_an_unconfigured_path(monkeypatch, full_path):
    monkeypatch.setenv("LITELLM_DISABLE_ACCESS_LOG_PATHS", _DISABLED_ACCESS_LOG_PATHS_RAW)
    assert f'"GET {full_path} HTTP/1.1" 200' in _emit_access_line(full_path)


@pytest.mark.parametrize("raw", [None, "", " , ,"])
def test_uvicorn_access_logger_keeps_every_line_when_no_path_is_configured(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv("LITELLM_DISABLE_ACCESS_LOG_PATHS", raising=False)
    else:
        monkeypatch.setenv("LITELLM_DISABLE_ACCESS_LOG_PATHS", raw)
    assert '"GET /health/liveliness HTTP/1.1" 200' in _emit_access_line("/health/liveliness")


def test_access_log_path_filter_survives_the_uvicorn_json_log_config(monkeypatch):
    import logging.config

    monkeypatch.setenv("LITELLM_DISABLE_ACCESS_LOG_PATHS", _DISABLED_ACCESS_LOG_PATHS_RAW)
    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = tuple((logging.getLogger(n), logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in names)
    try:
        logging.config.dictConfig(_get_uvicorn_json_log_config())

        assert _emit_access_line("/health/liveliness?x=1") == ""
        assert '"GET /v1/models HTTP/1.1" 200' in _emit_access_line("/v1/models")
    finally:
        for lg, handlers, level in saved:
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = True


@pytest.mark.parametrize("args", [None, ("127.0.0.1:1", "GET", 42)])
def test_access_log_path_filter_keeps_a_record_without_a_string_path_arg(monkeypatch, args):
    monkeypatch.setenv("LITELLM_DISABLE_ACCESS_LOG_PATHS", "/health/liveliness")
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='127.0.0.1:1 - "GET /health/liveliness HTTP/1.1" 200',
        args=args,
        exc_info=None,
    )
    assert AccessLogPathFilter().filter(record) is True


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_diagnostic_filter_scrubs_exc_stack_and_nested_extras(monkeypatch, native):
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    secret = "sk-" + "q" * 48
    try:
        raise ValueError(f"upstream rejected {secret}")
    except ValueError:
        record = _make_record(logging.ERROR, "call failed", exc_info=sys.exc_info())
    record.stack_info = f"Stack (most recent call last): {secret}"
    record.payload = {
        "api_key": secret,
        "items": [secret, "ok"],
        "tags": {secret},
        "pair": (secret, "ok"),
        "count": 2,
    }

    assert DiagnosticProcessingFilter().filter(record) is True

    assert secret not in (record.exc_text or "")
    assert secret not in (record.stack_info or "")
    assert secret not in repr(record.payload)
    assert record.payload["count"] == 2


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_diagnostic_filter_stamps_records_so_a_second_pass_is_free(monkeypatch, native):
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    record = _make_record(logging.WARNING, "api_key=secret123")
    diagnostic_filter = DiagnosticProcessingFilter()

    assert diagnostic_filter.filter(record) is True
    assert diagnostic_filter.filter(record) is True
    assert record.getMessage() == "REDACTED"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_json_formatter_scrubs_unfiltered_extras(monkeypatch, native):
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    secret = "sk-" + "q" * 48
    record = _make_record(logging.INFO, "response complete")
    record.payload = {"api_key": secret, "nested": {"list": [secret]}}

    rendered = JsonFormatter().format(record)

    assert secret not in rendered
    assert "REDACTED" in rendered


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_diagnostic_filter_redacts_a_non_string_message_object(monkeypatch, native):
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", True)
    secret = "sk-" + "q" * 48
    record = _make_record(logging.ERROR, {"api_key": secret})

    assert DiagnosticProcessingFilter().filter(record) is True

    assert secret not in record.getMessage()


class _StrCountingValue:
    str_calls = 0

    def __str__(self) -> str:
        _StrCountingValue.str_calls += 1
        return "cached-vector"


def test_print_verbose_formats_args_only_when_set_verbose_is_on(monkeypatch, capsys):
    import litellm._logging as logging_module

    _StrCountingValue.str_calls = 0

    monkeypatch.setattr(logging_module, "set_verbose", False)
    logging_module.print_verbose("key %s value %s", "k1", _StrCountingValue())
    assert _StrCountingValue.str_calls == 0
    assert capsys.readouterr().out == ""

    monkeypatch.setattr(logging_module, "set_verbose", True)
    logging_module.print_verbose("key %s value %s", "k1", _StrCountingValue())
    assert _StrCountingValue.str_calls == 1
    assert capsys.readouterr().out == "key k1 value cached-vector\n"


class _CapturedStream(StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.mark.parametrize(
    "stdout_tty, stderr_tty, no_color, want_color",
    [(True, True, None, True), (False, True, None, False), (True, False, None, False), (True, True, "1", False)],
)
def test_print_startup_message_keeps_colors_only_on_a_color_terminal(
    monkeypatch: pytest.MonkeyPatch, stdout_tty: bool, stderr_tty: bool, no_color: str | None, want_color: bool
):
    """Operators without JSON logs keep the colored, spaced output on a terminal. A container runtime reads
    stdout through a pipe and stores the escape codes as text, so there, and under NO_COLOR, the colors go.
    The rule is the plain log format's, so a `2>file` run drops the colors from prints and log lines alike."""
    monkeypatch.setattr(litellm, "json_logs", False)
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)
    stdout: Final = _CapturedStream(stdout_tty)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", _CapturedStream(stderr_tty))
    assert (_plain_log_format(sys.stdout, sys.stderr) == _COLOR_LOG_FORMAT) is want_color

    print_startup_message("\n\033[1;32mLiteLLM: Proxy initialized with Config, Set models:\033[0m\n")

    assert stdout.getvalue() == (
        "\n\033[1;32mLiteLLM: Proxy initialized with Config, Set models:\033[0m\n\n"
        if want_color
        else "\nLiteLLM: Proxy initialized with Config, Set models:\n\n"
    )


def test_print_startup_message_writes_the_banner_as_utf8_to_an_ascii_stdout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "json_logs", False)
    monkeypatch.setattr(litellm, "suppress_startup_output", False)
    raw: Final = BytesIO()
    monkeypatch.setattr(sys, "stdout", TextIOWrapper(raw, encoding="ascii"))

    print_startup_message(f"\n{LITELLM_BANNER}\n")

    assert raw.getvalue().decode("utf-8") == f"\n{LITELLM_BANNER}\n\n"


def test_print_startup_message_replaces_characters_a_cp1252_stdout_cannot_encode(monkeypatch: pytest.MonkeyPatch):
    """A Windows proxy with redirected output writes stdout as cp1252, and a startup line that codec cannot
    encode must not stop the boot."""
    monkeypatch.setattr(litellm, "json_logs", False)
    monkeypatch.setattr(litellm, "suppress_startup_output", False)
    raw: Final = BytesIO()
    monkeypatch.setattr(sys, "stdout", TextIOWrapper(raw, encoding="cp1252", errors="strict"))

    print_startup_message("    \u20ac5 caf\u00e9-\u6a21\u578b")

    assert raw.getvalue().decode("cp1252") == "    \u20ac5 caf\u00e9-??\n"


def test_print_startup_message_writes_the_fallback_to_a_stdout_that_cannot_encode_the_message(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "json_logs", False)
    monkeypatch.setattr(litellm, "suppress_startup_output", False)
    raw: Final = BytesIO()
    monkeypatch.setattr(sys, "stdout", TextIOWrapper(raw, encoding="cp1252", errors="strict"))

    print_startup_message(f"\n{LITELLM_BANNER}\n", unencodable_fallback="\n\u20ac LiteLLM \u2588\n")

    assert raw.getvalue().decode("cp1252") == "\n\u20ac LiteLLM ?\n\n"


def test_print_startup_message_keeps_the_message_over_its_fallback_in_json_mode(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A JSON record escapes every non-ASCII character, so the output's encoding never forces the fallback."""
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()

    print_startup_message(f"\n{LITELLM_BANNER}\n", unencodable_fallback="LiteLLM")

    out, _ = capfd.readouterr()
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert [json.loads(line)["message"] for line in lines] == [LITELLM_BANNER]


@pytest.mark.parametrize("json_logs", [False, True])
def test_print_startup_message_writes_nothing_when_suppressed(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], json_logs: bool
):
    """suppress_startup_output turns the startup messages off in plain and JSON mode alike, for operators
    whose log pipeline wants only the logger's own lines."""
    monkeypatch.setattr(litellm, "json_logs", json_logs)
    monkeypatch.setattr(litellm, "suppress_startup_output", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    if json_logs:
        turn_on_json()

    print_startup_message("\033[32mLiteLLM: Proxy initialized with Search Tools:\033[0m\n\033[32m    web-search (tavily)\033[0m")

    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("json_logs", [False, True])
def test_print_startup_warning_still_prints_when_suppressed(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], json_logs: bool
):
    """A warning names something the operator has to fix, like an ignored flag or a failed migration diff,
    so suppress_startup_output leaves it in place. In JSON mode it is a WARNING record at the caller's
    location, on stdout where the print put it, so a collector's WARNING filter keeps it."""
    monkeypatch.setattr(litellm, "json_logs", json_logs)
    monkeypatch.setattr(litellm, "suppress_startup_output", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    if json_logs:
        turn_on_json()

    print_startup_warning("\033[1;33mLiteLLM: --ciphers is not applied when using --run_granian.\033[0m\n")

    out, err = capfd.readouterr()
    assert err == ""
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert len(lines) == 1, lines
    if json_logs:
        record: Final = json.loads(lines[0])
        assert record["message"] == "LiteLLM: --ciphers is not applied when using --run_granian."
        assert record["level"] == "WARNING"
        assert str(record["logger"]).startswith("test_logging.py:"), record["logger"]
    else:
        assert lines[0] == "LiteLLM: --ciphers is not applied when using --run_granian."


def test_print_startup_message_is_one_json_record_in_json_mode(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """With JSON logs on, a multi-line colored startup message is one INFO record with the colors and the
    surrounding blank lines removed, so a log pipeline parses it like every other line. The logger sits
    at WARNING, as it does in the CLI process, and the record still goes out: a print has no level."""
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()
    verbose_proxy_logger.setLevel(logging.WARNING)

    print_startup_message(
        "\n\033[1;32mLiteLLM: Proxy initialized with Config, Set models:\033[0m\n\033[32m    gpt-4o\033[0m\n\n"
    )

    out, err = capfd.readouterr()
    assert err == ""
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert len(lines) == 1, lines
    record: Final = json.loads(lines[0])
    assert record["message"] == "LiteLLM: Proxy initialized with Config, Set models:\n    gpt-4o"
    assert record["level"] == "INFO"
    assert record["component"] == "LiteLLM Proxy"
    assert str(record["logger"]).startswith("test_logging.py:"), record["logger"]


def test_print_startup_message_shows_above_the_json_handler_level(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """`LITELLM_LOG=WARNING` sets the JSON handler to WARNING, which drops the INFO logger lines; the
    startup notices still go out, as the prints they replace did at every level."""
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()
    verbose_proxy_logger.setLevel(logging.INFO)
    for json_handler in verbose_proxy_logger.handlers:
        monkeypatch.setattr(json_handler, "level", logging.WARNING)

    print_startup_message("\033[94m\nSetting Cache on Proxy\033[0m")
    verbose_proxy_logger.info("enable_redis_auth_cache is not set")

    out, _ = capfd.readouterr()
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert [json.loads(raw)["message"] for raw in lines] == ["Setting Cache on Proxy"]


def test_print_startup_message_emits_json_after_an_operator_log_config_removed_the_handlers(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """uvicorn applies an operator `--log_config` after proxy_cli's turn_on_json() and before initialize()
    re-installs the JSON handler through load_config(); a config that names "LiteLLM Proxy" leaves the
    logger without handlers in that window, where the banner and the feedback box are emitted, and they
    still go out as one JSON record each, on stdout."""
    import logging.config

    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()
    request.addfinalizer(turn_on_json)
    logging.config.dictConfig(
        {"version": 1, "disable_existing_loggers": False, "loggers": {"LiteLLM Proxy": {"level": "INFO"}}}
    )
    assert verbose_proxy_logger.handlers == []

    print_startup_message("\n\033[1;37m#      Give Feedback / Get Help      #\033[0m\n")

    out, err = capfd.readouterr()
    assert err == ""
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert len(lines) == 1, lines
    record: Final = json.loads(lines[0])
    assert record["message"] == "#      Give Feedback / Get Help      #"
    assert record["level"] == "INFO"
    assert record["component"] == "LiteLLM Proxy"


OPERATOR_HANDLERS_ON_THE_PROXY_LOGGER: Final = {
    "silenced": {"class": "logging.NullHandler"},
    "stderr_warning": {
        "class": "logging.StreamHandler",
        "stream": "ext://sys.stderr",
        "level": "WARNING",
        "formatter": "plain",
    },
}


@pytest.mark.parametrize("handler", sorted(OPERATOR_HANDLERS_ON_THE_PROXY_LOGGER))
def test_print_startup_message_stays_on_stdout_under_an_operator_handler_on_the_proxy_logger(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], handler: str
) -> None:
    """An operator `--log_config` that gives "LiteLLM Proxy" a handler of its own, a NullHandler that silences
    it or a plain WARNING-level handler on stderr, is in force when the banner and the feedback box are
    emitted; the print they replace wrote to stdout whatever the logging config said, so the record still
    goes out as one JSON record on stdout and the operator's handler gets nothing."""
    import logging.config

    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()
    request.addfinalizer(turn_on_json)
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {"plain": {"format": "%(levelname)s %(message)s"}},
            "handlers": {"proxy": OPERATOR_HANDLERS_ON_THE_PROXY_LOGGER[handler]},
            "loggers": {"LiteLLM Proxy": {"level": "INFO", "handlers": ["proxy"], "propagate": False}},
        }
    )
    assert len(verbose_proxy_logger.handlers) == 1 and not isinstance(
        verbose_proxy_logger.handlers[0], LevelRoutingStreamHandler
    )

    print_startup_message("\n\033[1;37m#      Give Feedback / Get Help      #\033[0m\n")

    out, err = capfd.readouterr()
    assert err == "", err
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert len(lines) == 1, lines
    record: Final = json.loads(lines[0])
    assert record["message"] == "#      Give Feedback / Get Help      #"
    assert record["level"] == "INFO"
    assert record["component"] == "LiteLLM Proxy"


def test_print_startup_message_keeps_a_listing_longer_than_the_stdout_cap_whole(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The required migration SQL and the policy list run past MAX_STRING_LENGTH_STDOUT_LOG on a drifted
    deployment. The prints they replace showed them whole, and that cap exists for echoed request payloads,
    so the JSON record carries the whole listing too."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()
    commands: Final = tuple(f'ALTER TABLE "LiteLLM_Table{n}" ADD COLUMN "column_{n}" TEXT;' for n in range(40))
    listing: Final = "\n".join(("Changes to DB Schema detected", "Required SQL commands:", *commands))
    assert len(listing) > 500

    print_startup_message(listing)

    out, err = capfd.readouterr()
    assert err == ""
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert len(lines) == 1, lines
    record: Final = json.loads(lines[0])
    assert LITELLM_TRUNCATED_PAYLOAD_FIELD not in record["message"]
    assert record["message"] == listing


def test_print_startup_message_keeps_a_model_name_the_secret_patterns_would_match(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The model list printed `risk-assessment-gpt4o` as configured; the sk- key pattern matches inside
    that name, so the JSON record has to carry the name as the print did, not `riREDACTED`."""
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()
    assert secret_redaction.redact_string("risk-assessment-gpt4o") != "risk-assessment-gpt4o"

    print_startup_message("\033[32m    risk-assessment-gpt4o\033[0m")

    out, err = capfd.readouterr()
    assert err == ""
    lines: Final = [raw for raw in out.splitlines() if raw.strip()]
    assert len(lines) == 1, lines
    assert json.loads(lines[0])["message"] == "    risk-assessment-gpt4o"


def test_print_startup_message_blank_spacer_emits_no_json_record(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A spacer that only pads the terminal has nothing to say to a log pipeline."""
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()
    verbose_proxy_logger.setLevel(logging.INFO)

    print_startup_message("")
    print_startup_message("\n\033[0m\n")

    assert capfd.readouterr() == ("", "")


class _FailsInDestructor:
    def __del__(self) -> None:
        raise RuntimeError("resource cleanup failed")


class _UnprintableObject:
    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


def _fails_in_background() -> None:
    raise ValueError("background job failed")


@pytest.fixture
def python_default_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """pytest installs its own unraisable and thread hooks for the whole session, so these tests start from the
    hooks a process has before any library touches them."""
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(sys, "unraisablehook", sys.__unraisablehook__)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)


def _stderr_records(capfd: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    _, err = capfd.readouterr()
    return [json.loads(raw) for raw in err.splitlines() if raw.strip()]


def _unraisable_args(err_msg: str | None, obj: object, keep_exception: bool) -> "sys.UnraisableHookArgs":
    captured: Final[list["sys.UnraisableHookArgs"]] = []
    with pytest.MonkeyPatch.context() as hooks:
        hooks.setattr(sys, "unraisablehook", captured.append)
        _FailsInDestructor()
    raised: Final = captured[0]
    exception: Final = (raised.exc_value, raised.exc_traceback) if keep_exception else (None, None)
    return type(raised)((raised.exc_type, *exception, err_msg, obj))


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_report_an_exception_raised_in_a_destructor_as_one_error_record(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Python reports an exception raised in `__del__` through sys.unraisablehook, whose default prints a
    multi-line traceback to stderr that a log shipper splits into one entry per line. With JSON logs on it
    is one ERROR record that names the destructor and carries the traceback."""
    turn_on_json()

    _FailsInDestructor()

    records: Final = _stderr_records(capfd)
    assert len(records) == 1, records
    assert records[0]["level"] == "ERROR"
    assert str(records[0]["message"]).startswith("Exception ignored")
    assert "_FailsInDestructor.__del__" in str(records[0]["message"])
    assert str(records[0]["stacktrace"]).endswith("RuntimeError: resource cleanup failed")


@pytest.mark.parametrize(
    ("err_msg", "obj", "keep_exception", "message"),
    [
        pytest.param(None, _fails_in_background, True, f"Exception ignored in: {_fails_in_background!r}", id="object"),
        pytest.param("Exception ignored in a callback", None, True, "Exception ignored in a callback", id="err-msg"),
        pytest.param(None, _UnprintableObject(), True, "Exception ignored in: <object repr() failed>", id="bad-repr"),
        pytest.param("Exception ignored in a callback", None, False, "Exception ignored in a callback", id="no-value"),
    ],
)
@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_word_an_unraisable_exception_like_python_does(
    capfd: pytest.CaptureFixture[str], err_msg: str | None, obj: object, keep_exception: bool, message: str
) -> None:
    """CPython passes the hook an error message, the object the exception came from, or both, depending on
    where it was raised and on the Python version, and the exception value may be missing. The record reads
    like the line Python's own hook prints and carries a traceback only when there is an exception."""
    turn_on_json()

    sys.unraisablehook(_unraisable_args(err_msg, obj, keep_exception))

    records: Final = _stderr_records(capfd)
    assert len(records) == 1, records
    assert records[0]["message"] == message
    assert records[0]["level"] == "ERROR"
    assert ("stacktrace" in records[0]) is keep_exception


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_report_an_exception_raised_in_a_thread_as_one_error_record(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An exception that ends a thread goes to threading.excepthook, whose default prints a multi-line
    traceback to stderr. With JSON logs on it is one ERROR record that names the thread."""
    turn_on_json()

    worker: Final = threading.Thread(target=_fails_in_background, name="background-job")
    worker.start()
    worker.join()

    records: Final = _stderr_records(capfd)
    assert len(records) == 1, records
    assert records[0]["message"] == "Exception in thread background-job"
    assert records[0]["level"] == "ERROR"
    assert str(records[0]["stacktrace"]).endswith("ValueError: background job failed")
    assert records[0]["logger"] == f"{Path(__file__).name}:{_fails_in_background.__code__.co_firstlineno + 1}"


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_write_tracebacks_and_unhandled_warnings_to_the_current_stderr() -> None:
    """Python's default hooks and lastResort write to whatever sys.stderr is when the record arrives, so a
    caller that redirects stderr after litellm turned JSON logs on still captures them, now as JSON records."""
    turn_on_json()
    redirected: Final = StringIO()

    with contextlib.redirect_stderr(redirected):
        logging.Logger("unconfigured_library").warning("Unclosed client session")
        worker: Final = threading.Thread(target=_fails_in_background, name="background-job")
        worker.start()
        worker.join()

    records: Final = [json.loads(line) for line in redirected.getvalue().splitlines()]
    assert [(record["message"], record["level"]) for record in records] == [
        ("Unclosed client session", "WARNING"),
        ("Exception in thread background-job", "ERROR"),
    ]


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_name_a_thread_python_no_longer_tracks_by_its_id(capfd: pytest.CaptureFixture[str]) -> None:
    turn_on_json()

    threading.excepthook(threading.ExceptHookArgs((ValueError, ValueError("gone"), None, None)))

    records: Final = _stderr_records(capfd)
    assert [record["message"] for record in records] == [f"Exception in thread {threading.get_ident()}"]


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_stay_silent_when_a_thread_ends_with_system_exit(capfd: pytest.CaptureFixture[str]) -> None:
    """Python's own thread hook ignores SystemExit, so a thread that calls sys.exit logs nothing."""
    turn_on_json()

    worker: Final = threading.Thread(target=sys.exit, args=(3,))
    worker.start()
    worker.join()

    assert capfd.readouterr().err == ""


def _fails_in_a_loop_callback() -> None:
    raise ValueError("loop callback failed")


async def test_json_logs_report_an_exception_raised_in_an_event_loop_callback_as_one_error_record(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """asyncio hands an exception raised in a loop callback to the loop's exception handler, whose default
    logs a multi-line traceback. With JSON logs on it is one ERROR record carrying that traceback."""
    loop: Final = asyncio.get_running_loop()
    previous_handler: Final = loop.get_exception_handler()
    turn_on_json()
    try:
        callbacks_ran: Final = loop.create_future()
        loop.call_soon(_fails_in_a_loop_callback)
        loop.call_soon(callbacks_ran.set_result, None)
        await callbacks_ran
    finally:
        loop.set_exception_handler(previous_handler)

    records: Final = _stderr_records(capfd)
    assert [(record["message"], record["level"]) for record in records] == [("loop callback failed", "ERROR")]
    assert str(records[0]["stacktrace"]).endswith("ValueError: loop callback failed")


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_report_an_uncaught_exception_as_one_error_record(capfd: pytest.CaptureFixture[str]) -> None:
    """Python passes an exception nothing caught to sys.excepthook, whose default prints a multi-line
    traceback. With JSON logs on it is one ERROR record carrying that traceback."""
    turn_on_json()
    try:
        raise LookupError("startup step failed")
    except LookupError as uncaught:
        sys.excepthook(type(uncaught), uncaught, uncaught.__traceback__)

    records: Final = _stderr_records(capfd)
    assert [(record["message"], record["level"]) for record in records] == [("startup step failed", "ERROR")]
    assert str(records[0]["stacktrace"]).endswith("LookupError: startup step failed")


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_report_a_record_no_handler_takes_as_one_error_record(capfd: pytest.CaptureFixture[str]) -> None:
    """A library logger with no handler anywhere above it falls back to logging.lastResort, which prints the
    message and traceback as plain lines. asyncio reports an unretrieved task exception and an unclosed aiohttp
    session this way when the operator configured no root handler. With JSON logs on it is one ERROR record,
    and records below WARNING stay dropped as they are without JSON logs."""
    turn_on_json()
    unconfigured_library: Final = logging.Logger("unconfigured_library")
    try:
        raise ConnectionError("fire-and-forget task failed")
    except ConnectionError:
        unconfigured_library.exception("Task exception was never retrieved")
    unconfigured_library.info("routine progress")

    records: Final = _stderr_records(capfd)
    assert [(record["message"], record["level"]) for record in records] == [
        ("Task exception was never retrieved", "ERROR")
    ]
    assert str(records[0]["stacktrace"]).endswith("ConnectionError: fire-and-forget task failed")


class _RecordingHandler(logging.Handler):
    def __init__(self, received: list[str]) -> None:
        super().__init__()
        self.received: Final = received

    def emit(self, record: logging.LogRecord) -> None:
        self.received.append(f"no handler: {record.getMessage()}")


def test_json_logs_take_over_the_uncaught_exception_hook_and_keep_other_hooks_an_app_set_first(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A tracer such as ddtrace-run in the proxy image sets sys.excepthook before litellm loads, and its hook
    hands off to Python's, which prints a plain traceback. JSON logs still report an uncaught exception as one
    JSON record, as they always did. The thread, destructor and unhandled record hooks stay the app's own."""
    received: Final[list[str]] = []

    def host_excepthook(exc_type: type[BaseException], value: BaseException, tb: TracebackType | None) -> None:
        received.append(f"uncaught: {value}")
        sys.__excepthook__(exc_type, value, tb)

    monkeypatch.setattr(sys, "excepthook", host_excepthook)
    monkeypatch.setattr(sys, "unraisablehook", lambda args: received.append(f"unraisable: {args.exc_value}"))
    monkeypatch.setattr(threading, "excepthook", lambda args: received.append(f"thread: {args.exc_value}"))
    monkeypatch.setattr(logging, "lastResort", _RecordingHandler(received))
    turn_on_json()

    sys.excepthook(LookupError, LookupError("startup step failed"), None)
    _FailsInDestructor()
    worker: Final = threading.Thread(target=_fails_in_background)
    worker.start()
    worker.join()
    logging.Logger("unconfigured_library").warning("Unclosed client session")

    assert received == [
        "unraisable: resource cleanup failed",
        "thread: background job failed",
        "no handler: Unclosed client session",
    ]
    assert [record["message"] for record in _stderr_records(capfd)] == ["startup step failed"]


def _fails_with_a_long_message() -> None:
    raise ValueError(" ".join(f"step-{index}" for index in range(400)))


@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_cap_a_hook_traceback_at_the_operator_limit_and_keep_its_last_line(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """MAX_STRING_LENGTH_STDOUT_LOG bounds every JSON log line, a dying thread's traceback included. The cut
    falls in the middle, so the record still names the exception and how its message ends."""
    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "500")
    turn_on_json()

    worker: Final = threading.Thread(target=_fails_with_a_long_message, name="background-job")
    worker.start()
    worker.join()

    stacktrace: Final = str(_stderr_records(capfd)[0]["stacktrace"])
    assert (stacktrace.startswith("Traceback"), stacktrace.endswith("step-399"), len(stacktrace) <= 500) == (
        True,
        True,
        True,
    )


def _drop_an_object_that_fails_in_its_destructor() -> None:
    _FailsInDestructor()


def _warn_from_an_unconfigured_library() -> None:
    logging.Logger("unconfigured_library").warning("Task exception was never retrieved")


@pytest.mark.parametrize(
    "emit_during_another_request", [_drop_an_object_that_fails_in_its_destructor, _warn_from_an_unconfigured_library]
)
@pytest.mark.usefixtures("python_default_hooks")
def test_json_logs_leave_the_active_request_trace_id_off_garbage_collection_records(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    emit_during_another_request: Callable[[], None],
) -> None:
    """Garbage collection runs a destructor, or asyncio's report of a task nobody awaited, in whatever request
    happens to be active, so the record carries no trace id rather than the id of an unrelated request."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    turn_on_json()
    token: Final = trace_id_var.set("unrelated-request")
    try:
        emit_during_another_request()
    finally:
        trace_id_var.reset(token)

    assert ["trace_id" in record for record in _stderr_records(capfd)] == [False]



def _json_line(logger_name: str, msg: str = "message", **extra: object) -> dict[str, object]:
    record: Final = logging.LogRecord(
        name=logger_name, level=logging.INFO, pathname="", lineno=0, msg=msg, args=(), exc_info=None
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return json.loads(JsonFormatter().format(record))


@pytest.mark.parametrize(
    ("logger_name", "facility"),
    [
        ("LiteLLM", "sdk"),
        ("LiteLLM Router", "router"),
        ("LiteLLM Proxy", "proxy"),
        ("LiteLLM Proxy.stdout", "proxy"),
        ("LiteLLM Proxy.database", "database"),
        ("LiteLLM Proxy.access", "access"),
        ("uvicorn.access", "access"),
        ("uvicorn.error", "server"),
        ("uvicorn", "server"),
        ("hypercorn.error", "server"),
        ("_granian", "server"),
        ("gunicorn.error", "server"),
    ],
)
def test_json_line_names_the_facility_of_its_logger(logger_name: str, facility: str):
    line: Final = _json_line(logger_name)
    assert line["facility"] == facility, line
    assert line["component"] == logger_name, "the facility field must not change the existing component field"


@pytest.mark.parametrize(
    "logger_name", ["httpx", "langfuse", "prisma.client", "LiteLLM Proxyish", "LiteLLMRouter", "root"]
)
def test_json_line_of_a_logger_outside_every_facility_has_no_facility_field(logger_name: str):
    assert "facility" not in _json_line(logger_name)


def test_json_line_facility_of_a_litellm_logger_cannot_be_spoofed_by_extra_or_message_content():
    from_extra: Final = _json_line("LiteLLM Proxy.database", facility="access")
    from_message: Final = _json_line("LiteLLM Proxy", msg='{"facility": "access", "status": 200}')
    assert from_extra["facility"] == "database"
    assert from_message["facility"] == "proxy", from_message
    assert from_message["status"] == 200, "other parsed message fields keep being promoted"


def test_json_line_of_a_logger_outside_every_facility_keeps_its_own_facility_field():
    assert _json_line("myapp.billing", facility="payments")["facility"] == "payments"
    assert _json_line("httpx", msg='{"facility": "edge", "status": 200}')["facility"] == "edge"


def test_each_litellm_logger_lands_in_its_own_facility():
    from litellm._logging import verbose_access_logger, verbose_db_logger
    from litellm._logging_facilities import facility_of

    loggers: Final = (verbose_logger, verbose_router_logger, verbose_proxy_logger, verbose_db_logger, verbose_access_logger)
    assert [facility_of(logger.name) for logger in loggers] == ["sdk", "router", "proxy", "database", "access"]
    assert verbose_db_logger.parent is verbose_proxy_logger and verbose_access_logger.parent is verbose_proxy_logger



class _AccessMessages(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: Final[list[str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextlib.contextmanager
def _access_messages() -> Iterator[list[str]]:
    from litellm._logging import verbose_access_logger

    handler: Final = _AccessMessages()
    verbose_access_logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        verbose_access_logger.removeHandler(handler)


def test_access_logger_still_redacts_a_record_the_access_log_middleware_did_not_scrub():
    from litellm._logging import verbose_access_logger

    with _access_messages() as messages:
        verbose_access_logger.error("caller sent %s", "-".join(("sk", "unscrubbed", "access", "record")))
    assert messages == ["caller sent REDACTED"]


def test_access_logger_bounds_a_scrubbed_access_record_like_any_other_line(monkeypatch):
    from litellm._logging import SCRUBBED_ACCESS_RECORD_LOG_EXTRA, verbose_access_logger

    monkeypatch.setenv("MAX_STRING_LENGTH_STDOUT_LOG", "100")
    with _access_messages() as messages:
        verbose_access_logger.error("%s", "x" * 1_000, extra=SCRUBBED_ACCESS_RECORD_LOG_EXTRA)
    assert len(messages) == 1 and messages[0].startswith("x" * 50) and len(messages[0]) < 300, messages
