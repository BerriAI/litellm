import logging
import random
from typing import Final

import pytest

import litellm
from litellm._logging import (
    DiagnosticProcessingFilter,
    _python_process_diagnostic,
    redact_secrets,
    routed_request_correlation,
    session_id_var,
    trace_id_var,
    verbose_logger,
)
from litellm._logging_facilities import hold_to_proxy_filters
from litellm.constants import MINIMUM_CUSTOM_KEY_LENGTH
from litellm.litellm_core_utils.secret_redaction import (
    _python_redact_internal_details,
    python_redact_string,
    python_redact_structured_value,
)
from litellm.rust_bridge import diagnostics
from litellm.rust_bridge.host import logger


def test_native_records_preserve_metadata_and_redact_before_custom_handlers(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verbose_logger, "handlers", [])
    secret: Final = "sk-" + "a" * 48
    message: Final = f"Authorization: Bearer {secret}"
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        logger.emit(
            "LiteLLM",
            logging.WARNING,
            message,
            "native.rs",
            42,
            "litellm_http",
            {"retry": True, "api_key": secret},
            ("", ""),
        )

    record: Final = caplog.records[0]
    assert len(caplog.records) == 1
    assert record.getMessage() == redact_secrets(message)
    assert secret not in record.getMessage()
    assert (record.pathname, record.lineno, record.funcName) == ("native.rs", 42, "litellm_http")
    assert record.__dict__["rust_fields"]["retry"] is True
    assert secret not in str(record.__dict__["rust_fields"])


def test_native_context_is_scoped_and_respects_correlation_setting(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    context_before: Final = logger.context(("LiteLLM",))[0]
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        logger.emit("LiteLLM", logging.WARNING, "native", "native.rs", 1, "litellm_http", {}, ("session", "trace"))
        monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
        logger.emit("LiteLLM", logging.WARNING, "disabled", "native.rs", 2, "litellm_http", {}, ("hidden", "hidden"))

    first, second = caplog.records
    assert (first.__dict__["session_id"], first.__dict__["trace_id"]) == ("session", "trace")
    assert "session_id" not in second.__dict__
    assert "trace_id" not in second.__dict__
    assert (session_id_var.get(), trace_id_var.get()) == context_before


def test_native_context_carries_the_routed_request_ids_between_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)

    with routed_request_correlation({"litellm_session_id": "session", "litellm_trace_id": "trace"}):
        assert logger.context(("LiteLLM Router",))[0] == ("session", "trace")


def test_native_logging_observes_level_changes(caplog: pytest.LogCaptureFixture) -> None:
    loggers: Final = ("LiteLLM", "LiteLLM Proxy")
    with caplog.at_level(logging.ERROR, logger="LiteLLM"), caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        assert logger.context(loggers)[1] == (logging.ERROR, logging.DEBUG)
        logger.emit("LiteLLM", logging.WARNING, "filtered", "native.rs", 1, "litellm_http", {}, ("", ""))
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        assert logger.context(loggers)[1][0] == logging.WARNING
        logger.emit("LiteLLM", logging.WARNING, "visible", "native.rs", 1, "litellm_http", {}, ("", ""))

    assert [record.getMessage() for record in caplog.records] == ["visible"]


def test_a_disabled_logger_takes_no_native_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(verbose_logger, "disabled", True)

    assert logger.context(("LiteLLM",))[1] == (logging.CRITICAL + 1,)


def test_native_records_reach_the_logger_rust_names(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"), caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        logger.emit("LiteLLM Proxy", logging.DEBUG, "limiter", "hosted.rs", 1, "litellm_limiter", {}, ("", ""))
        logger.emit("LiteLLM", logging.DEBUG, "http", "http.rs", 1, "litellm_http", {}, ("", ""))

    assert [(record.name, record.levelno, record.getMessage()) for record in caplog.records] == [
        ("LiteLLM Proxy", logging.DEBUG, "limiter")
    ]


def test_native_database_lines_stay_on_the_sdk_logger_until_the_database_facility_has_a_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    database: Final = ("LiteLLM Proxy.database",)
    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"), caplog.at_level(logging.WARNING, logger="LiteLLM"):
        assert logger.context(database)[1] == (logging.WARNING,)
        logger.emit(database[0], logging.WARNING, "unset", "writer.rs", 1, "litellm_spend_log_writer", {}, ("", ""))
        hold_to_proxy_filters(logging.getLogger(database[0]), shown_as_proxy=False)
        try:
            with caplog.at_level(logging.DEBUG, logger=database[0]):
                assert logger.context(database)[1] == (logging.DEBUG,)
                logger.emit(database[0], logging.DEBUG, "set", "writer.rs", 2, "litellm_spend_log_writer", {}, ("", ""))
        finally:
            hold_to_proxy_filters(logging.getLogger(database[0]), shown_as_proxy=True)

    assert [(record.name, record.getMessage()) for record in caplog.records] == [
        ("LiteLLM", "unset"),
        ("LiteLLM Proxy.database", "set"),
    ]


def test_native_redis_timeouts_share_the_redis_py_timeout_throttle(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from redis.exceptions import TimeoutError as RedisTimeoutError

    from litellm.caching import redis_cache as redis_cache_module
    from litellm.caching.redis_cache import RedisTimeoutLogThrottle, log_redis_failure

    monkeypatch.setattr(
        redis_cache_module, "redis_timeout_log_throttle", RedisTimeoutLogThrottle(interval=5.0, clock=lambda: 1_000.0)
    )
    store: Final = "litellm_redis_store::rate_limits"
    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        logger.emit(
            "LiteLLM", logging.WARNING, "native timeout", "mod.rs", 1, store, {"redis.failure": "timeout"}, ("", "")
        )
        log_redis_failure(verbose_logger, logging.WARNING, "redis-py timeout", RedisTimeoutError("timed out"))
        logger.emit(
            "LiteLLM",
            logging.WARNING,
            "native timeout again",
            "mod.rs",
            2,
            store,
            {"redis.failure": "timeout"},
            ("", ""),
        )
        logger.emit(
            "LiteLLM", logging.WARNING, "native refused", "mod.rs", 3, store, {"redis.failure": "transport"}, ("", "")
        )

    assert [(record.getMessage(), record.levelno) for record in caplog.records] == [
        ("native timeout", logging.WARNING),
        ("redis-py timeout: timed out", logging.DEBUG),
        ("native timeout again", logging.DEBUG),
        ("native refused", logging.WARNING),
    ]


@pytest.mark.parametrize(
    "text",
    (
        "Authorization: Bearer abcdefghijklmnop",
        "s3_secret_access_key=secret123",
        "postgres://user:pass@database.internal/name",
        '{"type":"service_account","private_key":"secret123"}',
        "GET /v1?key=abcdefghij&page=2",
    ),
)
def test_native_credential_patterns_match_python(text: str) -> None:
    from litellm.rust_bridge._rust import DiagnosticProcessor

    processor: Final = DiagnosticProcessor(MINIMUM_CUSTOM_KEY_LENGTH)
    assert processor.redact_text(text) == python_redact_string(text)
    assert processor.redact_structured_text("api_key", "secret123") == python_redact_structured_value(
        "api_key", "secret123"
    )


def test_native_client_redaction_matches_python() -> None:
    from litellm.rust_bridge._rust import DiagnosticProcessor

    text: Final = "error at /etc/secrets/config on db.internal\nTraceback (most recent call last):\nsecret"
    processor: Final = DiagnosticProcessor(MINIMUM_CUSTOM_KEY_LENGTH)
    assert processor.redact_client_message(text) == _python_redact_internal_details(text)


_CLIENT_TEXT_PIECES: Final = (
    "a",
    "Z",
    "9",
    "-",
    ".",
    "..",
    "_",
    " ",
    "é",
    "/",
    ":",
    "\\",
    "'",
    "internal",
    "local",
    "corp",
    "lan",
    "10",
    "192.168",
    "0.0.1",
    "/etc/x",
    "C:\\x",
    "localhost",
    "lanx",
)


def _random_client_text(rng: random.Random) -> str:
    return "".join(rng.choice(_CLIENT_TEXT_PIECES) for _ in range(rng.randint(1, 12)))


def test_native_client_redaction_matches_python_on_hostname_runs() -> None:
    from litellm.rust_bridge._rust import DiagnosticProcessor

    rng: Final = random.Random(0)
    processor: Final = DiagnosticProcessor(MINIMUM_CUSTOM_KEY_LENGTH)
    texts: Final = tuple(_random_client_text(rng) for _ in range(5000))
    mismatches: Final = tuple(
        text for text in texts if processor.redact_client_message(text) != _python_redact_internal_details(text)
    )

    assert mismatches == ()


@pytest.mark.parametrize("piece", ("a.", "a-"), ids=("dotted", "hyphenated"))
def test_native_client_redaction_finishes_a_long_run_of_hostname_pieces(piece: str) -> None:
    from litellm.rust_bridge._rust import DiagnosticProcessor

    text: Final = piece * 8192

    assert DiagnosticProcessor(MINIMUM_CUSTOM_KEY_LENGTH).redact_client_message(text) == text


def test_native_diagnostic_batch_matches_python() -> None:
    from litellm.rust_bridge._rust import DiagnosticProcessor

    message: Final = "é" * 110 + "sk-" + "q" * 48 + "界" * 1000
    exception: Final = "document=" + "Q" * 200
    stack: Final = "api_key=secret123"
    leaves: Final = (("api_key", "secret123"), (None, "safe"))
    processor: Final = DiagnosticProcessor(MINIMUM_CUSTOM_KEY_LENGTH)
    rust: Final = processor.process_diagnostic(message, exception, stack, leaves, (True, 20, 500))
    python: Final = _python_process_diagnostic(message, exception, stack, leaves, True, 20, 500)

    assert rust[:3] == python[:3]
    assert tuple(rust[3]) == python[3]
    assert rust[4] == python[4]
    assert "sk-qq" not in rust[0]
    assert len(rust[0]) <= 500
    assert rust[3] == ["REDACTED", "safe"]


def test_missing_native_diagnostic_processor_falls_back_before_record_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1")
    diagnostics.PROCESSOR.override(None)
    try:
        record: Final = logging.makeLogRecord({"name": "LiteLLM", "levelno": logging.INFO, "msg": "api_key=secret123"})
        assert DiagnosticProcessingFilter().filter(record) is True
        assert record.getMessage() == "REDACTED"
    finally:
        diagnostics.PROCESSOR.reset()


def test_unsupported_unicode_uses_safe_python_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1")
    assert redact_secrets("broken\ud800 api_key=secret123") == "broken\ud800 REDACTED"
