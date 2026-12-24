import logging
import logging.config
import sys
import time
import traceback
from collections.abc import Callable
from io import StringIO
from typing import Final
from unittest.mock import patch

import pytest

from litellm._logging import (
    JsonFormatter,
    redact_string,
    _secret_filter,
    redact_internal_details_from_client_message,
    verbose_logger,
    verbose_proxy_logger,
    verbose_router_logger,
)
from litellm.litellm_core_utils.secret_redaction import (
    redact_internal_details,
    redact_structured_value,
    redact_tokens,
)

SECRET = "sk-proj-abc123def456ghi789jklmnopqrst"


@pytest.mark.timeout(10)
@pytest.mark.parametrize("header", ("-----BEGIN PRIVATE KEY-----\n", "-----BEGIN PRIVATE KEY----- ", "-----BEGIN A"))
def test_token_redaction_preserves_many_unterminated_pem_blocks(header: str) -> None:
    text: Final = header * 24_000
    assert redact_tokens(text) == text


@pytest.mark.timeout(10)
def test_token_redaction_preserves_many_failed_jwt_starts_and_finds_an_inner_key() -> None:
    text: Final = "eyJaaaaaaaaaa-" * 24_000
    assert redact_tokens(text + "sk-" + "a" * 20) == text + "REDACTED"


@pytest.mark.parametrize(
    "token",
    (
        "ya29." + "a" * 20,
        "AKIA" + "A" * 16,
        "sk-" + "a" * 50_000,
        "sk_live_" + "a" * 24,
        "rk_test_" + "a" * 24,
        "AIza" + "a" * 35,
        "dapi" + "a" * 32,
        "ghp_" + "a" * 36,
        "github_pat_" + "a" * 82,
        "glpat-" + "a" * 20,
        "lin_api_" + "a" * 40,
        "xoxb-" + "a" * 10,
        "hf_" + "a" * 34,
        "npm_" + "a" * 36,
        "pypi-AgEIcHlwaS5vcmc" + "a" * 50,
        "SG." + "a" * 22 + "." + "a" * 43,
        "eyJ" + "a" * 50_000 + ".eyJ" + "b" * 50_000 + ".c",
        "-----BEGIN " + "A" * 50_000 + " PRIVATE KEY-----\nbody\n-----END PRIVATE KEY-----",
    ),
)
def test_token_redaction_masks_known_token_shapes(token: str) -> None:
    assert redact_tokens("credential=" + token + " !") == "credential=REDACTED !"


@pytest.mark.parametrize(
    "text,expected",
    (
        ("", ""),
        ("password: ordinary text", "password: ordinary text"),
        ("sk-short", "sk-short"),
        ("eyJ" + "a" * 12 + ".e30.fake_signature", "REDACTED"),
        ("eyJ" + "a" * 12 + ".x.fake_signature", "REDACTED"),
        ("not_a_json_header.e30.fake_signature", "not_a_json_header.e30.fake_signature"),
        ("eyJ" + "a" * 12 + "..fake_signature", "eyJ" + "a" * 12 + "..fake_signature"),
        ("SG." + "a" * 22 + "." + "b" * 42 + "- ", "REDACTED "),
        ("SG." + "a" * 22 + "." + "b" * 42 + "_ ", "REDACTED "),
        ("SG." + "a" * 22 + "." + "b" * 43 + "-x", "SG." + "a" * 22 + "." + "b" * 43 + "-x"),
        ("eyJ" + "a" * 12 + "-SG." + "a" * 22 + "." + "b" * 43, "REDACTED"),
        ("wordghp_" + "a" * 36, "wordghp_" + "a" * 36),
        ("éghp_" + "a" * 36, "éghp_" + "a" * 36),
        (r"\nghp_" + "a" * 36, r"\nREDACTED"),
        ("AKIA" + "A" * 17, "AKIA" + "A" * 17),
        ("-----BEGIN PRIVATE KEY-----\nmissing end", "-----BEGIN PRIVATE KEY-----\nmissing end"),
        ("-----BEGIN PRIVATE KEY----- -----END PRIVATE KEY-----", "REDACTED"),
        ("-----BEGIN PRIVATE KEY-----\n-----END RSA PRIVATE KEY-----", "REDACTED"),
        (
            "-----BEGIN PRIVATE KEY-----\n-----BEGIN PRIVATE KEY-----\n-----END PRIVATE KEY-----",
            "-----BEGIN PRIVATE KEY-----\nREDACTED",
        ),
        ("-----BEGIN BAD-----\n-----END PRIVATE KEY-----", "-----BEGIN BAD-----\n-----END PRIVATE KEY-----"),
        (
            "eyJa-sk-short-----BEGIN PRIVATE KEY-----x-----END PRIVATE KEY-----",
            "eyJa-sk-shortREDACTED",
        ),
    ),
)
def test_token_redaction_preserves_matching_rules(text: str, expected: str) -> None:
    assert redact_tokens(text) == expected


@pytest.mark.parametrize("character", ("é", "²", "\u0301", "\U00014153", "\u1c89"))
def test_token_boundaries_follow_python_unicode_version(character: str) -> None:
    token: Final = "ghp_" + "A" * 36
    key: Final = "AKIA" + "A" * 16
    expected_token: Final = token if character.isalnum() else "REDACTED"
    expected_key: Final = key if character.isalnum() else "REDACTED"
    assert redact_tokens(character + token) == character + expected_token
    assert redact_tokens(key + character) == expected_key + character


@pytest.mark.parametrize(
    "content,expected",
    (
        ("-----BEGIN RSA PRIVATE KEY-----\nbody\n-----END RSA PRIVATE KEY-----", "REDACTED"),
        ("ya29." + "a" * 20, "REDACTED"),
        ("SG." + "a" * 22 + "." + "b" * 42 + "-", "REDACTED"),
        ("AKIA" + "A" * 16 + "é", "AKIA" + "A" * 16 + "é"),
        (
            "SG." + "a" * 22 + "." + "b" * 43 + "!eyJ" + "a" * 12 + ".eyJ" + "b" * 12 + ".c",
            "REDACTED!REDACTED",
        ),
        (
            "sk-" + "a" * 20,
            "REDACTED",
        ),
    ),
)
def test_failed_jwt_header_does_not_hide_other_tokens(content: str, expected: str) -> None:
    prefix: Final = "eyJa-"
    assert redact_tokens(prefix + content) == prefix + expected


@pytest.mark.parametrize("suffix", ("", "..signature", ".body."))
def test_failed_jwt_run_masks_each_embedded_bounded_key(suffix: str) -> None:
    run: Final = "eyJaaaaaaaaaa-AKIA" + "A" * 16 + "-"
    expected: Final = "eyJaaaaaaaaaa-REDACTED-"
    assert redact_tokens(run * 24_000 + suffix) == expected * 24_000 + suffix


@pytest.mark.parametrize(
    "text, replacement, expected",
    (
        ("\u0301sk-" + "a" * 20, "hidden", "\u0301hidden"),
        ("²sk-" + "a" * 20, "hidden", "²sk-" + "a" * 20),
        ("\ud800sk-" + "a" * 20, "hidden", "\ud800hidden"),
        ("sk-" + "a" * 20, r"\n", "\n"),
        ("sk-" + "a" * 20, "", ""),
    ),
)
def test_token_redaction_preserves_unicode_and_replacement_semantics(
    text: str, replacement: str, expected: str
) -> None:
    assert redact_tokens(text, replacement) == expected


@pytest.fixture(autouse=True)
def _enable_redaction():
    """Ensure secret redaction is on (the default) for all tests in this module."""
    with patch("litellm._logging._ENABLE_SECRET_REDACTION", True):
        yield


def _capture_logger_output(fn):
    """Run fn with all litellm loggers wired to a StringIO buffer, return output."""
    buf = StringIO()
    h = logging.StreamHandler(buf)
    h.addFilter(_secret_filter)
    loggers = [verbose_logger, verbose_proxy_logger, verbose_router_logger]
    saved = [(lg, lg.handlers[:], lg.level) for lg in loggers]
    for lg in loggers:
        lg.handlers.clear()
        lg.addHandler(h)
        lg.setLevel(logging.DEBUG)
    try:
        fn()
        return buf.getvalue()
    finally:
        for lg, handlers, level in saved:
            lg.handlers.clear()
            for old_h in handlers:
                lg.addHandler(old_h)
            lg.setLevel(level)


def test_redact_string_catches_secret_patterns():
    """Core regex patterns redact known secret formats."""
    cases = [
        "Bearer eyJhbGciOiJSUzI1NiJ9.payload.sig",
        "api_key=a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6",
        "password=supersecretpassword123",
        "postgresql://admin:s3cretpass@db.example.com:5432/mydb",
        SECRET,
    ]
    for secret in cases:
        result = redact_string("msg: " + secret)
        assert secret not in result, f"{secret!r} was not redacted"
        assert "REDACTED" in result

    normal = "Loaded model gpt-4 with 3 replicas on us-east-1"
    assert redact_string(normal) == normal


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_diagnostic_redaction_policy_matches_across_backends(monkeypatch: pytest.MonkeyPatch, native: bool) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact_string("GET /v1?api_key=abcdefgh12345&page=2") == "GET /v1?REDACTED&page=2"
    assert redact_structured_value("db_url", "postgresql://reader@example.org/database") == "REDACTED"
    assert redact_internal_details("failed at /etc/service/keys on db.internal") == "failed at REDACTED on REDACTED"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
@pytest.mark.parametrize(
    ("message", "expected"),
    [
        pytest.param(
            "image https://example.com/images/cat.png returned 404",
            "image https://example.com/images/cat.png returned 404",
            id="url_path_kept",
        ),
        pytest.param("failed at /home/app/keys.json", "failed at REDACTED", id="server_path_redacted"),
        pytest.param(
            "open failed at /app/tmp/cache/key.json", "open failed at REDACTED", id="nested_system_folder_redacted"
        ),
        pytest.param("cannot read ./var/lib/x and ../tmp/y", "cannot read REDACTED and REDACTED", id="relative_redacted"),
        pytest.param("loaded file:///tmp/model.bin", "loaded file://REDACTED", id="file_url_path_redacted"),
        pytest.param(
            "model hosted_vllm//mnt/models/llama-3 failed", "model hosted_vllm/REDACTED failed", id="double_slash_path"
        ),
        pytest.param("socket unix:///var/run/engine.sock", "socket unix://REDACTED", id="empty_host_url_path"),
        pytest.param("db sqlite:////tmp/cache.db", "db sqlite:///REDACTED", id="absolute_sqlite_path"),
        pytest.param("//tmp/cache/key.json missing", "/REDACTED missing", id="doubled_slash_at_the_start"),
        pytest.param("config ~/tmp/app/config.yaml", "config ~REDACTED", id="home_relative_path"),
        pytest.param("clone user@/home/git/repo.git", "clone user@REDACTED", id="path_after_an_at_sign"),
        pytest.param(
            "read /data/date=2026-01-01/tmp/part-0.parquet",
            "read /data/date=2026-01-01REDACTED",
            id="folder_after_an_unmatched_segment",
        ),
        pytest.param("loaded file://tmp/model.bin", "loaded file:/REDACTED", id="file_url_with_a_folder_as_host"),
        pytest.param("open C://Users/alice/app.py failed", "open C:/REDACTED failed", id="drive_letter_scheme"),
        pytest.param("sock unix://var/run/docker.sock", "sock unix:/REDACTED", id="folder_as_host"),
        pytest.param(
            "src file://localhost/home/alice/app.py", "src file://localhostREDACTED", id="file_url_on_localhost"
        ),
        pytest.param("clone ssh://git@/home/git/repo.git", "clone ssh://git@REDACTED", id="empty_host_after_user"),
        pytest.param(
            "image https://example.com/app/tmp/cat.png returned 404",
            "image https://example.com/appREDACTED returned 404",
            id="url_path_with_system_folder_cut_as_main_does",
        ),
        pytest.param(
            r"upstream said\nfile://localhost/home/alice/app.py",
            r"upstream said\nfile://localhostREDACTED",
            id="file_url_after_escaped_newline",
        ),
        pytest.param("open D://data/home/alice/x", "open D://dataREDACTED", id="drive_letter_scheme_with_nested_folder"),
        pytest.param("call http://:8000/home/x", "call http://:8000REDACTED", id="url_with_only_a_port"),
        pytest.param("sock unix://./var/run/docker.sock", "sock unix://.REDACTED", id="dot_host"),
        pytest.param(
            r"engine crashed\n\t/usr/local/lib/python3.12/site-packages/vllm/engine/core.py:512 RuntimeError",
            r"engine crashed\n\tREDACTED RuntimeError",
            id="server_path_after_escaped_tab_redacted",
        ),
        pytest.param(
            r'{"detail": "boom\n/srv/app/main.py"}',
            r'{"detail": "boom\nREDACTED"}',
            id="server_path_after_escaped_newline_redacted",
        ),
    ],
)
def test_client_redaction_scrubs_every_server_path_main_scrubs(
    monkeypatch: pytest.MonkeyPatch, native: bool, message: str, expected: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact_internal_details(message) == expected


_UPSTREAM_TRACEBACK: Final = """OpenAIException - Traceback (most recent call last):
  File "/srv/model/server.py", line 88, in generate
    output = model(**batch)
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"""


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
@pytest.mark.parametrize(
    ("message", "expected"),
    [
        pytest.param(
            _UPSTREAM_TRACEBACK,
            "OpenAIException - torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
            id="upstream_reason_kept",
        ),
        pytest.param(
            "litellm.APIConnectionError: 'str' object has no attribute 'get'\nTraceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 3, in handler\n'
            "AttributeError: 'str' object has no attribute 'get'",
            "litellm.APIConnectionError: 'str' object has no attribute 'get'",
            id="reason_already_in_the_message",
        ),
        pytest.param(
            "litellm.APIConnectionError: upstream said no\nsecond line of the reason\n"
            "Traceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 3, in handler\n'
            "RuntimeError: upstream said no\nsecond line of the reason",
            "litellm.APIConnectionError: upstream said no\nsecond line of the reason",
            id="multi_line_reason_already_in_the_message",
        ),
        pytest.param(
            "OpenAIException - ValueError: unknown adapter, check the adapter field\n"
            "Traceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 3, in handler\n'
            "ValueError: unknown adapter",
            "OpenAIException - ValueError: unknown adapter, check the adapter field",
            id="reason_already_named_before_the_traceback",
        ),
        pytest.param(
            "lookup failed\nTraceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 3, in handler\n'
            "KeyError: 'deployment'\n\n"
            "During handling of the above exception, another exception occurred:\n\n"
            "Traceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 5, in handler\n'
            "ValueError: no healthy deployment\n\n"
            "The above exception was the direct cause of the following exception:\n\n"
            "Traceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 7, in handler\n'
            "RuntimeError: routing gave up",
            "lookup failed RuntimeError: routing gave up",
            id="chained_traceback_keeps_the_final_reason",
        ),
        pytest.param(
            "first failed\nTraceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 3, in handler\n'
            "KeyError: 'deployment'\n"
            "second failed\nTraceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 5, in handler\n'
            "ValueError: no healthy deployment\n\n"
            "During handling of the above exception, another exception occurred:\n\n"
            "Traceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 7, in handler\n'
            "RuntimeError: routing gave up",
            "first failed KeyError: 'deployment'",
            id="later_chain_does_not_replace_the_first_reason",
        ),
        pytest.param(
            "litellm.BadRequestError: invalid request\nTraceback (most recent call last):\n"
            '  File "/srv/app/main.py", line 3, in handler\n'
            "ValueError: invalid",
            "litellm.BadRequestError: invalid request ValueError: invalid",
            id="reason_text_inside_the_message_is_still_kept",
        ),
        pytest.param(
            "upstream failed Traceback (most recent call last): see the log\nValueError: boom",
            "upstream failed",
            id="marker_line_that_is_not_a_python_traceback",
        ),
    ],
)
def test_client_redaction_drops_a_traceback_but_keeps_its_reason(
    monkeypatch: pytest.MonkeyPatch, native: bool, message: str, expected: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact_internal_details(message) == expected


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_an_mcp_authorization_token_is_redacted_by_its_key_name(monkeypatch: pytest.MonkeyPatch, native: bool) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    body: Final = '{"mcp_servers": [{"name": "docs", "authorization_token": "opaque-mcp-credential"}]}'

    assert redact_string(body) == '{"mcp_servers": [{"name": "docs", "REDACTED"}]}'
    assert redact_structured_value("authorization_token", "opaque-mcp-credential") == "REDACTED"
    assert redact_structured_value("authorization_note", "opaque-mcp-credential") == "opaque-mcp-credential"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_a_responses_mcp_tool_authorization_is_redacted_by_its_key_name(
    monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    json_body: Final = '{"tools": [{"type": "mcp", "server_label": "docs", "authorization": "opaque-mcp-credential"}]}'
    curl_body: Final = "-d '{'tools': [{'type': 'mcp', 'authorization': 'opaque-mcp-credential'}]}'"
    masked_header: Final = "-H 'Authorization: Bearer sk-p****abcd'"

    assert redact_string(json_body) == '{"tools": [{"type": "mcp", "server_label": "docs", "REDACTED"}]}'
    assert redact_string(curl_body) == "-d '{'tools': [{'type': 'mcp', 'REDACTED'}]}'"
    assert redact_string(masked_header) == masked_header
    assert redact_structured_value("authorization", "opaque-mcp-credential") == "REDACTED"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
@pytest.mark.parametrize(
    "body",
    ('{"requires_authorization": true, "x_authorization": "on"}', '{"authorization": null}', "{'authorization': None}"),
)
def test_an_authorization_key_inside_another_name_or_holding_a_literal_is_kept(
    monkeypatch: pytest.MonkeyPatch, native: bool, body: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact_string(body) == body


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
@pytest.mark.parametrize(
    "credential", ("null-opaque-mcp-credential", "false.opaque-mcp-credential", "None:opaque-mcp-credential")
)
def test_an_authorization_value_that_only_starts_with_a_literal_is_redacted(
    monkeypatch: pytest.MonkeyPatch, native: bool, credential: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact_string(f'{{"authorization": "{credential}"}}') == '{"REDACTED"}'


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
@pytest.mark.parametrize("masked", ("Bearer sk-p****abcd", "Bearer sk-***", "sk-p****abcd"))
def test_an_authorization_value_litellm_already_masked_keeps_its_hint(
    monkeypatch: pytest.MonkeyPatch, native: bool, masked: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    json_header: Final = f'{{"Authorization": "{masked}"}}'

    assert redact_structured_value("Authorization", masked) == masked
    assert redact_string(json_header) == json_header
    assert redact_structured_value("authorization", "Bearer opaque-mcp-credential") == "REDACTED"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
@pytest.mark.parametrize("scheme", ("Bearer", "Basic", "bearer"))
def test_a_value_with_an_auth_scheme_is_redacted_whole_under_a_secret_key_name(
    monkeypatch: pytest.MonkeyPatch, native: bool, scheme: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    line: Final = f'data: "authorization_token": "{scheme} opaque-mcp-credential", "name": "docs"'

    assert redact_string(line) == 'data: "REDACTED", "name": "docs"'


@pytest.mark.parametrize(
    "connection_string",
    [
        "postgres://admin:pass3cret@db.example.com:5432/mydb",
        "redis://:pass3cret@cache.example.com:6379",
        "postgres://admin:pass/s3cret@db.example.com:5432/mydb",
        "amqp://admin:pass:s3cret@rabbit:5672",
        "https://ad@min:pass3cret@host",
        # An unencoded "@" inside the password, with a ":" after it
        "postgresql://admin:p@ss3cret:2026@db.example.com:5432/mydb",
        "amqp://guest:gu@st3cret:1@rabbit:5672/",
        # An AWS RDS IAM auth token is a presigned query string used as the
        # password, so the userinfo runs to several hundred characters.
        "postgresql://litellm:host%3A5432%2F%3FAction%3Dconnect%26X-Amz-Signature%3D"
        + "f" * 540
        + "s3cret@db.host:5432/litellm",
    ],
)
def test_redact_string_still_catches_connection_string_credentials(connection_string):
    """The bounded userinfo pattern must keep matching real connection strings."""
    assert "s3cret" not in redact_string(connection_string)


def _redaction_cost(url_bytes: int) -> float:
    url: Final = "/x?u=" + "a://" * (url_bytes // 4)

    def once() -> float:
        started = time.perf_counter()
        redact_string(url)
        return time.perf_counter() - started

    return min(once() for _ in range(3))


def test_redact_string_stays_sub_quadratic_on_a_long_adversarial_url():
    """Access-log redaction runs on attacker-controlled request lines, so quadrupling
    a URL of scheme separators must not multiply the cost by sixteen. Comparing two
    sizes rather than asserting a wall-clock ceiling keeps this honest on a slow box:
    the unbounded pattern this replaced cost 5s at 4 KB and 314s at 16 KB."""
    growth: Final = _redaction_cost(16 * 1024) / _redaction_cost(4 * 1024)

    assert growth < 11.0, f"cost grew {growth:.1f}x for 4x the URL length"


def test_redact_string_catches_minimum_length_virtual_key():
    """Regression test for LIT-4355: keys at the enforced 16-char minimum
    (MINIMUM_CUSTOM_KEY_LENGTH) must be treated as key-shaped by the scrubber."""
    minimum_length_key = "sk-abcdefghijklm"
    assert len(minimum_length_key) == 16
    result = redact_string("msg: " + minimum_length_key)
    assert minimum_length_key not in result
    assert "REDACTED" in result


def test_filter_redacts_secrets_in_logger_output():
    def log_messages():
        verbose_logger.debug("Key: " + SECRET)
        verbose_logger.debug("Normal message with no secrets")

    output = _capture_logger_output(log_messages)
    assert SECRET not in output
    assert "REDACTED" in output
    assert "Normal message with no secrets" in output


def test_filter_redacts_percent_style_args():
    """Secrets passed as %-style args should be redacted."""

    def log_messages():
        verbose_logger.debug("key=%s region=%s", SECRET, "us-east-1")

    output = _capture_logger_output(log_messages)
    assert SECRET not in output
    assert "us-east-1" in output


def test_filter_redacts_non_string_args():
    """Secrets inside dicts/lists passed as %-style args should be redacted."""

    def log_messages():
        verbose_logger.debug("Config: %s", {"nested": {"key": SECRET}})
        verbose_logger.debug("Keys: %s", [SECRET])

    output = _capture_logger_output(log_messages)
    assert SECRET not in output
    assert "REDACTED" in output


def test_filter_redacts_exception_tracebacks():
    """Secrets embedded in exception messages must be redacted in tracebacks."""

    def log_messages():
        try:
            raise ValueError(f"Auth failed with key {SECRET}")
        except ValueError:
            verbose_logger.exception("Something went wrong")

    output = _capture_logger_output(log_messages)
    assert SECRET not in output
    assert "REDACTED" in output
    assert "Something went wrong" in output


def test_filter_redacts_extra_fields():
    """Secrets passed via extra={...} must be redacted on the record."""
    record = logging.LogRecord(
        name="test",
        level=logging.DEBUG,
        pathname="",
        lineno=0,
        msg="request completed",
        args=(),
        exc_info=None,
    )
    record.api_key = SECRET
    record.region = "us-east-1"

    _secret_filter.filter(record)

    assert SECRET not in record.api_key
    assert "REDACTED" in record.api_key
    assert record.region == "us-east-1"


def test_filter_preserves_uvicorn_color_message_args():
    """Regression test: uvicorn's startup banner logs a plain message plus a
    colorized `extra={"color_message": ...}` copy of the same "%s://%s:%d" template,
    both meant to be filled in from record.args. uvicorn's own ColourizedFormatter
    re-substitutes color_message against record.args when writing to a TTY, instead
    of using the already-formatted record.msg.

    Before this fix, the filter cleared record.args after substituting only
    record.msg, so color_message was rendered with args=None and the raw
    "%s://%s:%d" placeholders were printed instead of the real host/port.
    """
    from uvicorn.logging import DefaultFormatter

    addr_format = "%s://%s:%d"
    plain_message = f"Uvicorn running on {addr_format} (Press CTRL+C to quit)"
    color_message = f"Uvicorn running on {addr_format} (Press CTRL+C to quit)"

    logger = logging.getLogger("uvicorn.error")
    saved_handlers, saved_level = logger.handlers[:], logger.level
    buf = StringIO()
    handler = logging.StreamHandler(buf)
    formatter = DefaultFormatter("%(levelprefix)s %(message)s")
    formatter.use_colors = True
    handler.setFormatter(formatter)
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    try:
        logger.info(
            plain_message,
            "http",
            "0.0.0.0",
            4000,
            extra={"color_message": color_message},
        )
        output = buf.getvalue()
    finally:
        logger.handlers = saved_handlers
        logger.setLevel(saved_level)

    assert "%s" not in output and "%d" not in output, f"unsubstituted placeholders leaked: {output!r}"
    assert "http://0.0.0.0:4000" in output


def test_filter_redacts_secrets_substituted_into_color_message():
    """The color_message substitution runs before the extra-field redaction
    loop, so a secret arriving through record.args lands in color_message and
    must still be scrubbed. Substituting after that loop would ship the secret
    to any colorized handler."""
    record = logging.LogRecord(
        name="uvicorn.error",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="connecting with %s",
        args=(SECRET,),
        exc_info=None,
    )
    record.color_message = "connecting with %s"

    _secret_filter.filter(record)

    assert SECRET not in record.color_message
    assert "REDACTED" in record.color_message


def test_disable_redaction_passes_secrets_through():
    """When LITELLM_DISABLE_REDACT_SECRETS=true, secrets pass through."""
    with patch("litellm._logging._ENABLE_SECRET_REDACTION", False):
        record = logging.LogRecord(
            name="test",
            level=logging.DEBUG,
            pathname="",
            lineno=0,
            msg="key=" + SECRET,
            args=(),
            exc_info=None,
        )
        _secret_filter.filter(record)
        assert "sk-proj-" in record.msg


def test_x_api_key_regex_does_not_consume_json_delimiters():
    """x-api-key pattern must stop before closing quotes/braces so JSON stays valid."""
    # Simulates a JSON log line containing an x-api-key header value
    json_line = '{"headers": {"x-api-key": "secret123"}, "status": 200}'
    result = redact_string(json_line)
    # The secret value should be redacted
    assert "secret123" not in result
    assert "REDACTED" in result
    # Closing delimiter must survive so the line is still valid-ish JSON
    assert '"status": 200' in result
    assert "}" in result


def test_json_excepthook_redacts_secrets():
    """Unhandled exceptions in JSON mode must have secrets redacted."""
    buf = StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    h.addFilter(_secret_filter)

    # Capture what the excepthook would emit
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg=f"Connection failed with key {SECRET}",
        args=(),
        exc_info=None,
    )
    # Simulate the filter + formatter pipeline
    _secret_filter.filter(record)
    output = h.formatter.format(record)
    assert SECRET not in output
    assert "REDACTED" in output


def test_json_excepthook_redacts_traceback_secrets():
    """Unhandled exception tracebacks in JSON mode must have secrets redacted."""
    buf = StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    h.addFilter(_secret_filter)

    try:
        raise RuntimeError(f"Failed to auth with {SECRET}")
    except RuntimeError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg=str(exc_info[1]),
        args=(),
        exc_info=exc_info,
    )
    _secret_filter.filter(record)
    output = h.formatter.format(record)
    assert SECRET not in output
    assert "REDACTED" in output


def test_xai_key_redaction_catches_proxy_log_and_config_dump():
    """xai_key is redacted in proxy log and config dump formats."""
    cases = [
        ("setting litellm.xai_key=xai-test-secret-123456", "xai-test-secret-123456"),
        ("'xai_key': 'xai-test-secret-123456'", "xai-test-secret-123456"),
    ]
    for secret_line, secret in cases:
        result = redact_string(secret_line)
        assert secret not in result
        assert "REDACTED" in result, f"xai_key redaction missed: {secret_line!r}"


def test_module_level_provider_key_redaction_catches_proxy_log_format():
    """Provider module-level keys are redacted when logged by proxy startup."""
    cases = [
        ("setting litellm.groq_key=gsk-test-secret-123456", "gsk-test-secret-123456"),
        (
            "setting litellm.openai_key=openai-test-secret-123456",
            "openai-test-secret-123456",
        ),
    ]
    for secret_line, secret in cases:
        result = redact_string(secret_line)
        assert secret not in result
        assert "REDACTED" in result, f"Module-level key redaction missed: {secret_line!r}"

    safe = "cache_key=cache-value-123456"
    assert redact_string(safe) == safe


def test_key_name_redaction_catches_secrets_in_dict_repr():
    """Secrets inside dict repr strings are redacted based on key names."""
    cases = [
        # Python dict repr (the exact leak format from the bug report)
        "param_name=general_settings, param_value={'master_key': 'my-random-secret-key-1234', 'enable_jwt_auth': True}",
        # database_url
        "'database_url': 'postgres://admin:password@db.example.com:5432/litellm'",
        # JSON format
        '"database_url": "postgres://admin:password@db.example.com:5432/litellm"',
        # access_token
        "'access_token': 'some-opaque-token-value'",
        # refresh_token
        "refresh_token=my-refresh-tok-12345",
        # auth_token
        "'auth_token': 'random-auth-value'",
        # slack_webhook_url
        "'slack_webhook_url': 'https://hooks.slack.com/services/T00/B00/xxx'",
    ]
    for secret_line in cases:
        result = redact_string(secret_line)
        assert "REDACTED" in result, f"Key-name redaction missed: {secret_line!r}"

    # Non-sensitive keys should NOT be redacted
    safe = "'enable_jwt_auth': True, 'store_model_in_db': True"
    assert redact_string(safe) == safe


def test_key_name_redaction_in_general_settings_dict():
    """End-to-end: secrets inside a general_settings dict dump are redacted
    when logged through the named litellm loggers."""

    def log_messages():
        general_settings = {
            "master_key": "my-random-secret-key-1234",
            "database_url": "postgres://admin:password@db.example.com:5432/litellm",
            "enable_jwt_auth": True,
            "store_model_in_db": True,
        }
        verbose_proxy_logger.debug(f"param_name=general_settings, param_value={general_settings}")

    output = _capture_logger_output(log_messages)
    assert "my-random-secret-key-1234" not in output
    assert "REDACTED" in output
    # Non-sensitive values should survive
    assert "enable_jwt_auth" in output


# ── GCP service-account / Vertex credential redaction ──


_SAMPLE_SA_JSON = (
    '{"type": "service_account", "project_id": "my-proj-123", '
    '"private_key_id": "abc123def", '
    '"private_key": "-----BEGIN PRIVATE KEY-----\\nMIIEvQIBADANBgkq\\n-----END PRIVATE KEY-----\\n", '
    '"client_email": "sa@my-proj.iam.gserviceaccount.com", '
    '"client_id": "123456789"}'
)


def test_pem_private_key_redacted_in_json():
    result = redact_string(_SAMPLE_SA_JSON)
    assert "MIIEvQIBADA" not in result
    assert "-----BEGIN" not in result


def test_pem_private_key_redacted_in_dict_repr():
    import json

    sa = json.loads(_SAMPLE_SA_JSON)
    result = redact_string(str(sa))
    assert "MIIEvQIBADA" not in result


def test_service_account_blob_fully_redacted():
    result = redact_string(f"Got={_SAMPLE_SA_JSON}")
    assert "my-proj-123" not in result
    assert "sa@my-proj.iam.gserviceaccount.com" not in result
    assert "abc123def" not in result
    assert "MIIEvQIBADA" not in result


def test_vertex_error_message_no_credential_leak():
    """The old Vertex error format leaked the full credential JSON. Every message the
    credential loader raises today must survive redaction unchanged, which it only can
    if it never carried credential material in the first place."""
    from litellm.llms.vertex_ai.credentials_source import (
        VertexCredentialsFileInvalid,
        VertexCredentialsFileUnreadable,
        VertexCredentialsInlineNotJson,
        raise_vertex_credentials_failure,
    )

    path = "/etc/litellm/vertexai.json"
    failures = (
        VertexCredentialsFileUnreadable(path, "No such file or directory (FileNotFoundError)"),
        VertexCredentialsFileInvalid(path, "Invalid control character at: line 1 column 55"),
        VertexCredentialsInlineNotJson(
            "Expecting value: line 1 column 1 (char 0)", "Check for unescaped newlines in private_key."
        ),
    )

    for failure in failures:
        with pytest.raises(ValueError, match="vertex") as exc_info:
            raise_vertex_credentials_failure(failure)
        message = str(exc_info.value)
        assert path not in message  # the path goes to the log, not to the API caller
        assert redact_string(message) == message  # nothing to redact


def test_vertex_traceback_redacts_pem():
    traceback_text = (
        "Traceback (most recent call last):\n"
        '  File "vertex_llm_base.py", line 95\n'
        "    json_obj = json.loads(credentials)\n"
        "json.decoder.JSONDecodeError: Invalid control character\n"
        "Failed to load vertex credentials. Error: "
        "Unable to load vertex credentials from environment. "
        f"Got={_SAMPLE_SA_JSON}"
    )
    result = redact_string(traceback_text)
    assert "MIIEvQIBADA" not in result
    assert "-----BEGIN" not in result


def test_gcp_oauth_token_redacted():
    result = redact_string("access token ya29.c.c0ASRK0GZvXlongtokenhere")
    assert "ya29." not in result
    assert "REDACTED" in result


def test_non_pem_private_key_value_redacted():
    result = redact_string("'private_key': 'some-non-pem-secret-value'")
    assert "some-non-pem-secret" not in result


def test_normal_vertex_log_not_redacted():
    msg = "Vertex: Loading vertex credentials, is_file_path=True, current dir /app"
    assert redact_string(msg) == msg


THIRD_PARTY_LOGGERS = (
    "apscheduler.executors.default",
    "apscheduler.scheduler",
    "asyncio",
    "backoff",
    "httpx",
    "uvicorn.error",
)


def _capture_from_logger(logger_name: str, emit: Callable[[logging.Logger], None]) -> str:
    """Emit via `logger_name` and return only that logger's output as seen by a root handler.

    A handler on the root logger stands in for a log-shipping sink litellm does not own.
    The name predicate keeps the assertion scoped to the logger under test, so records
    from any other logger cannot decide the result.

    This idiom only reaches root when nothing between the logger and root stops
    propagation. `callHandlers` re-checks `propagate` at every level as it walks up, so
    an ANCESTOR with `propagate = False` ends the walk early and this returns an empty
    string no matter what was emitted; forcing it on the logger under test, as done
    below, is not enough. For a logger whose ancestors are configured that way, attach
    the capture handler to the logger itself and assert on that instead, and always
    assert the captured output is non-empty so a silent miss cannot pass.
    """
    buf = StringIO()
    handler = logging.StreamHandler(buf)
    handler.addFilter(lambda record: record.name == logger_name)
    lg = logging.getLogger(logger_name)
    saved = (lg.level, lg.propagate, logging.root.level)
    lg.setLevel(logging.DEBUG)
    lg.propagate = True
    logging.root.setLevel(logging.DEBUG)
    logging.root.addHandler(handler)
    try:
        emit(lg)
        return buf.getvalue()
    finally:
        logging.root.removeHandler(handler)
        lg.setLevel(saved[0])
        lg.propagate = saved[1]
        logging.root.setLevel(saved[2])


def test_third_party_logger_messages_are_redacted():
    for logger_name in THIRD_PARTY_LOGGERS:
        output = _capture_from_logger(logger_name, lambda lg: lg.error("value %s", SECRET))

        assert output.strip(), f"no record captured for {logger_name}"
        assert SECRET not in output, f"{logger_name} leaked a secret"
        assert "REDACTED" in output, f"{logger_name} was not redacted"


def test_third_party_logger_tracebacks_are_redacted():
    def emit(lg: logging.Logger) -> None:
        try:
            raise ValueError("value " + SECRET)
        except ValueError:
            lg.error("call failed", exc_info=True)

    for logger_name in THIRD_PARTY_LOGGERS:
        output = _capture_from_logger(logger_name, emit)

        assert output.strip(), f"no record captured for {logger_name}"
        assert SECRET not in output, f"{logger_name} leaked a secret in a traceback"
        assert "REDACTED" in output, f"{logger_name} traceback was not redacted"


UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


def test_redaction_survives_uvicorn_logging_reconfiguration():
    """Proxy startup hands uvicorn a logging config, and `dictConfig` replaces the handlers
    of every logger it names. Redaction is attached to the logger rather than to a handler
    so that it outlives that; moving it onto a handler would fail here.

    The config below is written out rather than imported from the one litellm ships on
    purpose. What is under test is `dictConfig` semantics, so any config that names the
    loggers exercises it; importing the real one would add coupling without adding
    coverage. The capture reads the reconfigured logger's own handler because the config
    sets `propagate = False`, which is where uvicorn's handler sits in a running proxy.
    """
    saved = tuple(
        (logging.getLogger(name), logging.getLogger(name).handlers[:], logging.getLogger(name).level)
        for name in UVICORN_LOGGERS
    )
    uvicorn_shaped_config: dict[str, object] = {
        "version": 1,
        "disable_existing_loggers": False,
        "handlers": {"default": {"class": "logging.StreamHandler"}},
        "loggers": {name: {"handlers": ["default"], "level": "INFO", "propagate": False} for name in UVICORN_LOGGERS},
    }
    try:
        logging.config.dictConfig(uvicorn_shaped_config)

        for logger_name in THIRD_PARTY_LOGGERS:
            filters = logging.getLogger(logger_name).filters
            assert _secret_filter in filters, f"{logger_name} lost redaction across reconfiguration"

        buf = StringIO()
        reconfigured = logging.getLogger("uvicorn.error")
        reconfigured.addHandler(logging.StreamHandler(buf))
        reconfigured.setLevel(logging.DEBUG)
        reconfigured.error("value %s", SECRET)
        output = buf.getvalue()

        assert output.strip(), "no record captured for uvicorn.error"
        assert SECRET not in output, "uvicorn.error leaked a secret after reconfiguration"
        assert "REDACTED" in output, "uvicorn.error was not redacted after reconfiguration"
    finally:
        for lg, handlers, level in saved:
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = True


def test_aws_credential_redaction_catches_quoted_values():
    """AWS creds appear as quoted dict-repr values, not just bare key=value."""
    cases = (
        "{'aws_secret_access_key': 'wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY'}",
        '{"aws_session_token": "IQoJb3JpZ2luX2VjEaCXVzLWVhc3QtMSJHMEUCIQ"}',
        "aws_session_token: 'FwoGZXIvYXdzEBYaDHh4eHh4eHh4eHh4eCLLAe'",
        "aws_secret_access_key=wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY",
        "{'aws_access_key_id': 'not-an-akia-shaped-value'}",
    )
    for secret_line in cases:
        result = redact_string(secret_line)
        assert "REDACTED" in result, f"AWS redaction missed: {secret_line!r}"
        assert "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY" not in result
        assert "IQoJb3JpZ2luX2VjEaCXVzLWVhc3QtMSJHMEUCIQ" not in result

    safe = "'aws_region_name': 'us-east-1'"
    assert redact_string(safe) == safe


def test_bedrock_batch_s3_credential_redaction_in_deployment_dump():
    """The router logs each deployment's litellm_params at DEBUG. A Bedrock batch
    deployment carries s3_secret_access_key there, which the aws_* key-name rule
    did not cover, so the S3 secret was printed verbatim (LIT-8290)."""
    cases = (
        "{'s3_secret_access_key': 'wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY'}",
        "s3_secret_access_key=wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY",
        "{'s3_access_key_id': 'not-an-akia-shaped-value'}",
    )
    for secret_line in cases:
        result = redact_string(secret_line)
        assert "REDACTED" in result, f"S3 credential redaction missed: {secret_line!r}"
        assert "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY" not in result
        assert "not-an-akia-shaped-value" not in result

    safe = "'s3_bucket_name': 'my-batch-bucket'"
    assert redact_string(safe) == safe


@pytest.mark.parametrize(
    "extra",
    (
        {"api_base": {f"https://host/v1?key={SECRET}"}},
        {"blob": {"authorization": f"Bearer {SECRET}"}},
        {"blob": [f"Bearer {SECRET}"]},
        {"blob": ({"nested": {"deep": SECRET}},)},
        {"master_key": "opaque-value-with-no-pattern"},
    ),
    ids=("set", "dict", "list", "nested", "key_name"),
)
def test_json_formatter_redacts_non_string_extra_values(extra):
    """Container extras and key-named str extras must come out scrubbed, whichever of the
    filter and the formatter does the work."""
    buf = StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(_secret_filter)

    logger = logging.getLogger("test_json_extra_redaction")
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        logger.warning("request sent", extra=extra)
    finally:
        logger.handlers = []

    output = buf.getvalue()
    assert output.strip(), "no record captured"
    assert SECRET not in output, f"non-string extra leaked a secret: {output}"
    assert "REDACTED" in output


@pytest.mark.parametrize(
    "text,leaked",
    (
        ("config file /etc/litellm/secrets/db.yaml", "/etc/litellm/secrets/db.yaml"),
        ("home dir /Users/admin/.litellm/master_key.txt", "/Users/admin/.litellm/master_key.txt"),
        ("cache at /var/cache/litellm/tokens.db", "/var/cache/litellm/tokens.db"),
        ("path C:\\Users\\admin\\secrets.env", "C:\\Users\\admin\\secrets.env"),
        ("connecting to host 10.20.30.40", "10.20.30.40"),
        ("connecting to host 192.168.1.5", "192.168.1.5"),
        ("connecting to host 172.16.0.9", "172.16.0.9"),
        ("connecting to host 127.0.0.1", "127.0.0.1"),
        ("connecting to db-primary.internal", "db-primary.internal"),
        ("connecting to redis.corp", "redis.corp"),
    ),
)
def test_redact_internal_details_catches_paths_and_hostnames(text, leaked):
    result = redact_internal_details(text)
    assert leaked not in result, f"{leaked!r} was not redacted"
    assert "REDACTED" in result


def test_redact_internal_details_leaves_public_hostnames_and_routes_alone():
    """litellm's own error messages rely on routes like /v1/models staying legible."""
    safe_strings = (
        "call https://api.openai.com/v1/chat/completions",
        "/chat/completions: Invalid model name passed in model=gpt-9",
        "Call `/v1/models` to view available models for your key",
        "reducto:// file IDs are not accepted through the proxy OCR API",
    )
    for text in safe_strings:
        assert redact_internal_details(text) == text


def test_redact_internal_details_layers_on_top_of_credential_redaction():
    text = "postgresql://litellm_internal:S3cr3tPGPass@10.20.30.40:5432/litellm_prod"
    result = redact_internal_details(text)
    assert "S3cr3tPGPass" not in result
    assert "10.20.30.40" not in result


def test_redact_internal_details_drops_embedded_traceback():
    """Regression for LIT-6747: the traceback exception_type() embeds for SDK callers
    must never reach an HTTP client."""
    try:
        raise RuntimeError("socket hung up")
    except RuntimeError:
        raw_tb = traceback.format_exc()
    message = f"litellm.APIConnectionError: MinimaxException - socket hung up\n{raw_tb}"

    result = redact_internal_details(message)

    assert result == "litellm.APIConnectionError: MinimaxException - socket hung up"
    assert "Traceback (most recent call last)" not in result
    assert __file__.split("/")[-1] not in result


def test_redact_internal_details_from_client_message_respects_disable_flag():
    with patch("litellm._logging._ENABLE_SECRET_REDACTION", False):  # test-quality-ok: the opt-out flag is the SUT
        text = "config file /etc/litellm/secrets/db.yaml"
        assert redact_internal_details_from_client_message(text) == text
