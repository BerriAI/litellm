import json
import logging
import logging.config
import sys
import time
import traceback
from collections.abc import Callable
from io import StringIO
from typing import Final
from unittest.mock import patch
from urllib.parse import quote

import pytest

from litellm._logging import (
    JsonFormatter,
    client_message_status_text,
    redact_aws_sigv4_echoes,
    redact_aws_sigv4_echoes_in_body,
    redact_aws_sigv4_echoes_in_fields,
    redact_string,
    _secret_filter,
    redact_internal_details_from_client_message,
    verbose_logger,
    verbose_proxy_logger,
    verbose_router_logger,
)
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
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


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_URL_ENCODED_SESSION_TOKEN: Final = quote(_AWS_SESSION_TOKEN, safe="")
_SESSION_ACCESS_KEY_ID: Final = "".join(("ASIA", "EXAMPLEKEYID1234"))
_PAYLOAD_HASH: Final = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_REQUEST_HASH: Final = "7a69286f0a2c6c1a92b5b4ae4b1b5e6e8d3bd1b2f45c5f0e7c1e3e1d3f0b2a99"


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
@pytest.mark.parametrize(
    "echoed, expected",
    (
        (
            f"host:bedrock-runtime.us-west-2.amazonaws.com\\nx-amz-security-token:{_AWS_SESSION_TOKEN}\\n\\n"
            "content-type;host;x-amz-date;x-amz-security-token\\n",
            "host:bedrock-runtime.us-west-2.amazonaws.com\\nx-amz-security-token:REDACTED\\n\\n"
            "content-type;host;x-amz-date;x-amz-security-token\\n",
        ),
        (
            f"<CanonicalRequest>PUT\nhost:s3.us-west-2.amazonaws.com\nx-amz-security-token:{_AWS_SESSION_TOKEN}\n\n"
            "host;x-amz-security-token\nUNSIGNED-PAYLOAD</CanonicalRequest>",
            "REDACTED",
        ),
        (
            f"GET /bucket/key?X-Amz-Security-Token={_URL_ENCODED_SESSION_TOKEN}&X-Amz-Date=20261221T000000Z",
            "GET /bucket/key?X-Amz-Security-Token=REDACTED&X-Amz-Date=20261221T000000Z",
        ),
        (
            f"{{'X-Amz-Security-Token': '{_AWS_SESSION_TOKEN}', 'Host': 's3.us-west-2.amazonaws.com'}}",
            "{'X-Amz-Security-Token': 'REDACTED', 'Host': 's3.us-west-2.amazonaws.com'}",
        ),
        (
            f"-H 'X-Amz-Security-Token: {_AWS_SESSION_TOKEN}' -H 'Host: s3.us-west-2.amazonaws.com'",
            "-H 'X-Amz-Security-Token: REDACTED' -H 'Host: s3.us-west-2.amazonaws.com'",
        ),
        (
            f'{{"x-amz-security-token":"{_AWS_SESSION_TOKEN}","host":"s3.us-west-2.amazonaws.com"}}',
            '{"x-amz-security-token":"REDACTED","host":"s3.us-west-2.amazonaws.com"}',
        ),
        (
            f"<Code>ExpiredToken</Code><Token-0>{_AWS_SESSION_TOKEN}</Token-0><RequestId>R1</RequestId>",
            "<Code>ExpiredToken</Code>REDACTED<RequestId>R1</RequestId>",
        ),
        (
            "<CanonicalRequestBytes>50 55 54 0a 78 2d 61 6d 7a</CanonicalRequestBytes><RequestId>R1</RequestId>",
            "REDACTED<RequestId>R1</RequestId>",
        ),
        (
            "should have been\\n'POST\\n/model/m/converse\\n\\nhost:bedrock-runtime.us-west-2.amazonaws.com\\n"
            f"x-amz-security-token:{_AWS_SESSION_TOKEN}\\n\\nhost;x-amz-security-token\\n{_PAYLOAD_HASH}'\\n\\n"
            "The String-to-Sign should have been\\n'AWS4-HMAC-SHA256\\n20261222T072030Z\\n"
            f"20261222/us-west-2/bedrock/aws4_request\\n{_REQUEST_HASH}'\\n",
            "should have been\\nREDACTED\\n\\nThe String-to-Sign should have been\\nREDACTED\\n",
        ),
        (
            "should have been\n'POST\n/model/m/converse\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\n"
            f"x-amz-security-token:{_AWS_SESSION_TOKEN}\n\nhost;x-amz-security-token\n{_PAYLOAD_HASH}'\n\n"
            "The String-to-Sign should have been\n'AWS4-HMAC-SHA256\n20261222T072030Z\n"
            f"20261222/us-west-2/bedrock/aws4_request\n{_REQUEST_HASH}'\n",
            "should have been\nREDACTED\n\nThe String-to-Sign should have been\nREDACTED\n",
        ),
        (
            "BedrockException - {\\\"message\\\":\\\"should have been\\\\n'GET\\\\n/model/m\\\\n\\\\n"
            f"x-amz-security-token:{_AWS_SESSION_TOKEN}\\\\n\\\\nx-amz-security-token\\\\n{_PAYLOAD_HASH}'\\\\n\\\"}}",
            "BedrockException - {\\\"message\\\":\\\"should have been\\\\nREDACTED\\\\n\\\"}",
        ),
        (
            f"<AWSAccessKeyId>{_SESSION_ACCESS_KEY_ID}</AWSAccessKeyId><StringToSign>AWS4-HMAC-SHA256\n20261222T072030Z"
            "</StringToSign><SignatureProvided>9f2c41d0</SignatureProvided><StringToSignBytes>41 57 53 34"
            "</StringToSignBytes><RequestId>R1</RequestId>",
            "<AWSAccessKeyId>REDACTED</AWSAccessKeyId>REDACTEDREDACTEDREDACTED<RequestId>R1</RequestId>",
        ),
        (
            str(
                b"{\"message\":\"should have been\\n'POST\\n/m\\n\\nhost:h\\n"
                + f"x-amz-security-token:{_AWS_SESSION_TOKEN}\\n\\nhost;x-amz-security-token\\n".encode()
                + f"{_PAYLOAD_HASH}'\\n\"}}".encode()
            ),
            "b'{\"message\":\"should have been\\\\n\\REDACTED\\\\n\"}'",
        ),
    ),
    ids=(
        "bedrock_canonical_string",
        "s3_canonical_request",
        "presigned_url",
        "header_dict",
        "header_line",
        "compact_json",
        "s3_token",
        "s3_hex_dump",
        "json_service_quoted_blocks",
        "json_service_decoded_blocks",
        "json_service_message_inside_a_json_error",
        "s3_signature_elements",
        "json_service_body_as_a_bytes_repr",
    ),
)
def test_what_a_sigv4_error_echoes_about_the_signing_credential_is_redacted(
    monkeypatch: pytest.MonkeyPatch, native: bool, echoed: str, expected: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact_string(echoed) == expected


def _redacted_as_a_body(text: str) -> str:
    return redact_aws_sigv4_echoes_in_body(text.encode()).decode()


_SIGV4_ECHO_REDACTORS: Final = (
    pytest.param(redact_string, False, id="redact_string-python"),
    pytest.param(redact_string, True, id="redact_string-rust"),
    pytest.param(redact_internal_details_from_client_message, False, id="client_message-python"),
    pytest.param(redact_internal_details_from_client_message, True, id="client_message-rust"),
    pytest.param(redact_aws_sigv4_echoes, False, id="aws_error_paths"),
    pytest.param(_redacted_as_a_body, False, id="aws_error_bodies"),
)
_SIGV4_SCAN_REDACTORS: Final = (*_SIGV4_ECHO_REDACTORS[:2], *_SIGV4_ECHO_REDACTORS[4:])


@pytest.mark.parametrize(("redact", "native"), _SIGV4_ECHO_REDACTORS)
@pytest.mark.parametrize(
    "message",
    (
        "Invalid value for 'input': 'POST\n/v1/users is the route'.",
        "Invalid value for 'input': 'GET\\n/health\\nhost;x-amz-date\\nnot-a-payload-hash'.",
        f"Invalid value for 'input': 'PUT\n/b/k\nhost\n{_PAYLOAD_HASH} trailing words'.",
        "Invalid value for 'scheme': 'AWS4-HMAC-SHA256\nis not accepted here'.",
        "Invalid value for 'input': 'GET\n/v1/users\n\nhost:example.com is wrong'. Please fix the request and retry.",
        "Invalid value for 'input': 'GET\\n/v1/users\\n\\nhost:example.com is wrong'. "
        "Please fix the request and retry.",
        "/chat/completions: Invalid model name passed in model='GET\n/x\n\nhost:qa. "
        "Call `/v1/models` to view available models for your key.",
    ),
    ids=(
        "quoted_route",
        "escaped_route_without_a_payload_hash",
        "payload_hash_not_closing_the_quote",
        "quoted_scheme_name",
        "quoted_text_opening_like_a_canonical_request",
        "escaped_text_opening_like_a_canonical_request",
        "model_name_opening_like_a_canonical_request",
    ),
)
def test_quoted_text_that_only_looks_like_a_sigv4_echo_is_kept(
    monkeypatch: pytest.MonkeyPatch, redact: Callable[[str], str], native: bool, message: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact(message) == message


@pytest.mark.parametrize(("redact", "native"), _SIGV4_ECHO_REDACTORS)
@pytest.mark.parametrize(
    "echoed, expected",
    (
        (
            "should have been\\n'POST\\n/model/m/converse\\n\\nhost:bedrock-runtime.us-west-2.amazonaws.com\\n"
            "x-amz-date:20261222T072030Z\\nx-amz-security-token:Fwo",
            "should have been\\nREDACTED",
        ),
        (
            "The String-to-Sign should have been\n'AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/us-west-2/bedr",
            "The String-to-Sign should have been\nREDACTED",
        ),
        (
            "should have been\n'PUT\n/b/k\n\nhost:s3.us-west-2.amazonaws.com\nx-amz-meta-note:it's mine\n"
            f"x-amz-security-token:{_AWS_SESSION_TOKEN}\n\nhost;x-amz-meta-note;x-amz-security-token\n"
            "UNSIGNED-PAYLOAD'\n\nThe String-to-Sign should have been next",
            "should have been\nREDACTED\n\nThe String-to-Sign should have been next",
        ),
        (
            "should have been\\n'POST\\n/model/m/converse\\n\\nhost:bedrock-runtime.us-west-2.amazonaws.com\\n"
            "x-amz-meta-note:here'\\nx-amz-security-token:Fwo",
            "should have been\\nREDACTED",
        ),
        (
            "should have been\n'POST\n/model/m/converse\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\n\nhost\n"
            f"{_PAYLOAD_HASH}'. Check the signing key.\n'AWS4-HMAC-SHA256\n20261222T072030Z\n"
            f"20261222/us-west-2/bedrock/aws4_request\n{_REQUEST_HASH}'\"}}",
            "should have been\nREDACTED. Check the signing key.\nREDACTED\"}",
        ),
        (
            "should have been\n'POST\n/m\n\nhost:h\nmy_header:x\n\nhost;my_header\nUNSIGNED-PAYLOAD'\nafter",
            "should have been\nREDACTED\nafter",
        ),
        (
            "should have been\\n'POST\\n/m\\n\\na-path:C:\\\\new\\nhost:h\\n\\na-path;host\\nUNSIGNED-PAYLOAD'\\nafter",
            "should have been\\nREDACTED\\nafter",
        ),
        (
            "should have been\n'POST\n/model/m/converse\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\n"
            "x-amz-date:20261222T072030Z\nx-amz-security-token:Fwo",
            "should have been\nREDACTED",
        ),
        (
            "should have been\\\\n'POST\\\\n/model/m/converse\\\\n\\\\nhost:bedrock-runtime.us-west-2.amazonaws.com"
            "\\\\nx-amz-date:20261222T072030Z\\\\nx-amz-security-token:Fwo",
            "should have been\\\\nREDACTED",
        ),
    ),
    ids=(
        "canonical_request_cut_short",
        "string_to_sign_cut_short",
        "canonical_request_with_a_quote_in_a_header",
        "canonical_request_cut_short_after_a_value_ending_in_a_quote",
        "blocks_closed_without_a_line_break",
        "canonical_request_with_an_underscore_in_a_header_name",
        "canonical_request_with_an_escaped_backslash_before_an_n_in_a_header_value",
        "canonical_request_cut_short_after_an_x_amz_line",
        "twice_escaped_canonical_request_cut_short_after_an_x_amz_line",
    ),
)
def test_a_sigv4_block_is_redacted_up_to_the_quote_that_closes_it_or_the_end_of_a_cut_short_error(
    monkeypatch: pytest.MonkeyPatch, redact: Callable[[str], str], native: bool, echoed: str, expected: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact(echoed) == expected


@pytest.mark.parametrize(("redact", "native"), _SIGV4_ECHO_REDACTORS)
@pytest.mark.parametrize("line_break", ("\n", "\\n", "\\\\n"), ids=("raw", "escaped", "twice_escaped"))
@pytest.mark.parametrize(
    "headers, signed_headers",
    (
        ("x-amz-date:20261222T072030Z\nx-amz-meta-note:here'\n", "host;x-amz-date;x-amz-meta-note"),
        (
            f"x-amz-meta-note:it's here\nx-amz-security-token:{_AWS_SESSION_TOKEN}\n",
            "host;x-amz-meta-note;x-amz-security-token",
        ),
        (
            f"x-amz-meta-note:here'\nx-amz-security-token:{_AWS_SESSION_TOKEN}\n",
            "host;x-amz-meta-note;x-amz-security-token",
        ),
    ),
    ids=("last_value_ends_in_a_quote", "quote_inside_a_value", "value_before_the_token_ends_in_a_quote"),
)
def test_a_quote_in_a_signed_header_value_never_closes_the_canonical_request(
    monkeypatch: pytest.MonkeyPatch,
    redact: Callable[[str], str],
    native: bool,
    line_break: str,
    headers: str,
    signed_headers: str,
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    echoed: Final = (
        f"should have been\n'POST\n/model/m/converse\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\n{headers}\n"
        f"{signed_headers}\n{_PAYLOAD_HASH}'\n\nThe String-to-Sign should have been\n'AWS4-HMAC-SHA256\n"
        f"20261222T072030Z\n20261222/us-west-2/bedrock/aws4_request\n{_REQUEST_HASH}'\n"
    )
    expected: Final = "should have been\nREDACTED\n\nThe String-to-Sign should have been\nREDACTED\n"

    assert redact(echoed.replace("\n", line_break)) == expected.replace("\n", line_break)


@pytest.mark.timeout(10)
@pytest.mark.parametrize(("redact", "native"), _SIGV4_SCAN_REDACTORS)
@pytest.mark.parametrize(
    "unclosed, expected",
    (
        ("'POST\n/" + "\na" * 200_000, None),
        ("'GET\\n/" + "\\nhost;x-amz-date" * 3_000, None),
        ("'PUT\n/" + f"\nhost\n{_PAYLOAD_HASH[:-1]}" * 5_000, None),
        ("'AWS4-HMAC-SHA256\n20261222T072030Z\n" * 20_000, "REDACTED"),
        ("'GET\n/\n\nhost:" + "'x" * 200_000, None),
        ("'GET\\n/\\n\\nhost:" + "'\\\\\\" * 100_000, None),
        ("'GET\n/\n\nhost:" + "\n" * 50_000, None),
        ("'GET\\n/\\n\\nhost:" + "\\\\n" * 17_000, None),
        ("'GET\n/\n\nhost:\n\n" + "a;" * 25_000, None),
        ("'GET\n/\n\nhost:" + "\n\nhost;x-amz-date" * 3_000, None),
        ("'GET\n/\n\nhost:" + f"\n\nhost\n{_PAYLOAD_HASH[:-1]}'" * 10_000, None),
        ("'GET\n/\n\nhost:\n\nhost\nSTREAMING-" + "A" * 50_000, None),
        ("'GET\n/v1\n\nhost:example.com " * 10_000, None),
        ("'GET\\n/v1\\n\\nhost:example.com " * 10_000, None),
        ("'GET\\\\n/v1\\\\n\\\\nhost:example.com " * 10_000, None),
        ("'GET\n/v1\n\nhost:a\nx-a:b\n" * 10_000, None),
        ("'GET\n/\n\n" + "host:a\n" * 100_000, None),
        ("'GET\\n/\\n\\nhost:" + "\\" * 200_000, None),
        ("'GET\\\\n/\\\\n\\\\nhost:" + "\\" * 200_000, None),
        ("'GET\n/\n\n" + "x-amz-date:a\n" * 50_000, "REDACTED"),
        (
            "'AWS4-HMAC-SHA256\n20261222T072030Z\n"
            + f"20261222/us-west-2/bedrock/aws4_request\n{_REQUEST_HASH[:-1]}'" * 10_000,
            "REDACTED",
        ),
        ("'AWS4-HMAC-SHA256\n20261222T072030Z\n20261222/" + "a" * 1_000_000, "REDACTED"),
    ),
    ids=(
        "newlines",
        "signed_header_lines",
        "short_payload_hashes",
        "string_to_sign_starts",
        "quotes_inside_a_block",
        "escaped_quotes_inside_a_block",
        "line_breaks_inside_a_block",
        "twice_escaped_line_breaks_inside_a_block",
        "one_long_signed_headers_list",
        "signed_headers_lists_without_a_payload_hash",
        "payload_hashes_one_digit_short",
        "one_long_streaming_payload_value",
        "openers_without_aws_evidence",
        "escaped_openers_without_aws_evidence",
        "twice_escaped_openers_without_aws_evidence",
        "openers_with_header_lines",
        "header_lines",
        "escaped_backslashes",
        "twice_escaped_backslashes",
        "x_amz_header_lines",
        "request_hashes_one_digit_short",
        "one_long_credential_scope",
    ),
)
def test_a_long_unclosed_sigv4_lookalike_is_scanned_in_linear_time(
    monkeypatch: pytest.MonkeyPatch, redact: Callable[[str], str], native: bool, unclosed: str, expected: str | None
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact(unclosed) == (unclosed if expected is None else expected)


def test_a_client_message_status_is_read_from_the_text_the_client_is_shown() -> None:
    shown: Final = "unexpected failure"
    message: Final = f'{shown}\nTraceback (most recent call last):\n  File "router.py", line 1\nValueError: boom'

    assert client_message_status_text(message) == shown
    with patch("litellm._logging._ENABLE_SECRET_REDACTION", False):  # test-quality-ok: the opt-out flag is the SUT
        assert client_message_status_text(message) == message


def test_disabling_redaction_leaves_an_aws_error_as_aws_sent_it() -> None:
    echoed: Final = f"<Code>InvalidToken</Code><Token-0>{_AWS_SESSION_TOKEN}</Token-0>"
    fields: Final = {"error": {"message": echoed, "details": [echoed, 403]}}

    with patch("litellm._logging._ENABLE_SECRET_REDACTION", False):  # test-quality-ok: the opt-out flag is the SUT
        assert redact_aws_sigv4_echoes(echoed) == echoed
        assert redact_aws_sigv4_echoes_in_body(echoed.encode()) == echoed.encode()
        assert redact_aws_sigv4_echoes_in_fields(fields) == fields
    assert redact_aws_sigv4_echoes(echoed) == "<Code>InvalidToken</Code>REDACTED"
    assert redact_aws_sigv4_echoes_in_body(echoed.encode()) == b"<Code>InvalidToken</Code>REDACTED"
    assert redact_aws_sigv4_echoes_in_fields(fields) == {
        "error": {"message": "<Code>InvalidToken</Code>REDACTED", "details": ["<Code>InvalidToken</Code>REDACTED", 403]}
    }


def test_aws_error_fields_nested_past_the_recursion_limit_are_dropped_whole() -> None:
    levels: Final = DEFAULT_MAX_RECURSE_DEPTH + 2
    nested: Final = json.loads('{"inner": ' * levels + '"kept"' + "}" * levels)

    redacted: Final = redact_aws_sigv4_echoes_in_fields({"shallow": {"inner": "kept"}, "deep": nested})

    assert redacted["shallow"] == {"inner": "kept"}
    assert "kept" not in json.dumps(redacted["deep"])


_ACCESS_KEY_ID: Final = "".join(("AKIA", "IOSFODNN7EXAMPLE"))
_KEY_ID_SHAPED_NAME: Final = "".join(("ASIA", "PACIFICSALES1234"))
_LOG_REDACTORS: Final = _SIGV4_ECHO_REDACTORS[:4]
_AWS_ERROR_REDACTORS: Final = _SIGV4_ECHO_REDACTORS[4:]


@pytest.mark.parametrize(("redact", "native"), _AWS_ERROR_REDACTORS)
@pytest.mark.parametrize(
    "message",
    (
        f"Invalid model name passed in model={_ACCESS_KEY_ID}",
        f"Key alias '{_KEY_ID_SHAPED_NAME}' cannot call this model",
        f'{{"error": "team {_KEY_ID_SHAPED_NAME} is over its budget"}}',
        f"Credential\\n{_ACCESS_KEY_ID}\\n20261222",
        f"\\u003e{_ACCESS_KEY_ID}\\u003c",
        "model=asiapacificsalesassistant",
        "End user AsiaPacificCustomer12345",
        "team_alias=eastasiaproductiondeployment",
        "Key alias 'akiainternalanalyticsbot'",
        _ACCESS_KEY_ID.lower(),
        f"x{_ACCESS_KEY_ID}",
        f"1{_ACCESS_KEY_ID}",
        f"{_ACCESS_KEY_ID}x",
        f"{_ACCESS_KEY_ID}1",
    ),
    ids=(
        "model_name",
        "key_alias",
        "team_id_in_json",
        "after_an_escaped_newline",
        "between_unicode_escapes",
        "model_name_holding_asia",
        "end_user_holding_asia",
        "team_alias_holding_asia",
        "key_alias_holding_akia",
        "lowercase_key_id_shape",
        "after_a_letter",
        "after_a_digit",
        "before_a_letter",
        "before_a_digit",
    ),
)
def test_an_aws_error_keeps_a_key_id_shaped_name_outside_a_signing_echo(
    monkeypatch: pytest.MonkeyPatch, redact: Callable[[str], str], native: bool, message: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact(message) == message


@pytest.mark.parametrize(("redact", "native"), _LOG_REDACTORS)
@pytest.mark.parametrize(
    "logged, expected",
    (
        (f"Invalid model name passed in model={_ACCESS_KEY_ID}", "Invalid model name passed in model=REDACTED"),
        (f"Credential\\n{_ACCESS_KEY_ID}\\n20261222", "Credential\\nREDACTED\\n20261222"),
        (f"\\u003e{_ACCESS_KEY_ID}\\u003c", "\\u003eREDACTED\\u003c"),
        (
            f"X-Amz-Credential%3D{_ACCESS_KEY_ID}%2F20261222%2Fus-west-2%2Fs3%2Faws4_request",
            "X-Amz-Credential%3DREDACTED%2F20261222%2Fus-west-2%2Fs3%2Faws4_request",
        ),
        (f"%22{_ACCESS_KEY_ID}%22", "%22REDACTED%22"),
        (f"x{_ACCESS_KEY_ID}", "xREDACTED"),
        (f"1{_ACCESS_KEY_ID}", "1REDACTED"),
    ),
    ids=(
        "anywhere",
        "after_an_escaped_newline",
        "between_unicode_escapes",
        "url_encoded_credential",
        "url_encoded_quotes",
        "after_a_letter",
        "after_a_digit",
    ),
)
def test_a_log_line_still_drops_any_access_key_id(
    monkeypatch: pytest.MonkeyPatch, redact: Callable[[str], str], native: bool, logged: str, expected: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact(logged) == expected


@pytest.mark.parametrize(("redact", "native"), _SIGV4_ECHO_REDACTORS)
@pytest.mark.parametrize(
    "echoed, expected",
    (
        (
            f"Credential={_ACCESS_KEY_ID}/20261222/us-west-2/bedrock/aws4_request, SignedHeaders=host",
            "Credential=REDACTED/20261222/us-west-2/bedrock/aws4_request, SignedHeaders=host",
        ),
        (
            f"<AWSAccessKeyId>{_ACCESS_KEY_ID}</AWSAccessKeyId><RequestId>R1</RequestId>",
            "<AWSAccessKeyId>REDACTED</AWSAccessKeyId><RequestId>R1</RequestId>",
        ),
        (
            '{"error":"<?xml version=\\"1.0\\" encoding=\\"UTF-8\\"?>\\n<Error><Code>SignatureDoesNotMatch</Code>'
            f"<Message>Check your key and signing method.</Message><AWSAccessKeyId>{_KEY_ID_SHAPED_NAME}"
            '</AWSAccessKeyId><RequestId>R1</RequestId></Error>"}',
            '{"error":"<?xml version=\\"1.0\\" encoding=\\"UTF-8\\"?>\\n<Error><Code>SignatureDoesNotMatch</Code>'
            "<Message>Check your key and signing method.</Message><AWSAccessKeyId>REDACTED"
            '</AWSAccessKeyId><RequestId>R1</RequestId></Error>"}',
        ),
        (
            f'{{\\"AWSAccessKeyId\\":\\"{_ACCESS_KEY_ID}\\"}}',
            '{\\"AWSAccessKeyId\\":\\"REDACTED\\"}',
        ),
        (f'{{"AWSAccessKeyId": "{_ACCESS_KEY_ID}"}}', '{"AWSAccessKeyId": "REDACTED"}'),
        (f"{{'AWSAccessKeyId': '{_ACCESS_KEY_ID}'}}", "{'AWSAccessKeyId': 'REDACTED'}"),
    ),
    ids=("credential_scope", "s3_xml", "s3_xml_in_a_json_error", "escaped_json_field", "json_field", "dict_repr"),
)
def test_an_echoed_access_key_id_is_redacted(
    monkeypatch: pytest.MonkeyPatch, redact: Callable[[str], str], native: bool, echoed: str, expected: str
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")

    assert redact(echoed) == expected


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


_LARGE_CLEAN_PAYLOAD: Final = json.dumps(
    {"choices": [{"message": {"content": "ok" * 32768, "role": "assistant"}}], "usage": {"total_tokens": 3}}
)
_LARGE_SOLID_RUN: Final = "x" * 65536


@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_structured_value_verdicts_match_across_backends(monkeypatch: pytest.MonkeyPatch, native: bool) -> None:
    """The rendered-form recheck decides `REDACTED` from the key context alone, so
    its verdict must be identical to a full rendered scan for every input shape."""
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    assert redact_structured_value("body", _LARGE_CLEAN_PAYLOAD) == _LARGE_CLEAN_PAYLOAD
    # key-name patterns fire on long values whose first run clears the value class;
    # a leading `{` is excluded by that class, so a JSON payload stays as-is
    assert redact_structured_value("api_key", _LARGE_SOLID_RUN) == "REDACTED"
    assert redact_structured_value("api_key", _LARGE_CLEAN_PAYLOAD) == _LARGE_CLEAN_PAYLOAD
    assert redact_structured_value("master_key", _LARGE_SOLID_RUN) == "REDACTED"
    assert redact_structured_value("auth_token", _LARGE_SOLID_RUN) == "REDACTED"
    # a value shorter than the 8-char minimum run stays clean under key-shaped keys
    assert redact_structured_value("api_key", "abc") == "abc"
    # a class-excluded character inside the first run keeps the value clean
    assert redact_structured_value("api_key", "a b cdefghij") == "a b cdefghij"
    # an empty value stays clean under a key-shaped key
    assert redact_structured_value("api_key", "") == ""
    # a secret inside the value is caught by the value-only scan
    assert redact_structured_value("body", f"prefix {SECRET} suffix") == "prefix REDACTED suffix"
    # the service-account blob is caught from the value alone and from the key text
    blob = '{"type": "service_account", "project_id": "p"}'
    assert redact_structured_value("dump", blob) == "REDACTED"
    assert redact_structured_value("dump {", blob) == "REDACTED"
    # a PEM block whose head sits in the key and whose tail sits in the value
    # must still be caught even though the value-only scan sees half of it
    pem_head = "-----BEGIN PRIVATE KEY-----"
    assert redact_structured_value(pem_head, "abc -----END RSA PRIVATE KEY----- def") == "REDACTED"


def test_structured_value_does_not_rescan_a_large_clean_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """One JSON log record can carry request payloads of hundreds of KB as extra
    fields; redacting them scans the value once as a value, and the rendered-form
    recheck must not pay a second full scan just to re-read the key context."""
    monkeypatch.setenv("LITELLM_RUST", "0")
    from litellm.litellm_core_utils import secret_redaction as sr

    scanned = 0
    real = sr.python_redact_string

    def counting(value: str) -> str:
        nonlocal scanned
        scanned += len(value)
        return real(value)

    monkeypatch.setattr(sr, "python_redact_string", counting)
    result = sr.python_redact_structured_value("body", _LARGE_CLEAN_PAYLOAD)
    assert result == _LARGE_CLEAN_PAYLOAD
    # the value scan plus a short key-context probe, not a second full scan
    assert scanned < len(_LARGE_CLEAN_PAYLOAD) + len("body") + 64, f"scanned {scanned} chars"
