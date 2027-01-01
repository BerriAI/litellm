"""
Credential/secret redaction utilities.

This module owns the compiled regex and the public `redact_string` helper so
that any part of the codebase (logging, exception mapping, etc.) can scrub
secrets from strings without depending on the logging-configuration module.
"""

import re
import sys
from functools import lru_cache
from typing import Final

from litellm.constants import MINIMUM_CUSTOM_KEY_LENGTH
from litellm.rust_bridge import _rust, diagnostics

REDACTED: Final = "REDACTED"
_MINIMUM_TOKEN_LENGTH: Final = min(MINIMUM_CUSTOM_KEY_LENGTH, len("xoxb-") + 10)

_PEM_PRIVATE_KEY_BLOCK: Final = r"-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----"

_SIGV4_LINE_BREAK: Final = r"(?:\n|\\{1,2}n)"
_SIGV4_CREDENTIAL_SCOPE: Final = r"[0-9]{8}/[a-z0-9-]+/[a-z0-9-]+/aws4_request"
_SIGV4_HEADER_NAME: Final = r"[a-z0-9!#$%&'*+.^_`|~-]+"
_SIGV4_PAYLOAD_HASH: Final = r"(?:[0-9a-f]{64}|UNSIGNED-PAYLOAD|STREAMING-[A-Z0-9-]+)"
_SIGNING_ACCESS_KEY_ID: Final = r"(?-i:(?:AKIA|ASIA)[0-9A-Z]{16})(?![A-Za-z0-9])"


def _quoted_canonical_request(line_break: str, header_value_character: str) -> str:
    header_line: Final = f"{_SIGV4_HEADER_NAME}:{header_value_character}*"
    return (
        rf"'(?:GET|HEAD|POST|PUT|PATCH|DELETE){line_break}/[^\s'\\]*{line_break}[^\s'\\]*{line_break}"
        rf"(?:{header_line}(?:{line_break}{header_line})*{line_break}{line_break}"
        rf"{_SIGV4_HEADER_NAME}(?:;{_SIGV4_HEADER_NAME})*{line_break}{_SIGV4_PAYLOAD_HASH}\\{{0,2}}'"
        rf"|(?:{header_line}{line_break})*?x-amz-[\s\S]*\Z)"
    )


# What a SigV4 error echoes back about the credential that signed the call: the session token as the value of the
# signed header or presigned query param (its name stays, as a canonical header line, a query param, a header line,
# or a quoted dict or JSON key), the quoted canonical request and string to sign in a JSON service's message, and
# S3's token, canonical request, string to sign and signature elements, hex dumps included. A quoted block ends at
# the quote AWS closes it with right after its last two lines (the signed headers and the payload hash, or the
# credential scope and the request hash), so a quote inside a header value never ends it. Cut short before that
# quote, a string to sign runs to the end of the text, and so does a canonical request once it reaches an x-amz-
# header line, which every SigV4 request signs ahead of the session token. A canonical request is read line by line
# in the escaping its first line break shows (none, once or twice), so quoted text that only starts like one is kept
_AWS_SIGV4_ECHOES: Final = (
    r"(?:(?<=x-amz-security-token[:=])|(?<=x-amz-security-token: )|(?<=x-amz-security-token['\"][:=]['\"])"
    r"|(?<=x-amz-security-token['\"][:=] ['\"]))[A-Za-z0-9+/=%]+",
    _quoted_canonical_request(r"\n", r"[^\n]"),
    _quoted_canonical_request(r"\\n", r"(?:[^\\\n]|\\[^n\n])"),
    _quoted_canonical_request(r"\\\\n", r"(?:[^\\\n]|\\[^\\\n]|\\\\(?:[^\\\nn]|\\[^\\\n]|\\\\))"),
    rf"'AWS4-HMAC-SHA256{_SIGV4_LINE_BREAK}[0-9]{{8}}T[0-9]{{6}}Z{_SIGV4_LINE_BREAK}"
    rf"(?:{_SIGV4_CREDENTIAL_SCOPE}{_SIGV4_LINE_BREAK}[0-9a-f]{{64}}\\{{0,2}}'|[\s\S]*\Z)",
    r"<Token-\d+>[^<]*</Token-\d+>",
    r"<CanonicalRequest(?:Bytes)?>[^<]*</CanonicalRequest(?:Bytes)?>",
    r"<StringToSign(?:Bytes)?>[^<]*</StringToSign(?:Bytes)?>",
    r"<SignatureProvided>[^<]*</SignatureProvided>",
)
# An access key id is an echo only in a credential scope or S3's AWSAccessKeyId element or field. Elsewhere in an
# error a key-id-shaped value is a name the caller chose, such as a model or key alias, and stays
_AWS_SIGNING_ACCESS_KEY_IDS: Final = (
    rf"(?<=Credential=){_SIGNING_ACCESS_KEY_ID}(?=/{_SIGV4_CREDENTIAL_SCOPE})",
    r"(?:(?<=<AWSAccessKeyId>)|(?<=AWSAccessKeyId['\"]:['\"])|(?<=AWSAccessKeyId['\"]: ['\"])"
    rf"|(?<=AWSAccessKeyId\\\":\\\")|(?<=AWSAccessKeyId\\\": \\\")){_SIGNING_ACCESS_KEY_ID}",
)
_AWS_SIGV4_ECHO_RE: Final = re.compile("|".join((*_AWS_SIGNING_ACCESS_KEY_IDS, *_AWS_SIGV4_ECHOES)), re.IGNORECASE)
_AWS_SIGV4_ECHO_BYTES_RE: Final = re.compile(_AWS_SIGV4_ECHO_RE.pattern.encode(), re.IGNORECASE)


def redact_aws_sigv4_echoes(value: str) -> str:
    return _AWS_SIGV4_ECHO_RE.sub(REDACTED, value)


def redact_aws_sigv4_echoes_in_body(body: bytes) -> bytes:
    return _AWS_SIGV4_ECHO_BYTES_RE.sub(REDACTED.encode(), body)


def _build_secret_patterns(include_aws_sigv4_echoes: bool = True) -> "re.Pattern[str]":
    patterns: Final[list[str]] = [
        # PEM private key / certificate blocks
        _PEM_PRIVATE_KEY_BLOCK,
        # GCP OAuth2 access tokens (ya29.*)
        r"\bya29\.[A-Za-z0-9_.~+/-]+",
        # Credential %s formatting (space separator, no key= prefix)
        r"(?:client_secret|azure_password|azure_username)\s+[^\s,'\"})\]{}>]+",
        # AWS access key IDs
        r"(?:AKIA|ASIA)[0-9A-Z]{16}",
        *(_AWS_SIGV4_ECHOES if include_aws_sigv4_echoes else ()),
        # Bearer tokens (OAuth, JWT, etc.)
        r"Bearer\s+[A-Za-z0-9\-._~+/]{10,}=*",
        # Basic auth headers
        r"Basic\s+[A-Za-z0-9+/]{10,}={0,2}",
        # OpenAI / Anthropic sk- prefixed keys
        rf"sk-[A-Za-z0-9\-_]{{{MINIMUM_CUSTOM_KEY_LENGTH - len('sk-')},}}",
        # Credentials passed as URL query params. Terminated by "&" like the key=
        # and sig= patterns below, so the rest of the request line survives in an
        # access log. Must precede the generic patterns to win at the same position.
        r"(?<=[?&])(?:api[_-]?key|\w*(?:token|password|passwd|client_secret|secret_key|_secret))"
        r"=[^\s&'\"]+",
        # Generic api_key / api-key / apikey (handles 'key': 'value' dict repr)
        r"(?:api[_-]?key)['\"]?\s*[:=]\s*['\"]?[^\s,'\"})\]{}>]{8,}",
        # x-api-key / api-key header values (handles 'key': 'value' dict repr)
        r"(?:x-api-key|api-key)['\"]?\s*[:=]\s*['\"]?[^\s,'\"})\]{}>]+",
        # Anthropic internal header keys
        r"x-ak-[A-Za-z0-9\-_]{20,}",
        # Google API keys (bare key value)
        r"AIza[0-9A-Za-z\-_]{35}",
        # URL query-param key=VALUE (e.g. ?key=AIza... or &key=...) — catches the
        # full "key=<secret>" fragment so the value is redacted regardless of format.
        r"(?<=[?&])key=[^\s&'\"]{8,}",
        # Password / secret params (handles key=value and 'key': 'value')
        # Word boundary prevents O(n^2) backtracking on long word-char runs.
        r"(?:^|(?<=\W))\w*(?:password|passwd|client_secret|secret_key|_secret)"
        r"['\"]?\s*[:=]\s*['\"]?[^\s,'\"})\]{}>]+",
        # Database connection string credentials (scheme://user:pass@host).
        # The user half stops at the ":" separator and both halves are length-capped,
        # so a long attacker-supplied URL cannot backtrack quadratically.
        r"(?<=://)[^\s'\":]{0,4096}:[^\s'\"]{1,4096}(?=@)",
        # Databricks personal access tokens
        r"dapi[0-9a-f]{32}",
        # Module-level provider keys logged as litellm.<provider>_key=<value>
        r"litellm\.[A-Za-z0-9_]*_key['\"]?\s*[:=]\s*['\"]?[^\s,'\"})\]{}>]+",
        # ── Key-name-based redaction ──
        # Catches secrets inside dicts/config dumps by matching on the KEY name
        # regardless of what the value looks like.
        # e.g. 'master_key': 'any-value-here', "database_url": "postgres://..."
        # private_key with PEM-aware value capture
        r"""private_key['\"]?\s*[:=]\s*['\"]?(?:-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----|[^\s,'\"})\]{}>]+)""",
        r"(?:master_key|xai_key|database_url|db_url|connection_string|"
        r"aws_secret_access_key|aws_session_token|aws_access_key_id|s3_secret_access_key|s3_access_key_id|"
        r"signing_key|encryption_key|"
        r"auth_token|access_token|refresh_token|authorization_token|"
        r"slack_webhook_url|webhook_url|"
        r"database_connection_string|"
        r"huggingface_token|jwt_secret)"
        r"""['\"]?\s*[:=]\s*['\"]?(?:(?:Bearer|Basic)\s+)?[^\s,'\"})\]{}>]+""",
        # A quoted authorization key (a Responses MCP tool's credential) unless null, a boolean, or already masked
        r"""\bauthorization['\"]\s*[:=]\s*['\"]?"""
        r"""(?!(?:null|None|true|false)(?![^\s,'\"})\]{}>])|(?:(?:Bearer|Basic)\s+)?[^\s,'\"})\]{}>]*\*{3})"""
        r"""(?:(?:Bearer|Basic)\s+)?[^\s,'\"})\]{}>]+""",
        # Raw JWTs (without Bearer prefix)
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*",
        # Azure SAS tokens in URLs. The delimiter is a lookbehind, like the
        # `key=` pattern above, so the `?` or `&` survives and the redacted URL
        # stays well formed (this string is often a request line in a log).
        r"(?<=[?&])sig=[A-Za-z0-9%+/=]+",
        # Full JSON service-account blobs (single-line and multi-line)
        r'\{[^{}]*"type"\s*:\s*"service_account"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',
    ]
    return re.compile("|".join(patterns), re.IGNORECASE)


_SECRET_RE: Final = _build_secret_patterns()
_SECRET_RE_WITHOUT_AWS_SIGV4_ECHOES: Final = _build_secret_patterns(include_aws_sigv4_echoes=False)


def python_redact_string(value: str) -> str:
    return _SECRET_RE.sub(REDACTED, value)


_python_redact_string = python_redact_string


def redact_string(value: str) -> str:
    """Scrub known secret/credential patterns from *value* and return the result."""
    return diagnostics.run(lambda native: native.redact_text(value), lambda: python_redact_string(value))


_TOKEN_SHAPES: Final = (
    r"ya29\.[A-Za-z0-9_.~+/-]{20,}",
    r"(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    rf"sk-[A-Za-z0-9\-_]{{{MINIMUM_CUSTOM_KEY_LENGTH - len('sk-')},}}",
    r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{24,}",
    r"AIza[0-9A-Za-z\-_]{35}",
    r"dapi[0-9a-f]{32}\b",
    r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}",
    r"github_pat_[A-Za-z0-9_]{82}",
    r"glpat-[A-Za-z0-9\-_]{20,}",
    r"lin_api_[A-Za-z0-9]{40}\b",
    r"xox[abposr]-[A-Za-z0-9-]{10,}",
    r"hf_[A-Za-z0-9]{34,}",
    r"npm_[A-Za-z0-9]{36}\b",
    r"pypi-AgEIcHlwaS5vcmc[A-Za-z0-9\-_]{50,}",
    r"SG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])",
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+",
)
# Tokens start at a word boundary or right after a JSON escape like "\n", since tool output is often serialized JSON
_TOKEN_START: Final = r"(?:(?<!\w)|(?<=\\[nrt])|(?<=\\u[0-9A-Fa-f]{4}))"
_TOKEN_PEM_PRIVATE_KEY_BLOCK: Final = (
    r"-----BEGIN(?:[A-Z ]|-(?!----))*?PRIVATE KEY-----"
    r"(?:[^-]|-(?!----))*?-----END(?:[A-Z ]|-(?!----))*?PRIVATE KEY-----"
)
_NON_JWT_TOKEN_RE: Final = re.compile(
    f"{_TOKEN_PEM_PRIVATE_KEY_BLOCK}|{_TOKEN_START}(?:{'|'.join(_TOKEN_SHAPES[:-1])})"
)
_DOTTED_TOKEN: Final = f"{_TOKEN_START}(?:{_TOKEN_SHAPES[0]}|{_TOKEN_SHAPES[-2]})"
# Consume failed JWT headers once, including dotted keys and their boundary so the second pass sees them whole.
_UNMATCHED_JWT: Final = (
    rf"(?P<unmatched_jwt>eyJ(?:(?!-----BEGIN|{_DOTTED_TOKEN})[A-Za-z0-9_-])*"
    rf"(?:{_DOTTED_TOKEN})?[^A-Za-z0-9_-]?)"
)
_TOKEN_RE: Final = re.compile(f"{_NON_JWT_TOKEN_RE.pattern}|{_TOKEN_START}(?:{_TOKEN_SHAPES[-1]}|{_UNMATCHED_JWT})")


def _python_redact_tokens(value: str, replacement: str = REDACTED) -> str:
    def replace(match: re.Match[str]) -> str:
        if match.lastgroup == "unmatched_jwt":
            return _NON_JWT_TOKEN_RE.sub(replacement, match.group())
        return match.expand(replacement)

    return _TOKEN_RE.sub(replace, value)


@lru_cache(maxsize=1)
def _token_redactor() -> _rust.TokenRedactor:
    characters: Final = "".join(map(chr, range(128, sys.maxunicode + 1)))
    word_ranges: Final = tuple((match.start() + 128, match.end() + 127) for match in re.finditer(r"\w+", characters))
    return _rust.TokenRedactor(MINIMUM_CUSTOM_KEY_LENGTH, word_ranges)


def redact_tokens(value: str, replacement: str = REDACTED) -> str:
    """Replace credential-shaped tokens without matching surrounding words or field names."""
    if "\\" in replacement:
        return _python_redact_tokens(value, replacement)
    if len(value) < _MINIMUM_TOKEN_LENGTH:
        return value
    try:
        redacted: Final = _token_redactor().redact(value, replacement)
    except UnicodeEncodeError:
        return _python_redact_tokens(value, replacement)
    return value if redacted is None else redacted


_UNIX_SYSTEM_PATH: Final = r"/(?:etc|var|opt|usr|home|root|private|Users|tmp|mnt|srv)/[^\s'\"\)\]}>,]+"
_WINDOWS_DRIVE_PATH: Final = r"[A-Za-z]:\\[^\s'\"\)\]}>,]+"
_PRIVATE_OR_LOOPBACK_IPV4: Final = (
    r"\b(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|192\.168(?:\.\d{1,3}){2}|127(?:\.\d{1,3}){3})\b"
)
_INTERNAL_SUFFIX_HOSTNAME: Final = r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:internal|local|corp|lan|intra|private)\b"
_INTERNAL_DETAIL_RE: Final = re.compile(
    "|".join((_UNIX_SYSTEM_PATH, _WINDOWS_DRIVE_PATH, _PRIVATE_OR_LOOPBACK_IPV4, _INTERNAL_SUFFIX_HOSTNAME)),
    re.IGNORECASE,
)
_TRACEBACK_MARKER: Final = "Traceback (most recent call last):"


def without_embedded_traceback(value: str) -> str:
    marker_index: Final = value.find(_TRACEBACK_MARKER)
    return value[:marker_index].rstrip() if marker_index != -1 else value


def _python_redact_internal_details(value: str) -> str:
    """Drop an embedded traceback and scrub filesystem paths and internal hostnames,
    on top of redact_string(). For client-facing messages only: server logs keep this detail."""
    return _INTERNAL_DETAIL_RE.sub(REDACTED, python_redact_string(without_embedded_traceback(value)))


def client_message_status_text(value: str) -> str:
    return _INTERNAL_DETAIL_RE.sub(
        REDACTED, _SECRET_RE_WITHOUT_AWS_SIGV4_ECHOES.sub(REDACTED, without_embedded_traceback(value))
    )


def redact_internal_details(value: str) -> str:
    return diagnostics.run(
        lambda native: native.redact_client_message(value), lambda: _python_redact_internal_details(value)
    )


_PROBE_VALUE_CHARS: Final = 8  # the longest {n,} run the key-name patterns ask of a value


def python_redact_structured_value(key: str | None, value: str) -> str:
    """Scrub *value* as it appeared under *key* inside a structured record.

    redact_string() replaces a whole ``key: value`` span with REDACTED, which is
    fine inside free text but destroys the surrounding syntax when the span is a
    JSON member rather than message content. This renders the pair the way a dict
    repr would, so the key-name patterns still fire, but collapses only the value
    so the caller's structure survives.
    """
    scrubbed: Final = python_redact_string(value)
    if scrubbed != value or key is None:
        return scrubbed
    if "{" in key or "-----" in key:
        # The service-account blob (anchored on `{`) and the PEM block (bridged
        # on `-----`) can span the `': '` separator, so only the whole rendered
        # string decides them.
        rendered: Final = f"'{key}': '{value}'"
        return REDACTED if python_redact_string(rendered) != rendered else value
    # The value is clean, so a match the rendered form adds must start in the key
    # text and cross `': '` through a `\s*[:=]\s*['\"]?` gap. Re-rendering the key
    # with the first _PROBE_VALUE_CHARS of the value decides that without
    # rescanning the whole value.
    probe: Final = f"'{key}': '{value[:_PROBE_VALUE_CHARS]}'"
    return value if python_redact_string(probe) == probe else REDACTED


_python_redact_structured_value = python_redact_structured_value


def redact_structured_value(key: str | None, value: str) -> str:
    return diagnostics.run(
        lambda native: native.redact_structured_text(key, value),
        lambda: python_redact_structured_value(key, value),
    )
