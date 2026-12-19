"""
Credential/secret redaction utilities.

This module owns the compiled regex and the public `redact_string` helper so
that any part of the codebase (logging, exception mapping, etc.) can scrub
secrets from strings without depending on the logging-configuration module.
"""

import re
import sys
from collections.abc import Callable
from functools import lru_cache
from typing import Final

from litellm.constants import MINIMUM_CUSTOM_KEY_LENGTH, TRUNCATED_BASE64_MARKER
from litellm.rust_bridge import _rust, diagnostics

REDACTED: Final = "REDACTED"
_MINIMUM_TOKEN_LENGTH: Final = min(MINIMUM_CUSTOM_KEY_LENGTH, len("xoxb-") + 10)

_PEM_PRIVATE_KEY_BLOCK: Final = r"-----BEGIN[A-Z \-]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \-]*PRIVATE KEY-----"


def _build_secret_patterns() -> "re.Pattern[str]":
    patterns: Final[list[str]] = [
        # PEM private key / certificate blocks
        _PEM_PRIVATE_KEY_BLOCK,
        # GCP OAuth2 access tokens (ya29.*)
        r"\bya29\.[A-Za-z0-9_.~+/-]+",
        # Credential %s formatting (space separator, no key= prefix)
        r"(?:client_secret|azure_password|azure_username)\s+[^\s,'\"})\]{}>]+",
        # AWS access key IDs
        r"(?:AKIA|ASIA)[0-9A-Z]{16}",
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

_MAX_REDACT_STRING_CHARS: Final = 32_768
_REDACT_BOUNDARY_CHARS: Final = 16_384
_REDACT_SCAN_MARGIN: Final = 16_384
_MAX_BASE64_PREPASS_CHARS: Final = 32 * 1024 * 1024
_STRUCTURED_KEY_PROBE_CHARS: Final = 256

# Match contiguous base64 payloads inside data URIs before scanning with _SECRET_RE so
# echoed attachments (PDFs, images) shrink to bounded summaries without hiding adjacent
# error text or credentials elsewhere in the message.
_DATA_URI_BASE64_RE: Final = re.compile(r"(data:[^;,\s]{1,255};base64,)([A-Za-z0-9+/=]{4097,})")

# Boundary guards when slicing oversized plain text: if a multiline secret block starts
# in the kept head and its closing delimiter was truncated (or vice versa in the tail),
# _SECRET_RE cannot see both ends, so scrub from/to the unmatched boundary token.
_UNCLOSED_PEM_HEADER_RE: Final = re.compile(r"-----BEGIN[A-Z \-]*PRIVATE KEY-----")
_UNCLOSED_PEM_FOOTER_RE: Final = re.compile(r"-----END[A-Z \-]*PRIVATE KEY-----")
_UNCLOSED_SERVICE_ACCOUNT_RE: Final = re.compile(r'\{[^{}]*"type"\s*:\s*"service_account"')
_SERVICE_ACCOUNT_MARKER_RE: Final = re.compile(r'"type"\s*:\s*"service_account"')
_TOKEN_DELIMS: Final[tuple[str, ...]] = (" ", "\n", "\r", "\t", ",", '"', "'", "}", ")", "]", "{", ">")
_TAIL_TOKEN_END_RE: Final = re.compile(r"[\s,'\"})\]{}>&]")
_TAIL_OPENER_LOOKBEHIND: Final = 128
_TAIL_OPENER_LOOKAHEAD: Final = 64


def _collapse_data_uri_match(match: re.Match[str]) -> str:
    prefix: Final = match.group(1)
    encoded_len: Final = len(match.group(2))
    return f"{prefix}{TRUNCATED_BASE64_MARKER}{encoded_len} chars]"


def _collapse_oversized_data_uris(value: str) -> str:
    if len(value) <= _MAX_REDACT_STRING_CHARS or len(value) > _MAX_BASE64_PREPASS_CHARS:
        return value
    if ";base64," not in value:
        return value
    return _DATA_URI_BASE64_RE.sub(_collapse_data_uri_match, value)


def _join_head_spans(window: str, keep_limit: int, spans: tuple[tuple[int, int], ...]) -> str:
    if not spans:
        return window[:keep_limit]
    prev_ends: Final[tuple[int, ...]] = (0, *(end for _, end in spans[:-1]))
    head_parts: Final = "".join(
        f"{window[prev_end:start]}{REDACTED}" for prev_end, (start, _) in zip(prev_ends, spans, strict=True)
    )
    last_end: Final = spans[-1][1]
    return head_parts if last_end >= keep_limit else f"{head_parts}{window[last_end:keep_limit]}"


def _is_match_covered(pos: int, matches: tuple[re.Match[str], ...]) -> bool:
    return any(sm.start() <= pos < sm.end() for sm in matches)


def _find_unclosed_head_cutoff(window: str, keep_limit: int, all_matches: tuple[re.Match[str], ...]) -> int | None:
    pem_starts: Final = tuple(
        match.start()
        for match in _UNCLOSED_PEM_HEADER_RE.finditer(window)
        if match.start() < keep_limit and not _is_match_covered(match.start(), all_matches)
    )
    sa_starts: Final = tuple(
        match.start()
        for match in _UNCLOSED_SERVICE_ACCOUNT_RE.finditer(window)
        if match.start() < keep_limit and not _is_match_covered(match.start(), all_matches)
    )
    return min((*pem_starts, *sa_starts), default=None)


def _redact_head_with_pattern(window: str, keep_limit: int, pattern: re.Pattern[str]) -> str:
    all_matches: Final[tuple[re.Match[str], ...]] = tuple(pattern.finditer(window))
    cutoff: Final = _find_unclosed_head_cutoff(window, keep_limit, all_matches)
    if cutoff is not None:
        prefix_spans: Final[tuple[tuple[int, int], ...]] = tuple(
            (match.start(), match.end()) for match in all_matches if match.start() < cutoff
        )
        return f"{_join_head_spans(window, cutoff, prefix_spans)}{REDACTED}"

    head_spans: Final[tuple[tuple[int, int], ...]] = tuple(
        (match.start(), match.end()) for match in all_matches if match.start() < keep_limit
    )
    return _join_head_spans(window, keep_limit, head_spans)


def _redact_tail_with_pattern(window: str, keep_offset: int, pattern: re.Pattern[str]) -> str:
    all_matches: Final[tuple[re.Match[str], ...]] = tuple(pattern.finditer(window))
    unclosed_footer_ends: Final[tuple[int, ...]] = tuple(
        match.end()
        for match in _UNCLOSED_PEM_FOOTER_RE.finditer(window)
        if match.end() > keep_offset and not _is_match_covered(match.start(), all_matches)
    )
    effective_offset: Final = max(unclosed_footer_ends, default=keep_offset)
    leading_redaction: Final = REDACTED if unclosed_footer_ends else ""

    tail_spans: Final[tuple[tuple[int, int], ...]] = tuple(
        (max(effective_offset, match.start()), match.end()) for match in all_matches if match.end() > effective_offset
    )
    if not tail_spans:
        return f"{leading_redaction}{window[effective_offset:]}"
    prev_ends: Final[tuple[int, ...]] = (effective_offset, *(end for _, end in tail_spans[:-1]))
    tail_parts: Final = "".join(
        f"{window[prev_end:start]}{REDACTED}" for prev_end, (start, _) in zip(prev_ends, tail_spans, strict=True)
    )
    last_end: Final = tail_spans[-1][1]
    return f"{leading_redaction}{tail_parts}{window[last_end:]}"


def _safe_head_slice(scrubbed: str, limit: int) -> str:
    if len(scrubbed) <= limit:
        return scrubbed
    redacted_len: Final = len(REDACTED)
    search_start: Final = max(0, limit - redacted_len + 1)
    search_end: Final = min(len(scrubbed), limit + redacted_len - 1)
    overlap: Final = scrubbed.find(REDACTED, search_start, search_end)
    cut_at: Final = overlap + redacted_len if overlap != -1 and overlap < limit else limit
    return scrubbed[:cut_at]


def _safe_tail_slice(scrubbed: str, limit: int) -> str:
    if len(scrubbed) <= limit:
        return scrubbed
    redacted_len: Final = len(REDACTED)
    start: Final = len(scrubbed) - limit
    search_start: Final = max(0, start - redacted_len + 1)
    search_end: Final = min(len(scrubbed), start + redacted_len - 1)
    overlap: Final = scrubbed.find(REDACTED, search_start, search_end)
    cut_at: Final = overlap if overlap != -1 and overlap < start else start
    return scrubbed[cut_at:]


def _guard_head_boundary(head_out: str) -> str:
    pem_match: Final = _UNCLOSED_PEM_HEADER_RE.search(head_out)
    sa_match: Final = _UNCLOSED_SERVICE_ACCOUNT_RE.search(head_out)
    if pem_match is not None and (sa_match is None or pem_match.start() <= sa_match.start()):
        return f"{head_out[: pem_match.start()]}{REDACTED}"
    if sa_match is not None:
        return f"{head_out[: sa_match.start()]}{REDACTED}"
    return head_out


def _guard_tail_boundary(tail_out: str) -> str:
    pem_end: Final = _UNCLOSED_PEM_FOOTER_RE.search(tail_out)
    if pem_end is None:
        return tail_out
    return f"{REDACTED}{tail_out[pem_end.end() :]}"


def _find_unclosed_multiline_tail_end(prepared: str, tail_scan_start: int, scan_floor: int) -> int | None:
    pem_start: Final = prepared.rfind("-----BEGIN", scan_floor, tail_scan_start)
    pem_end: Final[int | None] = (
        (
            pem_match.end()
            if (pem_match := _UNCLOSED_PEM_FOOTER_RE.search(prepared, tail_scan_start)) is not None
            else len(prepared)
        )
        if pem_start != -1
        and prepared.find("-----END", pem_start, tail_scan_start) == -1
        and _UNCLOSED_PEM_HEADER_RE.match(prepared, pem_start) is not None
        else None
    )

    sa_val_pos: Final = prepared.rfind('"service_account"', scan_floor, tail_scan_start)
    sa_ctx_start: Final = max(0, sa_val_pos - 64) if sa_val_pos != -1 else 0
    sa_end: Final[int | None] = (
        (close_brace + 1 if (close_brace := prepared.find("}", tail_scan_start)) != -1 else len(prepared))
        if sa_val_pos != -1
        and prepared.find("}", sa_val_pos, tail_scan_start) == -1
        and _SERVICE_ACCOUNT_MARKER_RE.search(prepared, sa_ctx_start, sa_val_pos + len('"service_account"')) is not None
        else None
    )
    candidates: Final[tuple[int, ...]] = tuple(end for end in (pem_end, sa_end) if end is not None)
    return max(candidates, default=None)


def _find_head_unclosed_secret_start(head_window: str) -> int | None:
    if not hasattr(_SECRET_RE, "finditer"):
        return None
    window_len: Final = len(head_window)
    starts: Final[tuple[int, ...]] = tuple(
        match.start() for match in _SECRET_RE.finditer(head_window) if match.end() == window_len
    )
    return min(starts, default=None)


def _find_tail_crossing_token_end(
    prepared: str,
    tail_scan_start: int,
    scan_floor: int,
    head_unclosed_start: int | None,
) -> int | None:
    if prepared[tail_scan_start] in _TOKEN_DELIMS:
        return None
    last_delim: Final = max(prepared.rfind(delim, scan_floor, tail_scan_start) for delim in _TOKEN_DELIMS)
    token_end_match: Final = _TAIL_TOKEN_END_RE.search(prepared, tail_scan_start)
    token_end: Final = token_end_match.start() if token_end_match is not None else len(prepared)
    if head_unclosed_start is not None and last_delim < head_unclosed_start:
        return token_end
    if last_delim == -1 and scan_floor > 0:
        return None
    token_start: Final = last_delim + 1 if last_delim != -1 else 0
    opener_start: Final = max(0, token_start - _TAIL_OPENER_LOOKBEHIND)
    opener_end: Final = min(len(prepared), token_start + _TAIL_OPENER_LOOKAHEAD)
    opener_sample: Final = prepared[opener_start:opener_end]

    if hasattr(_SECRET_RE, "finditer") and any(
        match.end() == len(opener_sample) for match in _SECRET_RE.finditer(opener_sample)
    ):
        return token_end
    if prepared.startswith("eyJ", token_start) and prepared.find(".", token_start, token_end) != -1:
        return token_end
    if "://" in prepared[token_start:opener_end]:
        at_pos: Final = prepared.find("@", tail_scan_start, token_end)
        if at_pos != -1:
            return at_pos
    return None


def _find_tail_crossing_secret_end(
    prepared: str,
    tail_scan_start: int,
    head_unclosed_start: int | None,
) -> int | None:
    scan_floor: Final = max(0, tail_scan_start - _MAX_BASE64_PREPASS_CHARS)
    multiline_end: Final = _find_unclosed_multiline_tail_end(prepared, tail_scan_start, scan_floor)
    token_end: Final = _find_tail_crossing_token_end(prepared, tail_scan_start, scan_floor, head_unclosed_start)
    candidates: Final[tuple[int, ...]] = tuple(end for end in (multiline_end, token_end) if end is not None)
    return max(candidates, default=None)


def _scrub_tail_for_prepared(
    prepared: str,
    tail_start: int,
    tail_scan_start: int,
    head_unclosed_start: int | None,
    scrub_fn: Callable[[str], str],
    *,
    use_pattern_scan: bool,
) -> str:
    crossing_end: Final = _find_tail_crossing_secret_end(prepared, tail_scan_start, head_unclosed_start)
    if crossing_end is not None and crossing_end > tail_start:
        if crossing_end >= len(prepared):
            return REDACTED
        remainder: Final = prepared[crossing_end:]
        scrubbed_remainder: Final = (
            _redact_tail_with_pattern(remainder, 0, _SECRET_RE) if use_pattern_scan else scrub_fn(remainder)
        )
        return f"{REDACTED}{_guard_tail_boundary(scrubbed_remainder)}"

    tail_window: Final = prepared[tail_scan_start:]
    raw_tail: Final = (
        _redact_tail_with_pattern(tail_window, tail_start - tail_scan_start, _SECRET_RE)
        if use_pattern_scan
        else _safe_tail_slice(_guard_tail_boundary(scrub_fn(tail_window)), _REDACT_BOUNDARY_CHARS)
    )
    return _guard_tail_boundary(raw_tail)


def _scrub_prepared_text(
    prepared: str,
    scrub_fn: Callable[[str], str],
    *,
    use_secret_re: bool,
) -> tuple[str, bool]:
    if len(prepared) <= _MAX_REDACT_STRING_CHARS:
        scrubbed: Final = scrub_fn(prepared)
        return scrubbed, scrubbed != prepared

    head_end: Final = _REDACT_BOUNDARY_CHARS
    tail_start: Final = len(prepared) - _REDACT_BOUNDARY_CHARS
    omitted_chars: Final = tail_start - head_end
    head_window: Final = prepared[: min(len(prepared), head_end + _REDACT_SCAN_MARGIN)]
    tail_scan_start: Final = max(0, tail_start - _REDACT_SCAN_MARGIN)

    use_pattern_scan: Final = use_secret_re and hasattr(_SECRET_RE, "finditer")
    raw_head: Final = (
        _redact_head_with_pattern(head_window, head_end, _SECRET_RE)
        if use_pattern_scan
        else _safe_head_slice(_guard_head_boundary(scrub_fn(head_window)), head_end)
    )
    head_out: Final = _guard_head_boundary(raw_head)
    head_unclosed_start: Final = _find_head_unclosed_secret_start(head_window)
    tail_out: Final = _scrub_tail_for_prepared(
        prepared, tail_start, tail_scan_start, head_unclosed_start, scrub_fn, use_pattern_scan=use_pattern_scan
    )
    changed: Final = head_out != prepared[:head_end] or tail_out != prepared[tail_start:]
    return f"{head_out}...[truncated {omitted_chars} chars]...{tail_out}", changed


def _python_scrub_secret(chunk: str) -> str:
    return _SECRET_RE.sub(REDACTED, chunk)


def python_redact_string(value: str) -> str:
    prepared: Final = _collapse_oversized_data_uris(value)
    scrubbed, _ = _scrub_prepared_text(prepared, _python_scrub_secret, use_secret_re=True)
    return scrubbed


_python_redact_string = python_redact_string


def redact_string(value: str) -> str:
    """Scrub known secret/credential patterns from *value* and return the result."""
    prepared: Final = _collapse_oversized_data_uris(value)
    return diagnostics.run(
        lambda native: _scrub_prepared_text(prepared, native.redact_text, use_secret_re=False)[0],
        lambda: _scrub_prepared_text(prepared, _python_scrub_secret, use_secret_re=True)[0],
    )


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


def _strip_traceback(value: str) -> str:
    marker_index: Final = value.find(_TRACEBACK_MARKER)
    return value[:marker_index].rstrip() if marker_index != -1 else value


def _python_scrub_internal(chunk: str) -> str:
    return _INTERNAL_DETAIL_RE.sub(REDACTED, _python_scrub_secret(chunk))


def _python_redact_internal_details(value: str) -> str:
    """Drop an embedded traceback and scrub filesystem paths and internal hostnames,
    on top of redact_string(). For client-facing messages only: server logs keep this detail."""
    without_traceback: Final = _strip_traceback(value)
    prepared: Final = _collapse_oversized_data_uris(without_traceback)
    scrubbed, _ = _scrub_prepared_text(prepared, _python_scrub_internal, use_secret_re=False)
    return scrubbed


def redact_internal_details(value: str) -> str:
    if len(value) <= _MAX_REDACT_STRING_CHARS:
        return diagnostics.run(
            lambda native: native.redact_client_message(value), lambda: _python_redact_internal_details(value)
        )
    without_traceback: Final = _strip_traceback(value)
    prepared: Final = _collapse_oversized_data_uris(without_traceback)
    return diagnostics.run(
        lambda native: _scrub_prepared_text(prepared, native.redact_client_message, use_secret_re=False)[0],
        lambda: _scrub_prepared_text(prepared, _python_scrub_internal, use_secret_re=False)[0],
    )


def _python_structured_key_matches(key: str | None, value_sample: str) -> bool:
    if key is None:
        return False
    rendered: Final = f"'{key}': '{value_sample}'"
    return _python_scrub_secret(rendered) != rendered


def python_redact_structured_value(key: str | None, value: str) -> str:
    """Scrub *value* as it appeared under *key* inside a structured record.

    redact_string() replaces a whole ``key: value`` span with REDACTED, which is
    fine inside free text but destroys the surrounding syntax when the span is a
    JSON member rather than message content. This renders the pair the way a dict
    repr would, so the key-name patterns still fire, but collapses only the value
    so the caller's structure survives.
    """
    if len(value) <= _MAX_REDACT_STRING_CHARS:
        scrubbed_fast: Final = _python_scrub_secret(value)
        if scrubbed_fast != value or key is None:
            return scrubbed_fast
        return REDACTED if _python_structured_key_matches(key, value) else value

    prepared: Final = _collapse_oversized_data_uris(value)
    scrubbed, changed = _scrub_prepared_text(prepared, _python_scrub_secret, use_secret_re=True)
    if changed or key is None:
        return scrubbed
    return REDACTED if _python_structured_key_matches(key, prepared[:_STRUCTURED_KEY_PROBE_CHARS]) else scrubbed


_python_redact_structured_value = python_redact_structured_value


def _redact_native_structured_oversized(
    key: str | None,
    prepared: str,
    redact_text_fn: Callable[[str], str],
    redact_struct_fn: Callable[[str | None, str], str],
) -> str:
    scrubbed, changed = _scrub_prepared_text(prepared, redact_text_fn, use_secret_re=False)
    if changed or key is None:
        return scrubbed
    return REDACTED if redact_struct_fn(key, prepared[:_STRUCTURED_KEY_PROBE_CHARS]) == REDACTED else scrubbed


def redact_structured_value(key: str | None, value: str) -> str:
    if len(value) <= _MAX_REDACT_STRING_CHARS:
        return diagnostics.run(
            lambda native: native.redact_structured_text(key, value),
            lambda: python_redact_structured_value(key, value),
        )
    prepared: Final = _collapse_oversized_data_uris(value)
    if len(prepared) <= _MAX_REDACT_STRING_CHARS:
        return diagnostics.run(
            lambda native: native.redact_structured_text(key, prepared),
            lambda: python_redact_structured_value(key, prepared),
        )
    return diagnostics.run(
        lambda native: _redact_native_structured_oversized(
            key, prepared, native.redact_text, native.redact_structured_text
        ),
        lambda: python_redact_structured_value(key, value),
    )
