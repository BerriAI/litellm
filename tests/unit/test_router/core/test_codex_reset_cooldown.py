import time

import httpx

import litellm
from litellm.router_rust.core import retry_after_seconds
from litellm.router_rust.surface.health import python_cooldown_time
from litellm.utils import _get_retry_after_from_exception_header


def test_codex_primary_reset_header_used_when_primary_exhausted() -> None:
    headers = {
        "x-codex-primary-used-percent": "100",
        "x-codex-secondary-used-percent": "41",
        "x-codex-primary-reset-after-seconds": "4886",
        "x-codex-secondary-reset-after-seconds": "449237",
    }
    assert _get_retry_after_from_exception_header(headers) == 4886


def test_codex_secondary_reset_header_used_when_secondary_exhausted() -> None:
    headers = {
        "x-codex-primary-used-percent": "25",
        "x-codex-secondary-used-percent": "100",
        "x-codex-primary-reset-after-seconds": "4886",
        "x-codex-secondary-reset-after-seconds": "449237",
    }
    assert _get_retry_after_from_exception_header(headers) == 449237


def test_codex_both_windows_exhausted_returns_max_reset() -> None:
    headers = {
        "x-codex-primary-used-percent": "100",
        "x-codex-secondary-used-percent": "100",
        "x-codex-primary-reset-after-seconds": "4886",
        "x-codex-secondary-reset-after-seconds": "449237",
    }
    assert _get_retry_after_from_exception_header(headers) == 449237


def test_codex_neither_window_exhausted_returns_none_for_normal_cooldown() -> None:
    headers = {
        "x-codex-primary-used-percent": "25",
        "x-codex-secondary-used-percent": "41",
        "x-codex-primary-reset-after-seconds": "4886",
        "x-codex-secondary-reset-after-seconds": "449237",
    }
    assert _get_retry_after_from_exception_header(headers) == -1

    req = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    resp = httpx.Response(429, headers=headers, request=req)
    err = litellm.RateLimitError(
        message="Too many concurrent requests",
        llm_provider="chatgpt",
        model="gpt-6.1-terra",
        response=resp,
    )
    assert retry_after_seconds(err) is None


def test_retry_after_header_takes_precedence_over_codex_headers() -> None:
    headers = {
        "retry-after": "12",
        "x-codex-primary-used-percent": "100",
        "x-codex-primary-reset-after-seconds": "4886",
    }
    assert _get_retry_after_from_exception_header(headers) == 12


def test_retry_after_seconds_reads_codex_headers_from_rate_limit_error() -> None:
    req = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    resp = httpx.Response(
        429,
        headers={
            "x-codex-primary-used-percent": "100",
            "x-codex-secondary-used-percent": "41",
            "x-codex-primary-reset-after-seconds": "4886",
            "x-codex-secondary-reset-after-seconds": "449237",
        },
        request=req,
    )
    err = litellm.RateLimitError(
        message="The usage limit has been reached",
        llm_provider="chatgpt",
        model="gpt-6.1-terra",
        response=resp,
    )
    assert retry_after_seconds(err) == 4886.0
    assert python_cooldown_time(4886.0, None, int(retry_after_seconds(err) or 0)) == 4886


def test_retry_after_seconds_falls_back_to_error_resets_in_seconds_and_resets_at() -> None:
    class _BodyErr(Exception):
        def __init__(self, body: object) -> None:
            super().__init__("rate limited")
            self.body = body

    err_in = _BodyErr(
        {
            "error": {
                "type": "usage_limit_reached",
                "resets_in_seconds": 4885,
            }
        }
    )
    assert retry_after_seconds(err_in) == 4885.0

    future_ts = int(time.time()) + 3600
    err_at = _BodyErr({"error": {"resets_at": future_ts}})
    val = retry_after_seconds(err_at)
    assert val is not None
    assert 3595 <= val <= 3600
