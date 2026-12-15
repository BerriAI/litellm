"""The attempt failure's retry-after: the standard header, or a ChatGPT subscription's
usage-reset signal when the provider answers a 429 without one (issue #58784)."""

from typing import Final

import httpx
import openai

from litellm.router_rust.core import retry_after_seconds


def _rate_limit_error(
    headers: httpx.Headers | None,
    body: object = None,
) -> openai.RateLimitError:
    request = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return openai.RateLimitError(
        "Usage limit reached",
        response=response,
        body=body,
    )


NO_RESET_HEADERS: Final = httpx.Headers({"content-type": "application/json"})


def test_retry_after_header_still_wins():
    error = _rate_limit_error(httpx.Headers({"retry-after": "120"}))
    assert retry_after_seconds(error) == 120.0


def test_codex_reset_after_headers_fill_the_missing_retry_after():
    error = _rate_limit_error(
        httpx.Headers(
            {
                "x-codex-primary-reset-after-seconds": "3600",
                "x-codex-secondary-reset-after-seconds": "300",
            }
        )
    )
    assert retry_after_seconds(error) == 3600.0


def test_codex_secondary_header_applies_without_a_primary():
    error = _rate_limit_error(httpx.Headers({"x-codex-secondary-reset-after-seconds": "300"}))
    assert retry_after_seconds(error) == 300.0


def test_codex_resets_in_seconds_body_field_applies():
    error = _rate_limit_error(
        NO_RESET_HEADERS,
        body={"error": {"code": "usage_limit_reached", "resets_in_seconds": 900}},
    )
    assert retry_after_seconds(error) == 900.0


def test_codex_resets_at_epoch_body_field_applies():
    import time

    resets_at = time.time() + 600
    error = _rate_limit_error(
        NO_RESET_HEADERS,
        body={"error": {"code": "usage_limit_reached", "resets_at": resets_at}},
    )
    seconds = retry_after_seconds(error)
    assert seconds is not None
    assert 590 <= seconds <= 600


def test_header_precedes_body_field():
    error = _rate_limit_error(
        httpx.Headers({"x-codex-secondary-reset-after-seconds": "300"}),
        body={"error": {"resets_in_seconds": 900}},
    )
    assert retry_after_seconds(error) == 300.0


def test_no_reset_signal_stays_none():
    error = _rate_limit_error(NO_RESET_HEADERS)
    assert retry_after_seconds(error) is None


def test_unreadable_reset_signal_stays_none():
    error = _rate_limit_error(
        httpx.Headers({"x-codex-primary-reset-after-seconds": "soon"}),
        body={"error": {"resets_in_seconds": "later"}},
    )
    assert retry_after_seconds(error) is None


def test_expired_resets_at_stays_none():
    import time

    error = _rate_limit_error(
        NO_RESET_HEADERS,
        body={"error": {"resets_at": time.time() - 60}},
    )
    assert retry_after_seconds(error) is None
