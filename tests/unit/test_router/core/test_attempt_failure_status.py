"""A provider error raised by a pass-through route is an ``httpx.HTTPStatusError``: it carries the
status on ``error.response`` only, with no ``status_code`` attribute. ``attempt_failure`` must still
record that status, otherwise the router never cools the deployment down after a 429 (#59577).
"""

import httpx

from litellm.router_rust.core import attempt_failure


def _http_status_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://127.0.0.1:18431/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        return error
    raise AssertionError("raise_for_status did not raise")


def test_attempt_failure_reads_status_from_httpx_response() -> None:
    failure = attempt_failure(_http_status_error(429))

    assert failure["status"] == 429


def test_attempt_failure_reads_5xx_status_from_httpx_response() -> None:
    failure = attempt_failure(_http_status_error(503))

    assert failure["status"] == 503


def test_attempt_failure_without_status_stays_none() -> None:
    failure = attempt_failure(ValueError("boom"))

    assert failure["status"] is None
