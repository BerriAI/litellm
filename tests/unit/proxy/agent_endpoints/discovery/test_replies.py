import time
from collections.abc import Mapping
from typing import Final
from unittest.mock import patch

import httpx2 as httpx
import pytest

from litellm.proxy.agent_discovery.replies import Retryable, Throttled, response_payload


@pytest.mark.parametrize(
    ("delay", "expected"),
    [
        ("3600", 3600),
        ("86400", 86400),
        ("604800", 86400),
        ("Fri, 31 Dec 9999 23:59:59 GMT", 86400),
        ("9" * 5000, 86400),
    ],
    ids=["an-hour", "a-day", "a-week", "last-http-date", "past-int-parsing"],
)
def test_wait_is_capped_at_a_day(delay: str, expected: int):
    response: Final = httpx.Response(429, headers={"Retry-After": delay})
    with patch("time.time", return_value=0), pytest.raises(Throttled) as error:
        response_payload(response)
    assert error.value.retry_after == expected


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "soon"}], ids=["absent", "unreadable"])
def test_throttle_without_a_wait_means_a_minute(headers: Mapping[str, str]):
    with pytest.raises(Throttled) as error:
        response_payload(httpx.Response(429, headers=dict(headers)))
    assert error.value.retry_after == 60


def test_throttle_has_priority_over_body_parsing():
    response: Final = httpx.Response(429, headers={"Retry-After": "90"}, stream=httpx.ByteStream(b"not json"))
    with pytest.raises(Throttled) as error:
        response_payload(response)
    assert error.value.retry_after == 90
    assert not response.is_stream_consumed


@pytest.mark.parametrize("status", [408, 429, 503])
@pytest.mark.parametrize("date", ["Sun Nov  6 08:49:37 1994", "Sun, 06 Nov 1994 08:49:37 GMT"])
def test_http_date_wait_uses_utc_and_rounds_up(status: int, date: str):
    response: Final = httpx.Response(status, headers={"Retry-After": date})
    try:
        with pytest.MonkeyPatch.context() as env, patch("time.time", return_value=784111687.5):
            env.setenv("TZ", "Asia/Tokyo")
            time.tzset()
            with pytest.raises(Throttled if status == 429 else Retryable) as error:
                response_payload(response)
            assert error.value.retry_after == 90
    finally:
        time.tzset()


@pytest.mark.parametrize("status", [401, 403])
def test_denied_listing_rejects_an_empty_page(status: int):
    with pytest.raises(PermissionError):
        response_payload(httpx.Response(status, json={}))


def test_only_complete_responses_within_the_byte_limit_are_accepted():
    payload: Final = b"a" * (8 * 1024 * 1024)
    assert response_payload(httpx.Response(200, content=payload)) == payload
    with pytest.raises(ValueError, match="too large"):
        response_payload(httpx.Response(200, content=payload + b"b"))
    with pytest.raises(ValueError, match="unexpected"):
        response_payload(httpx.Response(206, content=payload))
